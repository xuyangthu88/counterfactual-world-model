"""Stage 37: Unified 7-benchmark evaluation of LieContactDeltaGraphWorld vs Stage 36 & all baselines."""
import argparse
import json

import torch

import whatif.effects.evaluate as _eff_eval
import whatif.shortstep.evaluate as _ss_eval
from whatif.effects.data import subset
from whatif.effects.evaluate import combine, contact_graph, edits, prediction
from whatif.multiconvex.evaluate import KEEP_KEYS, pusht_mc_diagnostics
from whatif.shortstep.evaluate import native_metrics, pushing_edits
from whatif.suite6.data import ALL_DOMAINS_7, UNIT_7, load_7, native_path_7, transfer_split_7
from whatif.suite6.evaluate import restore_world7
from .fit import CONFIGS, OUT, build_model

_eff_eval.UNIT.update(UNIT_7)
_ss_eval.UNIT.update(UNIT_7)


def restore_lc(name, device):
    kind = name.removesuffix('-calibrated')
    if kind in CONFIGS:
        model = build_model(kind).to(device)
        model.load_state_dict(torch.load(OUT / f'{name}.pt', map_location=device)['model'])
        return model.eval()
    return restore_world7(name, device)


@torch.no_grad()
def so3_diagnostics(model, device):
    """Measure SO(3) orthonormality drift and orientation RMSE across CoPhy & Push-T OOD."""
    out = {}
    for dom in ('cophy', 'pusht', 'collisioncf', 'pickandplace'):
        sp = transfer_split_7(dom)
        d = load_7(dom, sp, device, labels=False)
        o = combine([{k: v for k, v in model(subset(d, ix)).items() if k in KEEP_KEYS}
                     for ix in torch.arange(len(d['x']), device=device).split(16)])
        mov = d['role'][..., 0] > 0.5
        e1 = o['pose'][:, :, -1, :, 3:6]
        e2 = o['pose'][:, :, -1, :, 6:9]
        m_e = mov[:, None].expand_as(e1[..., 0])
        n1 = e1.norm(dim=-1)[m_e]
        n2 = e2.norm(dim=-1)[m_e]
        dot = (e1 * e2).sum(dim=-1).abs()[m_e]
        rot_rmse = ((o['pose'][:, :, -1, :, 3:9] - d['pose'][:, :, -1, :, 3:9]) ** 2).mean(-1)[m_e].mean().sqrt()
        out[dom] = dict(
            e1_norm_mean=round(float(n1.mean()), 4),
            e1_norm_max_err=round(float((n1 - 1.0).abs().max()), 5),
            e2_norm_mean=round(float(n2.mean()), 4),
            ortho_max_err=round(float(dot.max()), 5),
            rot_rmse=round(float(rot_rmse), 4),
        )
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--domains', nargs='+', default=list(ALL_DOMAINS_7))
    p.add_argument('--models', nargs='+')
    args = p.parse_args()

    avail = [f'{k}-calibrated' for k in CONFIGS if (OUT / f'{k}-calibrated.pt').exists()]
    models = args.models or avail
    device = args.device

    s6_sum = json.loads((OUT.parent / 'suite6/summary.json').read_text())
    s6_met = json.loads((OUT.parent / 'suite6/metrics.json').read_text())
    s33_met = json.loads((OUT.parent / 'benchmarks/metrics.json').read_text())
    s32_met = json.loads((OUT.parent / 'deltagraph/metrics.json').read_text())

    def orig9d_base(dom, sp):
        if dom in ('collisioncf', 'pickandplace'):
            t = s6_met[dom][sp]
            return min(t['cophynet_orig']['delta_rmse'], t['pets_orig']['delta_rmse'])
        t = s33_met[dom][sp] if dom in ('ballscf', 'stacking2') else s32_met[dom][sp]
        return min(t['cophynet']['delta_rmse'], t['pets']['delta_rmse'])

    results = {}
    for domain in args.domains:
        tr = transfer_split_7(domain)
        splits = ('test', tr)
        sets = {s: load_7(domain, s, device, labels=False) for s in ('val', *splits)}
        results[domain] = {s: {} for s in splits}

        for name in models:
            model = restore_lc(name, device)
            run = lambda d, m=model: {k: v for k, v in m(d).items() if k in KEEP_KEYS}

            def infer(d):
                return combine([run(subset(d, ix)) for ix in torch.arange(len(d['x']), device=device).split(16)])

            val_out = infer(sets['val'])
            val_g = contact_graph(sets['val'], val_out, {})
            cuts = {k: v['cut'] for k, v in val_g.items() if isinstance(v, dict) and 'cut' in v}

            for split in splits:
                d = sets[split]
                o = infer(d)
                row = prediction(d, o, domain, 'ours')
                row['graph'] = contact_graph(d, o, cuts)
                if 'off' in d:
                    row['edit'] = edits(model, d)
                elif native_path_7(domain, split).exists():
                    d_full = load_7(domain, split, device, labels=True)
                    row['edit'] = pushing_edits(model, d_full, domain)
                if native_path_7(domain, split).exists():
                    d_full = load_7(domain, split, device, labels=True)
                    row['native'] = native_metrics(model, d_full, domain)
                results[domain][split][name] = row
                b_mc = s6_sum[domain][split]['best_mc_baseline_delta_rmse']
                r_mc = 100.0 * (b_mc - row['delta_rmse']) / b_mc
                print(f's37 {domain:12s} {split:18s} {name:26s} delta={row["delta_rmse"]:.4f} '
                      f'redMC={r_mc:+.2f}% ap={row["graph"]["contact"]["ap"]:.4f}', flush=True)

    diags = {}
    for name in models:
        model = restore_lc(name, device)
        diags[name] = dict(
            pusht=pusht_mc_diagnostics(model, device),
            so3=so3_diagnostics(model, device),
        )
        print('s37_diag', name, json.dumps(diags[name]), flush=True)

    summary = {}
    for domain in args.domains:
        summary[domain] = {}
        for split in ('test', transfer_split_7(domain)):
            b_mc = s6_sum[domain][split]['best_mc_baseline_delta_rmse']
            b_9d = orig9d_base(domain, split)
            s36_d = s6_met[domain][split]['mc_shared7_hop3-calibrated']['delta_rmse']
            row_sum = dict(
                best_mc_baseline_delta_rmse=round(b_mc, 4),
                best_orig9d_delta_rmse=round(b_9d, 4),
                stage36_flagship_delta_rmse=round(s36_d, 4),
                stage36_reduction_mc_pct=round(100.0 * (b_mc - s36_d) / b_mc, 2),
            )
            for name, m in results[domain][split].items():
                dr = m['delta_rmse']
                row_sum[name] = dict(
                    delta_rmse=round(dr, 4),
                    reduction_mc_pct=round(100.0 * (b_mc - dr) / b_mc, 2),
                    reduction_9d_pct=round(100.0 * (b_9d - dr) / b_9d, 2),
                    gain_over_s36_pct=round(100.0 * (s36_d - dr) / s36_d, 2),
                    contact_ap=round(m['graph']['contact']['ap'], 4),
                    contact_ber=round(m['graph']['contact']['ber'], 4),
                )
            summary[domain][split] = row_sum

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (OUT / 'diagnostics.json').write_text(json.dumps(diags, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
