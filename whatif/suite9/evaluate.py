"""Stage 39: Unified 9-benchmark x 3-simulator evaluation (baselines, 7->9 zero-shot, and 9-domain shared world models)."""
import argparse
import json

import torch

import whatif.effects.evaluate as _eff_eval
import whatif.shortstep.evaluate as _ss_eval
from whatif.crossbench.models import cophy_class
from whatif.effects.baseline import cophy_predict, pets_build, pets_predict
from whatif.effects.data import subset
from whatif.effects.evaluate import combine, contact_graph, edits, prediction
from whatif.effects.ncii import NCII, predict as ncii_predict
from whatif.multiconvex.baselines import (
    CoPhyNetMC,
    NCIIMC,
    cophy_mc_predict,
    ncii_mc_predict,
    pets_mc_predict,
)
from whatif.multiconvex.evaluate import KEEP_KEYS
from whatif.pbdabduct.evaluate import restore_pbd
from whatif.shortstep.evaluate import native_metrics, pushing_edits
from .baselines import OUT as S9_BASE_OUT
from .data import ALL_DOMAINS_9, SUITE9_NEW, UNIT_9, load_9, native_path_9, transfer_split_9
from .fit import CONFIGS, OUT, build_model

_eff_eval.UNIT.update(UNIT_9)
_ss_eval.UNIT.update(UNIT_9)


def _detach_val(v):
    if isinstance(v, torch.Tensor):
        return v.detach()
    if isinstance(v, tuple):
        return tuple(_detach_val(x) for x in v)
    return v


def restore_world9(name, device):
    kind = name.removesuffix('-calibrated')
    if kind in CONFIGS:
        model = build_model(kind).to(device)
        model.load_state_dict(torch.load(OUT / f'{name}.pt', map_location=device)['model'])
        return model.eval()
    return restore_pbd(name, device)


def restore_s9_base(kind, domain, device):
    if kind == 'cophynet_orig':
        m = cophy_class()().to(device)
        m.load_state_dict(torch.load(S9_BASE_OUT / f'cophynet-{domain}.pt', map_location=device))
        return m.eval()
    if kind == 'pets_orig':
        ck = torch.load(S9_BASE_OUT / f'pets-{domain}.pt', map_location=device)
        m = pets_build(ck['in_size'], ck['out_size'], device, ck['learned_rewards'])
        m.load_state_dict(ck['model'])
        m.input_normalizer.mean, m.input_normalizer.std = ck['mean'], ck['std']
        m.model.set_elite(ck['elites'])
        return m.eval()
    if kind == 'ncii_orig':
        st = torch.load(S9_BASE_OUT / f'ncii-{domain}.pt', map_location=device)
        m = NCII(st['n']).to(device)
        m.load_state_dict(st['model'])
        return m.eval()
    if kind == 'cophynet_mc':
        m = CoPhyNetMC().to(device)
        m.load_state_dict(torch.load(S9_BASE_OUT / f'cophynet_mc-{domain}.pt', map_location=device))
        return m.eval()
    if kind == 'pets_mc':
        ck = torch.load(S9_BASE_OUT / f'pets_mc-{domain}.pt', map_location=device)
        m = pets_build(ck['in_size'], ck['out_size'], device, ck['learned_rewards'])
        m.load_state_dict(ck['model'])
        m.input_normalizer.mean, m.input_normalizer.std = ck['mean'], ck['std']
        m.model.set_elite(ck['elites'])
        return m.eval()
    if kind == 'ncii_mc':
        st = torch.load(S9_BASE_OUT / f'ncii_mc-{domain}.pt', map_location=device)
        m = NCIIMC(st['n']).to(device)
        m.load_state_dict(st['model'])
        return m.eval()
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--domains', nargs='+', default=list(ALL_DOMAINS_9))
    p.add_argument('--models', nargs='+')
    p.add_argument('--abduct-steps', type=int, default=0)
    p.add_argument('--abduct-lr', type=float, default=0.08)
    p.add_argument('--abduct-reg', type=float, default=0.35)
    p.add_argument('--tag', default='')
    args = p.parse_args()

    device = args.device
    avail = [f'{k}-calibrated' for k in CONFIGS if (OUT / f'{k}-calibrated.pt').exists()]
    models = args.models or [*avail, 'cophynet_mc', 'pets_mc', 'ncii_mc', 'cophynet_orig', 'pets_orig', 'ncii_orig']

    s6_sum = json.loads((OUT.parent / 'suite6/summary.json').read_text())
    s6_met = json.loads((OUT.parent / 'suite6/metrics.json').read_text())
    s33_met = json.loads((OUT.parent / 'benchmarks/metrics.json').read_text())
    s32_met = json.loads((OUT.parent / 'deltagraph/metrics.json').read_text())

    # Load saved baseline metrics on SUITE9_NEW if already computed in a separate pass
    base_cache_path = OUT / 'metrics_baselines.json'
    base_cache = json.loads(base_cache_path.read_text()) if base_cache_path.exists() else {}

    results = {}
    for domain in args.domains:
        tr = transfer_split_9(domain)
        splits = ('test', tr)
        sets = {s: load_9(domain, s, device, labels=False) for s in ('val', *splits)}
        results[domain] = {s: {} for s in splits}

        for name in models:
            is_base = name in ('cophynet_orig', 'pets_orig', 'ncii_orig', 'cophynet_mc', 'pets_mc', 'ncii_mc')
            if is_base and domain not in SUITE9_NEW:
                continue

            if is_base:
                model = restore_s9_base(name, domain, device)
                if name == 'cophynet_orig':
                    flavor = 'cophynet'
                    run = lambda d, m=model: {'pose': cophy_predict(m, d)['pose'], 'reward': None}
                elif name == 'pets_orig':
                    flavor = 'pets'
                    torch.manual_seed(345)
                    rng = torch.Generator(device=device).manual_seed(345)
                    run = lambda d, m=model, r=rng: pets_predict(m, d, r)
                elif name == 'ncii_orig':
                    flavor = 'ncii'
                    run = lambda d, m=model: ncii_predict(m, d)
                elif name == 'cophynet_mc':
                    flavor = 'cophynet'
                    run = lambda d, m=model: {'pose': cophy_mc_predict(m, d)['pose'], 'reward': None}
                elif name == 'pets_mc':
                    flavor = 'pets'
                    torch.manual_seed(345)
                    rng = torch.Generator(device=device).manual_seed(345)
                    run = lambda d, m=model, r=rng: pets_mc_predict(m, d, r)
                else:
                    flavor = 'ncii'
                    run = lambda d, m=model: ncii_mc_predict(m, d)
            else:
                model = restore_world9(name, device)
                flavor = 'ours'

                def run(d, m=model):
                    if args.abduct_steps > 0 and hasattr(m, 'pearl_abduct'):
                        o = m.pearl_abduct(d, steps=args.abduct_steps, lr=args.abduct_lr, reg=args.abduct_reg)
                    else:
                        with torch.no_grad():
                            o = m(d)
                    return {k: _detach_val(v) for k, v in o.items() if k in KEEP_KEYS}

            def infer(d):
                chunks = []
                for ix in torch.arange(len(d['x']), device=device).split(16):
                    sub = subset(d, ix)
                    if is_base:
                        with torch.no_grad():
                            chunks.append(run(sub))
                    else:
                        chunks.append(run(sub))
                return combine(chunks)

            cuts = {}
            if flavor in ('ours', 'ncii'):
                val_out = infer(sets['val'])
                val_g = contact_graph(sets['val'], val_out, {})
                cuts = {k: v['cut'] for k, v in val_g.items() if isinstance(v, dict) and 'cut' in v}

            for split in splits:
                d = sets[split]
                o = infer(d)
                row = {}
                if flavor != 'ncii':
                    row.update(prediction(d, o, domain, flavor))
                if flavor in ('ours', 'ncii'):
                    row['graph'] = contact_graph(d, o, cuts)
                if flavor == 'ours' and args.abduct_steps == 0:
                    with torch.no_grad():
                        if 'off' in d:
                            row['edit'] = edits(model, d)
                        elif native_path_9(domain, split).exists():
                            d_full = load_9(domain, split, device, labels=True)
                            row['edit'] = pushing_edits(model, d_full, domain)
                        if native_path_9(domain, split).exists():
                            d_full = load_9(domain, split, device, labels=True)
                            row['native'] = native_metrics(model, d_full, domain)
                results[domain][split][name] = row
                print(f's39(K={args.abduct_steps}) {domain:12s} {split:18s} {name:28s} delta={row.get("delta_rmse")} '
                      f'ap={row.get("graph", {}).get("contact", {}).get("ap")}', flush=True)

    def get_baselines(dom, sp):
        if dom in SUITE9_NEW:
            tbl = results[dom][sp]
            if 'cophynet_mc' not in tbl and dom in base_cache and sp in base_cache[dom]:
                tbl = base_cache[dom][sp]
            cp_mc = tbl.get('cophynet_mc', {}).get('delta_rmse')
            pt_mc = tbl.get('pets_mc', {}).get('delta_rmse')
            cp_0 = tbl.get('cophynet_orig', {}).get('delta_rmse')
            pt_0 = tbl.get('pets_orig', {}).get('delta_rmse')
            b_mc = min(cp_mc, pt_mc) if (cp_mc is not None and pt_mc is not None) else None
            b_9d = min(cp_0, pt_0) if (cp_0 is not None and pt_0 is not None) else None
            return b_mc, b_9d
        b_mc = s6_sum[dom][sp]['best_mc_baseline_delta_rmse']
        if dom in ('collisioncf', 'pickandplace'):
            t = s6_met[dom][sp]
            b_9d = min(t['cophynet_orig']['delta_rmse'], t['pets_orig']['delta_rmse'])
        else:
            t = s33_met[dom][sp] if dom in ('ballscf', 'stacking2') else s32_met[dom][sp]
            b_9d = min(t['cophynet']['delta_rmse'], t['pets']['delta_rmse'])
        return b_mc, b_9d

    summary = {}
    for domain in args.domains:
        summary[domain] = {}
        for split in ('test', transfer_split_9(domain)):
            b_mc, b_9d = get_baselines(domain, split)
            row_sum = dict(
                best_mc_baseline_delta_rmse=round(b_mc, 4) if b_mc is not None else None,
                best_orig9d_delta_rmse=round(b_9d, 4) if b_9d is not None else None,
            )
            for name, m in results[domain][split].items():
                if 'delta_rmse' in m:
                    dr = m['delta_rmse']
                    row_sum[name] = dict(
                        delta_rmse=round(dr, 4),
                        reduction_mc_pct=round(100.0 * (b_mc - dr) / b_mc, 2) if b_mc else None,
                        reduction_9d_pct=round(100.0 * (b_9d - dr) / b_9d, 2) if b_9d else None,
                        contact_ap=round(m['graph']['contact']['ap'], 4) if 'graph' in m and m['graph']['contact']['ap'] is not None else None,
                    )
                elif 'graph' in m:
                    row_sum[name] = dict(
                        contact_ap=round(m['graph']['contact']['ap'], 4) if m['graph']['contact']['ap'] is not None else None,
                        contact_ber=round(m['graph']['contact']['ber'], 4) if m['graph']['contact']['ber'] is not None else None,
                    )
            summary[domain][split] = row_sum

    OUT.mkdir(parents=True, exist_ok=True)
    suf = f'_{args.tag}' if args.tag else (f'_k{args.abduct_steps}' if args.abduct_steps > 0 else '')
    (OUT / f'metrics{suf}.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (OUT / f'summary{suf}.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
