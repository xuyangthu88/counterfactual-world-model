"""Stage 36: Unified 7-benchmark evaluation (dual-compared vs fair *_mc/*_geo AND original 9D baselines)."""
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
from whatif.geometry.baselines import (
    cophy_geo_predict,
    ncii_geo_predict,
    pets_geo_predict,
    restore_cophy_geo,
    restore_ncii_geo,
    restore_pets_geo,
)
from whatif.multiconvex.baselines import (
    OUT as MC5_BASE_OUT,
    CoPhyNetMC,
    NCIIMC,
    cophy_mc_predict,
    ncii_mc_predict,
    pets_mc_predict,
    restore_cophy_mc,
    restore_ncii_mc,
    restore_pets_mc,
)
from whatif.multiconvex.evaluate import KEEP_KEYS, pusht_mc_diagnostics
from whatif.multiconvex.fit import OUT as MC5_OUT, build_model as build_mc5_model
from whatif.shortstep.evaluate import native_metrics, pushing_edits
from .baselines import OUT as S6_BASE_OUT
from .data import ALL_DOMAINS_7, SUITE6_NEW, UNIT_7, load_7, native_path_7, transfer_split_7
from .fit import CONFIGS, OUT, build_model

_eff_eval.UNIT.update(UNIT_7)
_ss_eval.UNIT.update(UNIT_7)


def restore_world7(name, device):
    kind = name.removesuffix('-calibrated')
    if kind in CONFIGS:
        model = build_model(kind).to(device)
        model.load_state_dict(torch.load(OUT / f'{name}.pt', map_location=device)['model'])
        return model.eval()
    model = build_mc5_model(kind).to(device)
    model.load_state_dict(torch.load(MC5_OUT / f'{name}.pt', map_location=device)['model'])
    return model.eval()


def restore_s6_base(kind, domain, device):
    if kind == 'cophynet_orig':
        m = cophy_class()().to(device)
        m.load_state_dict(torch.load(S6_BASE_OUT / f'cophynet-{domain}.pt', map_location=device))
        return m.eval()
    if kind == 'pets_orig':
        ck = torch.load(S6_BASE_OUT / f'pets-{domain}.pt', map_location=device)
        m = pets_build(ck['in_size'], ck['out_size'], device, ck['learned_rewards'])
        m.load_state_dict(ck['model'])
        m.input_normalizer.mean, m.input_normalizer.std = ck['mean'], ck['std']
        m.model.set_elite(ck['elites'])
        return m.eval()
    if kind == 'ncii_orig':
        st = torch.load(S6_BASE_OUT / f'ncii-{domain}.pt', map_location=device)
        m = NCII(st['n']).to(device)
        m.load_state_dict(st['model'])
        return m.eval()
    if kind == 'cophynet_mc':
        m = CoPhyNetMC().to(device)
        m.load_state_dict(torch.load(S6_BASE_OUT / f'cophynet_mc-{domain}.pt', map_location=device))
        return m.eval()
    if kind == 'pets_mc':
        ck = torch.load(S6_BASE_OUT / f'pets_mc-{domain}.pt', map_location=device)
        m = pets_build(ck['in_size'], ck['out_size'], device, ck['learned_rewards'])
        m.load_state_dict(ck['model'])
        m.input_normalizer.mean, m.input_normalizer.std = ck['mean'], ck['std']
        m.model.set_elite(ck['elites'])
        return m.eval()
    if kind == 'ncii_mc':
        st = torch.load(S6_BASE_OUT / f'ncii_mc-{domain}.pt', map_location=device)
        m = NCIIMC(st['n']).to(device)
        m.load_state_dict(st['model'])
        return m.eval()
    raise ValueError(kind)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--domains', nargs='+', default=list(ALL_DOMAINS_7))
    p.add_argument('--models', nargs='+')
    args = p.parse_args()

    avail = [f'{k}-calibrated' for k in CONFIGS if (OUT / f'{k}-calibrated.pt').exists()]
    if (MC5_OUT / 'mc_shared5_hop3-calibrated.pt').exists():
        avail.append('mc_shared5_hop3-calibrated')
    default_models = [*avail, 'cophynet_mc', 'pets_mc', 'ncii_mc']
    models = args.models or default_models
    device = args.device
    results = {}

    for domain in args.domains:
        tr = transfer_split_7(domain)
        splits = ('test', tr)
        sets = {s: load_7(domain, s, device, labels=False) for s in ('val', *splits)}
        results[domain] = {s: {} for s in splits}
        dom_models = list(models)
        if domain in SUITE6_NEW and not args.models:
            dom_models = [*dom_models, 'cophynet_orig', 'pets_orig', 'ncii_orig']

        for name in dom_models:
            if name in ('cophynet_orig', 'pets_orig', 'ncii_orig'):
                if domain not in SUITE6_NEW:
                    continue
                model = restore_s6_base(name, domain, device)
                if name == 'cophynet_orig':
                    flavor = 'cophynet'
                    run = lambda d, m=model: {'pose': cophy_predict(m, d)['pose'], 'reward': None}
                elif name == 'pets_orig':
                    flavor = 'pets'
                    torch.manual_seed(345)
                    rng = torch.Generator(device=device).manual_seed(345)
                    run = lambda d, m=model, r=rng: pets_predict(m, d, r)
                else:
                    flavor = 'ncii'
                    run = lambda d, m=model: ncii_predict(m, d)
            elif name == 'cophynet_mc':
                if domain in SUITE6_NEW:
                    model = restore_s6_base('cophynet_mc', domain, device)
                    run = lambda d, m=model: {'pose': cophy_mc_predict(m, d)['pose'], 'reward': None}
                elif (MC5_BASE_OUT / f'cophynet_mc-{domain}.pt').exists():
                    model = restore_cophy_mc(domain, device)
                    run = lambda d, m=model: {'pose': cophy_mc_predict(m, d)['pose'], 'reward': None}
                else:
                    model = restore_cophy_geo(domain, device)
                    run = lambda d, m=model: {'pose': cophy_geo_predict(m, d)['pose'], 'reward': None}
                flavor = 'cophynet'
            elif name == 'pets_mc':
                torch.manual_seed(345)
                rng = torch.Generator(device=device).manual_seed(345)
                if domain in SUITE6_NEW:
                    model = restore_s6_base('pets_mc', domain, device)
                    run = lambda d, m=model, r=rng: pets_mc_predict(m, d, r)
                elif (MC5_BASE_OUT / f'pets_mc-{domain}.pt').exists():
                    model = restore_pets_mc(domain, device)
                    run = lambda d, m=model, r=rng: pets_mc_predict(m, d, r)
                else:
                    model = restore_pets_geo(domain, device)
                    run = lambda d, m=model, r=rng: pets_geo_predict(m, d, r)
                flavor = 'pets'
            elif name == 'ncii_mc':
                if domain in SUITE6_NEW:
                    model = restore_s6_base('ncii_mc', domain, device)
                    run = lambda d, m=model: ncii_mc_predict(m, d)
                elif (MC5_BASE_OUT / f'ncii_mc-{domain}.pt').exists():
                    model = restore_ncii_mc(domain, device)
                    run = lambda d, m=model: ncii_mc_predict(m, d)
                else:
                    model = restore_ncii_geo(domain, device)
                    run = lambda d, m=model: ncii_geo_predict(m, d)
                flavor = 'ncii'
            else:
                model = restore_world7(name, device)
                flavor = 'ours'
                run = lambda d, m=model: {k: v for k, v in m(d).items() if k in KEEP_KEYS}

            def infer(d):
                return combine([run(subset(d, ix)) for ix in torch.arange(len(d['x']), device=device).split(16)])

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
                if flavor == 'ours':
                    if 'off' in d:
                        row['edit'] = edits(model, d)
                    elif native_path_7(domain, split).exists():
                        d_full = load_7(domain, split, device, labels=True)
                        row['edit'] = pushing_edits(model, d_full, domain)
                    if native_path_7(domain, split).exists():
                        d_full = load_7(domain, split, device, labels=True)
                        row['native'] = native_metrics(model, d_full, domain)
                results[domain][split][name] = row
                print(f's6 {domain:12s} {split:18s} {name:26s} delta={row.get("delta_rmse")} '
                      f'ap={row.get("graph", {}).get("contact", {}).get("ap")}', flush=True)

    diags = {}
    for name in avail:
        diags[name] = pusht_mc_diagnostics(restore_world7(name, device), device)
        print('s6_diag', name, json.dumps(diags[name]), flush=True)

    summary = {}
    for domain in args.domains:
        summary[domain] = {}
        for split in ('test', transfer_split_7(domain)):
            tbl = results[domain][split]
            cp = tbl.get('cophynet_mc', {}).get('delta_rmse')
            pt = tbl.get('pets_mc', {}).get('delta_rmse')
            best_b = min(cp, pt) if (cp is not None and pt is not None) else None
            best_n = ('cophynet_mc' if cp <= pt else 'pets_mc') if best_b is not None else None
            row_sum = {'best_mc_baseline': best_n, 'best_mc_baseline_delta_rmse': best_b}
            if domain in SUITE6_NEW:
                cp0 = tbl.get('cophynet_orig', {}).get('delta_rmse')
                pt0 = tbl.get('pets_orig', {}).get('delta_rmse')
                if cp0 is not None and pt0 is not None:
                    row_sum['best_orig9d_baseline'] = 'cophynet_orig' if cp0 <= pt0 else 'pets_orig'
                    row_sum['best_orig9d_delta_rmse'] = min(cp0, pt0)
            for name, m in tbl.items():
                if 'delta_rmse' in m and best_b:
                    row_sum[name] = dict(
                        delta_rmse=round(m['delta_rmse'], 4),
                        reduction_pct=round(100.0 * (best_b - m['delta_rmse']) / best_b, 2),
                        contact_ap=round(m['graph']['contact']['ap'], 4) if 'graph' in m and m['graph']['contact']['ap'] is not None else None,
                    )
            summary[domain][split] = row_sum

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (OUT / 'diagnostics.json').write_text(json.dumps(diags, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
