"""Stage 38: Unified evaluation for 100% Pure-Neural PureNeuralWhatIf:
  - Counterfactual delta_rmse vs fair MC & original 9D baselines (7-dom & 9-dom)
  - Causal Graph AP / BER (both supervised & 100% unsupervised graph discovery)
  - Pure-neural test-time Pearl MAP abduction (K=0 vs K=5 on generic alpha, u)
  - Action-Invariant Round-Trip consistency (cos_sim of m across actions)
  - Coupled Individual Probability-of-Harm AUROC / Brier / Variance Reduction (1 - rho)
  - Machine-precision zero-edge action/reset causal leak verification (0.00e+00)
"""
import argparse
import json
import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import whatif.effects.evaluate as _eff_eval
import whatif.shortstep.evaluate as _ss_eval
from whatif.effects.data import subset
from whatif.effects.evaluate import combine, contact_graph, edits, prediction
from whatif.effects.fit import paired_actions
from whatif.effects.model import contrast
from whatif.multiconvex.evaluate import KEEP_KEYS
from whatif.shortstep.evaluate import native_metrics, pushing_edits
from whatif.suite6.data import ALL_DOMAINS_7
from whatif.suite9.data import ALL_DOMAINS_9, SUITE9_NEW, UNIT_9, load_9, native_path_9, transfer_split_9
from .fit import CONFIGS, OUT, build_model
from .fit_dir import DIR_CONFIGS, build_dir_model
from .fit_op import OP_CONFIGS, build_op_model
from .model import extract_generic, valid_pair_mask

_eff_eval.UNIT.update(UNIT_9)
_ss_eval.UNIT.update(UNIT_9)


def _detach_val(v):
    if isinstance(v, torch.Tensor):
        return v.detach()
    if isinstance(v, tuple):
        return tuple(_detach_val(x) for x in v)
    return v


def restore_nscm(name, device):
    kind = name.removesuffix('-calibrated')
    if kind in DIR_CONFIGS:
        model = build_dir_model(kind).to(device)
    elif kind in OP_CONFIGS:
        model = build_op_model(kind).to(device)
    else:
        model = build_model(kind).to(device)
    model.load_state_dict(torch.load(OUT / f'{name}.pt', map_location=device)['model'])
    return model.eval()


@torch.no_grad()
def directed_graph_diagnostics(d, o):
    """Quantify directed causal asymmetry & actuator-to-passive directional alignment."""
    edge_key = 'dir_edge' if 'dir_edge' in o else 'edge'
    p = o[edge_key].sigmoid()                                # (B, K, T, N, N)
    p_rev = p.transpose(-1, -2)
    valid = d['valid'] if 'valid' in d else (d['role'].sum(dim=-1) > 0.5).float()
    pm = valid_pair_mask(valid)[:, None, None] > 0.5         # (B, 1, 1, N, N)
    p_max = torch.maximum(p, p_rev)
    active = pm & (p_max > 0.25)
    asym = float(((p - p_rev).abs() / p_max.clamp_min(1e-4))[active].mean().item()) if active.any() else 0.0

    # Actuator -> passive alignment: on active pairs (i acted, j unacted), fraction with p_{i->j} > p_{j->i}
    acted = (d['a'].abs().sum(dim=-1) > 1e-6)                # (B, K, N)
    act_to_pass = (acted[:, :, None, :, None] & (~acted[:, :, None, None, :])) & active
    if act_to_pass.any():
        gap = (p - p_rev)[act_to_pass]
        align = float(((gap > 1e-4).float() + 0.5 * (gap.abs() <= 1e-4).float()).mean().item())
        mean_gap = float(gap.mean().item())
    else:
        align, mean_gap = None, None
    return dict(
        edge_asymmetry=round(asym, 4),
        acted_to_passive_align=round(align, 4) if align is not None else None,
        acted_to_passive_gap=round(mean_gap, 4) if mean_gap is not None else None,
    )


@torch.no_grad()
def zero_edge_leak_test(model, d):
    """Verify exact 0.00e+00 causal isolation when all inter-object edges are disabled."""
    sub = subset(d, torch.arange(min(8, len(d['x'])), device=d['x'].device))
    g = extract_generic(sub, model.attr_dim)
    facts = model._abduct(g, sub, soft=0.0)
    b, k, n = g['a'].shape[:3]
    # Zero out EVERY edge (keep = 0) and compare two different action/reset branches on unacted nodes
    keep0 = torch.zeros((b, k + 1, n, n), device=g['x'].device)
    ref_a = torch.zeros_like(g['a'][:, :1])
    ref_r = torch.zeros_like(g['reset'][:, :1])
    a_all = torch.cat([g['a'], ref_a], dim=1)
    r_all = torch.cat([g['reset'], ref_r], dim=1)
    out = model._rollout(g, sub, facts, a_all, r_all, ref_slot=k, keep=keep0, soft=0.0)
    p = out['pose'][:, :k]
    p_ref = out['pose'][:, k:k + 1]
    acted = (g['a'].abs().sum(dim=-1) > 1e-6) | (g['reset'].abs().sum(dim=-1) > 1e-6)
    unacted = (~acted) & (g['valid'][:, None] > 0.5)
    diff = (p - p_ref).abs().amax(dim=(-1, -3))              # (B, K, N)
    return float(diff[unacted].max().item()) if unacted.any() else 0.0


@torch.no_grad()
def round_trip_and_harm_diagnostics(model, d, o):
    """Measure Action-Invariant Round-Trip consistency AND coupled Probability-of-Harm calibration."""
    out = {}
    g = extract_generic(d, model.attr_dim)
    valid = g['valid'] > 0.5

    # 1. Action-Invariant Round-Trip consistency across true counterfactual branches
    if model.use_abduct:
        m_fact = o['m'] if 'm' in o else model._abduct(g, d, soft=0.0)['m']
        cos_list, l2_list = [], []
        for br in range(g['a'].size(1)):
            cf_seq = torch.cat([(g['x'] + g['reset'][:, br])[:, None], d['pose'][:, br]], dim=1)
            _, _, m_cf = model.abduction.encode_mechanisms(cf_seq, g['a'][:, br], d['widths'], g['attr'], g['valid'])
            c = torch.nn.functional.cosine_similarity(m_fact[valid], m_cf[valid], dim=-1)
            cos_list.append(float(c.mean().item()))
            l2_list.append(float((m_fact[valid] - m_cf[valid]).norm(dim=-1).mean().item()))
        out['round_trip_cos'] = round(float(np.mean(cos_list)), 4)
        out['round_trip_l2'] = round(float(np.mean(l2_list)), 4)

    # 2. Coupled Individual Probability-of-Harm & Variance Reduction (1 - rho) on rewards
    if 'reward' in d and float(d['reward'].std().item()) > 1e-4 and 'r_dist' in o:
        i_idx, j_idx = paired_actions(d['a'])
        r_true = d['reward'].sum(dim=-1)                     # (B, K) cumulative episode reward
        r_pred = o['reward'].sum(dim=-1)                     # (B, K)
        # Ground-truth advantage & harm event: switching i -> j causes harm if R(j) < R(i)
        adv_true = (r_true[:, j_idx] - r_true[:, i_idx]).reshape(-1)
        harm_true = (adv_true < 0.0).float()

        # Coupled mixture Gaussian distribution of cumulative reward difference R(j) - R(i) via exact contrast()
        r_off, r_sd, r_load = o['r_dist']                    # each (B, K, T, C)
        w = o['w']                                           # (B, C)
        # Aggregate per-step distributions across episode horizon T
        ep_dist = (r_off.sum(dim=2), r_sd.square().sum(dim=2).sqrt(), r_load.sum(dim=2))
        d_mu_c, d_sd_c, w_c = contrast(r_pred, ep_dist, w, j_idx, i_idx, independent=False)
        phi_c = 0.5 * (1.0 + torch.erf(-d_mu_c / (d_sd_c.clamp_min(1e-4) * math.sqrt(2.0))))
        p_harm_coupled = (phi_c * w_c[:, None, :]).sum(dim=-1).reshape(-1).clamp(1e-5, 1.0 - 1e-5)

        d_mu_m, d_sd_m, w_m = contrast(r_pred, ep_dist, w, j_idx, i_idx, independent=True)
        phi_m = 0.5 * (1.0 + torch.erf(-d_mu_m / (d_sd_m.clamp_min(1e-4) * math.sqrt(2.0))))
        p_harm_marg = (phi_m * w_m[:, None, :]).sum(dim=-1).reshape(-1).clamp(1e-5, 1.0 - 1e-5)

        # Correlation rho of outcomes across paired branches (main.tex variance reduction 1 - rho)
        ri_f, rj_f = r_true[:, i_idx].reshape(-1), r_true[:, j_idx].reshape(-1)
        ri_c, rj_c = ri_f - ri_f.mean(), rj_f - rj_f.mean()
        rho_true = float((ri_c * rj_c).sum() / (ri_c.norm() * rj_c.norm()).clamp_min(1e-6))
        pi_f, pj_f = r_pred[:, i_idx].reshape(-1), r_pred[:, j_idx].reshape(-1)
        pi_c, pj_c = pi_f - pi_f.mean(), pj_f - pj_f.mean()
        rho_pred = float((pi_c * pj_c).sum() / (pi_c.norm() * pj_c.norm()).clamp_min(1e-6))

        y_np = harm_true.cpu().numpy()
        pc_np = p_harm_coupled.cpu().numpy()
        pm_np = p_harm_marg.cpu().numpy()
        active = adv_true.abs().cpu().numpy() > 0.01
        if active.sum() > 20 and len(np.unique(y_np[active])) == 2:
            out['harm_auroc_coupled'] = round(float(roc_auc_score(y_np[active], pc_np[active])), 4)
            out['harm_auroc_marginal'] = round(float(roc_auc_score(y_np[active], pm_np[active])), 4)
            out['harm_brier_coupled'] = round(float(np.mean((pc_np[active] - y_np[active]) ** 2)), 4)
            out['harm_brier_marginal'] = round(float(np.mean((pm_np[active] - y_np[active]) ** 2)), 4)
            # Safe-switch precision: among switches predicted safe (p_harm <= 0.25), how often truly non-harmful?
            safe = active & (pc_np <= 0.25)
            out['safe_switch_rate'] = round(float(safe.mean()), 4)
            out['safe_switch_nonharm_pct'] = round(float((1.0 - y_np[safe]).mean() * 100.0), 2) if safe.any() else None
            out['outcome_rho_true'] = round(rho_true, 4)
            out['outcome_rho_pred'] = round(rho_pred, 4)
            out['var_reduction_factor'] = round(max(0.0, 1.0 - rho_pred), 4)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--domains', nargs='+', default=list(ALL_DOMAINS_7))
    p.add_argument('--models', nargs='+')
    p.add_argument('--abduct-steps', type=int, default=0)
    p.add_argument('--abduct-lr', type=float, default=0.12)
    p.add_argument('--abduct-reg-alpha', type=float, default=0.25)
    p.add_argument('--abduct-reg-u', type=float, default=0.35)
    p.add_argument('--tag', default='')
    args = p.parse_args()

    avail = [f'{k}-calibrated' for k in CONFIGS if (OUT / f'{k}-calibrated.pt').exists()]
    models = args.models or avail
    device = args.device

    s6_sum = json.loads((OUT.parent / 'suite6/summary.json').read_text())
    s6_met = json.loads((OUT.parent / 'suite6/metrics.json').read_text())
    s37_sum = json.loads((OUT.parent / 'liecontact/summary.json').read_text())
    s33_met = json.loads((OUT.parent / 'benchmarks/metrics.json').read_text())
    s32_met = json.loads((OUT.parent / 'deltagraph/metrics.json').read_text())
    s9_base_path = OUT.parent / 'suite9/metrics_baselines.json'
    s9_base = json.loads(s9_base_path.read_text()) if s9_base_path.exists() else {}

    def get_baselines(dom, sp):
        if dom in SUITE9_NEW:
            t = s9_base[dom][sp]
            b_mc = min(t['cophynet_mc']['delta_rmse'], t['pets_mc']['delta_rmse'])
            b_9d = min(t['cophynet_orig']['delta_rmse'], t['pets_orig']['delta_rmse'])
            return b_mc, b_9d
        b_mc = s6_sum[dom][sp]['best_mc_baseline_delta_rmse']
        if dom in ('collisioncf', 'pickandplace'):
            t = s6_met[dom][sp]
            b_9d = min(t['cophynet_orig']['delta_rmse'], t['pets_orig']['delta_rmse'])
        else:
            t = s33_met[dom][sp] if dom in ('ballscf', 'stacking2') else s32_met[dom][sp]
            b_9d = min(t['cophynet']['delta_rmse'], t['pets']['delta_rmse'])
        return b_mc, b_9d

    results = {}
    diags = {}
    for domain in args.domains:
        tr = transfer_split_9(domain)
        splits = ('test', tr)
        sets = {s: load_9(domain, s, device, labels=False) for s in ('val', *splits)}
        results[domain] = {s: {} for s in splits}

        for name in models:
            model = restore_nscm(name, device)

            def infer(d):
                chunks = []
                for ix in torch.arange(len(d['x']), device=device).split(20):
                    sub = subset(d, ix)
                    if args.abduct_steps > 0:
                        o = model.pearl_abduct(sub, steps=args.abduct_steps, lr=args.abduct_lr,
                                               reg_alpha=args.abduct_reg_alpha, reg_u=args.abduct_reg_u)
                    else:
                        with torch.no_grad():
                            o = model(sub)
                    keep = {k: _detach_val(v) for k, v in o.items() if k in KEEP_KEYS or k in ('m', 'dir_edge')}
                    chunks.append(keep)
                return combine(chunks)

            val_out = infer(sets['val'])
            val_g = contact_graph(sets['val'], val_out, {})
            cuts = {k: v['cut'] for k, v in val_g.items() if isinstance(v, dict) and 'cut' in v}

            for split in splits:
                d = sets[split]
                o = infer(d)
                row = prediction(d, o, domain, 'ours')
                row['graph'] = contact_graph(d, o, cuts)
                row['directed_diag'] = directed_graph_diagnostics(d, o)
                if args.abduct_steps == 0:
                    row['rt_harm'] = round_trip_and_harm_diagnostics(model, d, o)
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
                b_mc, b_9d = get_baselines(domain, split)
                r_mc = 100.0 * (b_mc - row['delta_rmse']) / b_mc
                print(f'nscm(K={args.abduct_steps}) {domain:12s} {split:18s} {name:26s} delta={row["delta_rmse"]:.4f} '
                      f'redMC={r_mc:+.2f}% ap={row["graph"]["contact"]["ap"]:.4f}', flush=True)

            if args.abduct_steps == 0 and domain in ('cophy', 'pusht'):
                diags.setdefault(name, {})[f'zero_edge_leak_{domain}'] = zero_edge_leak_test(model, sets['test'])

    summary = {}
    for domain in args.domains:
        summary[domain] = {}
        for split in ('test', transfer_split_9(domain)):
            b_mc, b_9d = get_baselines(domain, split)
            s37_sub = s37_sum[domain][split]['lc_shared7_sub2_s2-calibrated']['delta_rmse'] if domain in s37_sum else None
            row_sum = dict(
                best_mc_baseline_delta_rmse=round(b_mc, 4),
                best_orig9d_delta_rmse=round(b_9d, 4),
                stage37_sub2_s2_delta_rmse=round(s37_sub, 4) if s37_sub is not None else None,
            )
            for name, m in results[domain][split].items():
                dr = m['delta_rmse']
                row_sum[name] = dict(
                    delta_rmse=round(dr, 4),
                    reduction_mc_pct=round(100.0 * (b_mc - dr) / b_mc, 2),
                    reduction_9d_pct=round(100.0 * (b_9d - dr) / b_9d, 2),
                    gain_over_s37_pct=round(100.0 * (s37_sub - dr) / s37_sub, 2) if s37_sub else None,
                    contact_ap=round(m['graph']['contact']['ap'], 4),
                    contact_ber=round(m['graph']['contact']['ber'], 4),
                    directed_ap=round(m['graph']['directed']['ap'], 4) if 'directed' in m['graph'] and m['graph']['directed']['ap'] is not None else None,
                    directed_ber=round(m['graph']['directed']['ber'], 4) if 'directed' in m['graph'] and m['graph']['directed']['ber'] is not None else None,
                    edge_asymmetry=m.get('directed_diag', {}).get('edge_asymmetry'),
                    acted_to_passive_align=m.get('directed_diag', {}).get('acted_to_passive_align'),
                    rt_cos=m.get('rt_harm', {}).get('round_trip_cos'),
                    harm_auroc=m.get('rt_harm', {}).get('harm_auroc_coupled'),
                )
            summary[domain][split] = row_sum

    OUT.mkdir(parents=True, exist_ok=True)
    suf = f'_{args.tag}' if args.tag else (f'_k{args.abduct_steps}' if args.abduct_steps > 0 else '')
    (OUT / f'metrics{suf}.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (OUT / f'summary{suf}.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    if diags:
        (OUT / f'diagnostics{suf}.json').write_text(json.dumps(diags, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
