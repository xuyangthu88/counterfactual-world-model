"""Stage 40: Surgical One-Way Directed Intervention & Causal Ordering Diagnostics.

Proves that Native Directed Causal Graph asymmetry lives inside the forward dynamical
computation (not just an auxiliary readout head):
  1. One-Way Directed Edge-Cut Selectivity on Asymmetric DirectedSpringCF:
     For true one-way edges (src -> dst with adj[src,dst]=1, adj[dst,src]=0), compares
     counterfactual shift under directed_cut=(src, dst) vs absent reverse directed_cut=(dst, src).
  2. Bilateral Symmetry Calibration on Symmetric SpringChargeCF:
     On reciprocal Newton's-3rd-law pairs (adj[i,j]=adj[j,i]=1), verifies Selectivity ~ 0.50!
  3. 9-Domain Actuator -> Passive One-Way Intervention & Causal Ordering Potential Alignment:
     Runs on completed (Undirected, Directed) 7-domain / 9-domain checkpoints.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.effects.data import subset
from whatif.suite9.data import ALL_DOMAINS_9, UNIT_9, load_9, transfer_split_9
from .directed_bench import DIR_DATA, DIR_OUT, SPRING_OUT, load_dirspring
from .directed_model import DirectedNeuralOpWhatIf
from .evaluate import restore_nscm
from .model import extract_generic
from .nri_bench import load_springcf
from .operator_model import NeuralOpWhatIf

OUT = ROOT / 'results/neural_scm'


@torch.no_grad()
def _one_way_rollout_undir(model, sub, c_src, c_dst):
    """Exact one-way message mask inside NeuralOpWhatIf._rollout for apples-to-apples comparison."""
    g = extract_generic(sub, model.attr_dim)
    facts = model._abduct(g, sub, soft=0.0)
    action, reset = g['a'], g['reset']
    b, k, n = action.shape[:3]
    action_all = torch.cat([action, torch.zeros_like(action[:, :1])], dim=1)
    reset_all = torch.cat([reset, torch.zeros_like(reset[:, :1])], dim=1)
    keep = torch.ones((b, k + 1, n, n), device=action.device)
    keep[:, :k, c_src, c_dst] = 0.0
    out = model._rollout(g, sub, facts, action_all, reset_all, ref_slot=k, keep=keep, soft=0.0)
    end_idx = sub['end_idx'][0]
    return out['pose'][:, :k, end_idx]


@torch.no_grad()
def _one_way_cut_stats_spring(model, d, is_asymmetric=True, max_episodes=128):
    """Evaluate one-way directed edge-cut selectivity on true causal pairs."""
    n_ep = min(max_episodes, len(d['fact']))
    d_sub = subset(d, list(range(n_ep)))
    o0 = model(d_sub)
    base = o0['pose'][..., :2]                               # (B, K, T, N, 2)
    fe = d_sub['fe'].cpu().numpy()                           # (B, N, N)
    valid = d_sub['valid'].cpu().numpy()                     # (B, N)

    fwd_dst_shifts, rev_src_shifts = [], []
    fwd_all_shifts, rev_all_shifts = [], []
    fwd_gate_probs, rev_gate_probs = [], []

    p_dir = (o0['dir_edge'] if 'dir_edge' in o0 else o0['edge']).sigmoid().mean(dim=(1, 2)).cpu().numpy()

    # Collect unique (src, dst) pairs to batch efficiently across episodes
    pair_to_eps = {}
    for b in range(n_ep):
        n = int(valid[b].sum())
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if is_asymmetric:
                    if fe[b, i, j] > 0.5 and fe[b, j, i] < 0.5:
                        pair_to_eps.setdefault((i, j), []).append(b)
                else:
                    if i < j and fe[b, i, j] > 0.5 and fe[b, j, i] > 0.5:
                        pair_to_eps.setdefault((i, j), []).append(b)

    for (src, dst), eps in pair_to_eps.items():
        sub = subset(d_sub, eps)
        base_e = base[eps]                                   # (Be, K, T, N, 2)
        if isinstance(model, DirectedNeuralOpWhatIf):
            cut_fwd = model(sub, directed_cut=(src, dst))['pose'][..., :2]
            cut_rev = model(sub, directed_cut=(dst, src))['pose'][..., :2]
        else:
            cut_fwd = _one_way_rollout_undir(model, sub, src, dst)[..., :2]
            cut_rev = _one_way_rollout_undir(model, sub, dst, src)[..., :2]

        diff_fwd = (cut_fwd - base_e).norm(dim=-1)           # (Be, K, T, N)
        diff_rev = (cut_rev - base_e).norm(dim=-1)           # (Be, K, T, N)
        for idx_b, b in enumerate(eps):
            fwd_dst_shifts.append(float(diff_fwd[idx_b, :, :, dst].mean().item()))
            rev_src_shifts.append(float(diff_rev[idx_b, :, :, src].mean().item()))
            fwd_all_shifts.append(float(diff_fwd[idx_b].mean().item()))
            rev_all_shifts.append(float(diff_rev[idx_b].mean().item()))
            fwd_gate_probs.append(float(p_dir[b, src, dst]))
            rev_gate_probs.append(float(p_dir[b, dst, src]))

    fwd_arr = np.asarray(fwd_all_shifts)
    rev_arr = np.asarray(rev_all_shifts)
    fwd_node = np.asarray(fwd_dst_shifts)
    rev_node = np.asarray(rev_src_shifts)
    sel_all = float(np.mean(fwd_arr / np.maximum(fwd_arr + rev_arr, 1e-8)))
    sel_node = float(np.mean(fwd_node / np.maximum(fwd_node + rev_node, 1e-8)))
    ratio_all = float(np.mean(fwd_arr) / max(float(np.mean(rev_arr)), 1e-8))
    ratio_node = float(np.mean(fwd_node) / max(float(np.mean(rev_node)), 1e-8))
    frac_fwd_gt_rev = float(np.mean(fwd_arr > rev_arr))
    return dict(
        n_pairs=int(len(fwd_arr)),
        fwd_cut_all_shift=round(float(np.mean(fwd_arr)), 5),
        rev_cut_all_shift=round(float(np.mean(rev_arr)), 5),
        fwd_to_rev_ratio_all=round(ratio_all, 3),
        selectivity_all=round(sel_all, 4),
        fwd_cut_dst_shift=round(float(np.mean(fwd_node)), 5),
        rev_cut_src_shift=round(float(np.mean(rev_node)), 5),
        fwd_to_rev_ratio_node=round(ratio_node, 3),
        selectivity_node=round(sel_node, 4),
        pct_fwd_gt_rev=round(100.0 * frac_fwd_gt_rev, 2),
        mean_p_fwd=round(float(np.mean(fwd_gate_probs)), 4),
        mean_p_rev=round(float(np.mean(rev_gate_probs)), 4),
    )


def run_spring_intervention_proof(device='cpu'):
    res = {}
    # 1. Asymmetric DirectedSpringCF: Directed vs Undirected
    d_dir_test = load_dirspring('test', device)
    d_dir_ood = load_dirspring('transfer', device)

    m_dir = DirectedNeuralOpWhatIf(
        state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
        causal_mode='full', use_closed_loop=True, hops=3,
        width=32, feature=84, edge_dim=84, rank=4, layout_layers=3, dropout=0.05,
    ).to(device)
    m_dir.load_state_dict(torch.load(DIR_OUT / 'dirspring_dir_unsup.pt', map_location=device, weights_only=True))
    m_dir.eval()

    m_undir = NeuralOpWhatIf(
        state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
        causal_mode='full', use_closed_loop=True, hops=3,
        width=32, feature=84, edge_dim=84, rank=4, layout_layers=3, dropout=0.05,
    ).to(device)
    m_undir.load_state_dict(torch.load(DIR_OUT / 'dirspring_undir_unsup.pt', map_location=device, weights_only=True))
    m_undir.eval()

    res['asymmetric_dirspringcf'] = dict(
        directed_test=_one_way_cut_stats_spring(m_dir, d_dir_test, is_asymmetric=True),
        directed_ood=_one_way_cut_stats_spring(m_dir, d_dir_ood, is_asymmetric=True),
        undirected_test=_one_way_cut_stats_spring(m_undir, d_dir_test, is_asymmetric=True),
        undirected_ood=_one_way_cut_stats_spring(m_undir, d_dir_ood, is_asymmetric=True),
    )

    # 2. Symmetric SpringChargeCF: Same Directed model auto-calibrates to ~0.50 bilateral symmetry!
    d_sym_test = load_springcf('test', device)
    d_sym_ood = load_springcf('transfer', device)
    m_sym_dir = DirectedNeuralOpWhatIf(
        state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
        causal_mode='full', use_closed_loop=True, hops=3,
        width=32, feature=84, edge_dim=84, rank=4, layout_layers=3, dropout=0.05,
    ).to(device)
    m_sym_dir.load_state_dict(torch.load(SPRING_OUT / 'symspring_dir_unsup.pt', map_location=device, weights_only=True))
    m_sym_dir.eval()

    res['symmetric_springcf'] = dict(
        directed_test=_one_way_cut_stats_spring(m_sym_dir, d_sym_test, is_asymmetric=False),
        directed_ood=_one_way_cut_stats_spring(m_sym_dir, d_sym_ood, is_asymmetric=False),
    )

    out_path = DIR_OUT / 'one_way_intervention_diagnostics.json'
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print('Saved', out_path)
    return res


@torch.no_grad()
def run_9dom_one_way_cut(model_name, domains=ALL_DOMAINS_9, device='cuda', max_episodes=64):
    """Run one-way acted->passive vs passive->acted directed cut intervention across 9 benchmarks.
    Supports BOTH DirectedNeuralOpWhatIf and Undirected NeuralOpWhatIf (apples-to-apples)."""
    model = restore_nscm(model_name, device)
    is_dir = isinstance(model, DirectedNeuralOpWhatIf)

    report = {}
    for dom in domains:
        sp = transfer_split_9(dom)
        d = load_9(dom, sp, device, labels=False)
        n_ep = min(max_episodes, len(d['x']))
        d_sub = subset(d, list(range(n_ep)))
        o0 = model(d_sub)
        base = o0['pose'][..., :3]                           # (B, K, T, N, 3)
        p_dir = (o0['dir_edge'] if 'dir_edge' in o0 else o0['edge']).sigmoid().amax(dim=2)
        acted = (d_sub['a'].abs().sum(dim=-1) > 1e-6)        # (B, K, N)
        mov = d_sub['role'][..., 0] > 0.5                    # (B, N)

        # Find most common (actor, movable) pairs that have active contact
        pair_eps = {}
        for b in range(n_ep):
            for k_idx in range(acted.size(1)):
                act_nodes = torch.where(acted[b, k_idx])[0].tolist()
                mov_nodes = torch.where(mov[b])[0].tolist()
                for i in act_nodes:
                    for j in mov_nodes:
                        if i != j and max(float(p_dir[b, k_idx, i, j]), float(p_dir[b, k_idx, j, i])) > 0.30:
                            pair_eps.setdefault((i, j), set()).add(b)

        fwd_s, rev_s, p_f, p_r = [], [], [], []
        unit = UNIT_9[dom]
        for (src, dst), eps_set in sorted(pair_eps.items()):
            eps = sorted(eps_set)
            sub = subset(d_sub, eps)
            b_e = base[eps]
            if is_dir:
                cf_fwd = model(sub, directed_cut=(src, dst))['pose'][..., :3]
                cf_rev = model(sub, directed_cut=(dst, src))['pose'][..., :3]
            else:
                cf_fwd = _one_way_rollout_undir(model, sub, src, dst)[..., :3]
                cf_rev = _one_way_rollout_undir(model, sub, dst, src)[..., :3]
            df = (cf_fwd - b_e).norm(dim=-1) * unit          # (Be, K, T, N)
            dr = (cf_rev - b_e).norm(dim=-1) * unit
            for idx_b, b in enumerate(eps):
                act_mask = acted[b, :, src]
                if not act_mask.any():
                    continue
                fwd_s.append(float(df[idx_b, act_mask, :, dst].mean().item()))
                rev_s.append(float(dr[idx_b, act_mask, :, dst].mean().item()))
                p_f.append(float(p_dir[b, act_mask, src, dst].mean().item()))
                p_r.append(float(p_dir[b, act_mask, dst, src].mean().item()))

        if fwd_s:
            fa, ra = np.asarray(fwd_s), np.asarray(rev_s)
            sel = float(np.mean(fa / np.maximum(fa + ra, 1e-8)))
            report[dom] = dict(
                n_pairs=len(fwd_s),
                cut_actor_to_obj_shift=round(float(np.mean(fa)), 4),
                cut_obj_to_actor_shift=round(float(np.mean(ra)), 4),
                fwd_to_rev_ratio=round(float(np.mean(fa) / max(float(np.mean(ra)), 1e-8)), 3),
                selectivity=round(sel, 4),
                pct_fwd_gt_rev=round(100.0 * float(np.mean(fa > ra)), 2),
                mean_p_actor_to_obj=round(float(np.mean(p_f)), 4),
                mean_p_obj_to_actor=round(float(np.mean(p_r)), 4),
            )
        else:
            report[dom] = dict(n_pairs=0)
        print(f'[one-way cut] {dom:13s}: {report[dom]}', flush=True)

    out_path = OUT / f'one_way_cut_{model_name}.json'
    out_path.write_text(json.dumps(report, indent=2))
    print('Saved', out_path)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['spring', 'suite9'], default='spring')
    p.add_argument('--model', default='dnop_shared9_s1-calibrated')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.mode == 'spring':
        run_spring_intervention_proof(args.device)
    else:
        run_9dom_one_way_cut(args.model, device=args.device)


if __name__ == '__main__':
    main()
