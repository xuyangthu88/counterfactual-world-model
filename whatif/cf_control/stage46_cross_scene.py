"""Stage 46 Part B & C: True Cross-Scene / Cross-Domain Generalist Policy Generalization
+ Double Zero-Shot Cross-Engine PyMunk + Live CF-JEPA Additive Residual-Reuse Benchmark.

100% pure-neural, domain-agnostic, ZERO domain IDs, ZERO hardcoded physics, ZERO benchmark tricks.

Experiments:
  1. `cf_jepa_rr`: Live implementation of LeCun & Balestriero's CF-JEPA (arXiv:2611.24778)
     first-order Additive Residual Reuse:
         x_hat^{cf}(a') = f_dense(x_t, a') + [x_obs^{fact} - f_dense(x_fact0, a_fact)]
     on our matched-capacity 9-domain Dense world model (`nop_dense9-calibrated`), evaluated
     with matched 1-step (`cf_jepa_rr_1s`) and 2-step (`cf_jepa_rr_2s`) CEM across ALL 9 OOD benchmarks!
  2. `cross_scene_3fold`: True 3-Fold Leave-3-Domains-Out Cross-Domain Zero-Shot Policy Benchmark
     covering ALL 9 real benchmarks 100% ZERO-SHOT (every domain evaluated by a single shared
     generalist policy that NEVER saw that domain during training, with ZERO domain IDs!):
       - Fold 0: train on 6 -> 0-shot eval on (causalworld, pickandplace, collisioncf)
       - Fold 1: train on 6 -> 0-shot eval on (stacking2, pusht, cophy)
       - Fold 2: train on 6 -> 0-shot eval on (picking, multipush2d, ballscf)
     Compares identically structured generalist policies (all receiving the same universal MDP
     action-interface descriptor [symlog(act_scale), is_retro], ZERO domain IDs):
       - `gen_ppo`           : Generalist Model-Free PPO
       - `gen_sac`           : Generalist Off-Policy SAC
       - `gen_mbpo_ppo`      : Generalist Marginal MBPO-PPO (`nop_dense9`)
       - `gen_tdmpc2`        : Generalist TD-MPC2-style Value-Guided Marginal MPC (`nop_dense9`)
       - `gen_cf_cappo_unsup`: Generalist CF-CAPPO v7.1 using 0-label `dnop_shared9_unsup-calibrated`
                               -> logs `policy` (0s, 65ms), `fast_1pass`, `fast_2step`, AND `full`!
  3. `double_zs_pymunk`: True DOUBLE ZERO-SHOT Cross-Engine Control (`0` WM frames AND `0` policy
     episodes on unseen PyMunk `pusht`, `multipush2d` & `picking`!), training ONE generalist policy
     strictly on the 6 PyBullet/CausalWorld domains with `dnop_unseen_pusht6-calibrated` (Directed)
     vs `nop_unseen_pusht6-calibrated` (Undirected) vs `Gen-PPO/SAC/MBPO/TD-MPC2`.
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from whatif.neural_scm.model import extract_generic, mlp, symlog
from .cappo_v7 import (
    CausalGraphActorCritic,
    abduct_graph_ctx,
    cappo_v7_select_fast,
    cappo_v7_select_rerank,
)
from .policy import ObjectCentricActorCritic, build_action_tensor
from .sim_bridge import VectorControlEnv, make_wm_query, pack_obs_batch, universal_utility_torch
from .sim_worker import ALL_CTRL_DOMAINS, HORIZON
from .stage42_experiments import _action_norm_sq, mbpo_actor_mpc_plan
from .stage43_experiments import cem_plan_2step
from .train_and_eval import (
    EVAL_SEED_BASE,
    OUT,
    TRAIN_SEED_BASE,
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _directed_frontier_score,
    _unbatch_obs,
    cem_plan,
    evaluate_controller,
)
from .wm_adapters import NeuralSCMAdapter


CROSS_SCENE_FOLDS = {
    'fold0': ('causalworld', 'pickandplace', 'collisioncf'),
    'fold1': ('stacking2', 'pusht', 'cophy'),
    'fold2': ('picking', 'multipush2d', 'ballscf'),
}
PYMUNK_UNSEEN = ('pusht', 'multipush2d', 'picking')
PYBULLET_TRAIN6 = tuple(d for d in ALL_CTRL_DOMAINS if d not in PYMUNK_UNSEEN)


def _action_interface_feat(obs_batch, n_nodes):
    """Universal 7-dim MDP action-space interface descriptor [symlog(act_scale)(6), is_retro(1)].
    ZERO domain IDs; broadcast identically across all N nodes for ALL generalist RL methods!
    """
    b = obs_batch['x'].size(0)
    sc = symlog(obs_batch['act_scale'])                                 # (B, 6)
    rt = sc.new_full((b, 1), 1.0 if obs_batch['is_retro'] else 0.0)     # (B, 1)
    return torch.cat([sc, rt], dim=-1)[:, None, :].expand(b, n_nodes, 7)


# =============================================================================
# 1. Zero-Domain-ID Generalist Actor-Critics (Matched Capacity H=160 for ALL!)
# =============================================================================
class GeneralistCausalGraphActorCritic(CausalGraphActorCritic):
    """CausalGraphActorCritic + universal 7-dim MDP action-interface descriptor (0 domain IDs)."""

    def __init__(self, hidden=160, ctx_dim=18, layers=3, use_graph_attn=True, use_abstain=True, dropout=0.0):
        super().__init__(
            hidden=hidden, ctx_dim=ctx_dim, layers=layers,
            use_graph_attn=use_graph_attn, use_abstain=use_abstain, dropout=dropout,
        )
        node_in = 9 + 9 + 9 + 17 + 3 + ctx_dim + 18 + 7
        self.node_enc = mlp(node_in, hidden, hidden, dropout)

    def _encode_nodes(self, obs_batch, ctx, dir_p=None):
        x = obs_batch['x']
        fact = obs_batch['fact']
        role = obs_batch['role']
        parts = obs_batch['parts']
        pmask = obs_batch['part_mask']
        goal = obs_batch['goal']
        b, n, _ = x.shape

        valid = (role.sum(dim=-1) > 0.5).to(x)
        attr = torch.cat([role, parts.flatten(-2), pmask], dim=-1)
        ref_x = fact[:, -1] if obs_batch['is_retro'] else x
        v_fact = fact[:, -1] - fact[:, -2]

        tgt_bit = F.one_hot(obs_batch['target_idx'], num_classes=n).to(x)[..., None]
        ctrl_bit = obs_batch['ctrl_mask'][..., None]
        coll_bit = obs_batch['coll_mask'][..., None]
        a_iface = _action_interface_feat(obs_batch, n)

        feat = torch.cat([
            symlog(ref_x), symlog(ref_x - goal[:, None]), symlog(v_fact),
            attr, tgt_bit, ctrl_bit, coll_bit, symlog(ctx),
            symlog(x), symlog(fact[:, -1] - x), a_iface,
        ], dim=-1)
        h = self.node_enc(feat) * valid[..., None]

        pos = ref_x[..., :3]
        rel = pos[:, None, :, :] - pos[:, :, None, :]
        rel_geom = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1)
        if self.use_graph_attn:
            if dir_p is None:
                p_fwd = x.new_zeros((b, n, n, 1))
                p_rev = x.new_zeros((b, n, n, 1))
            else:
                p_fwd = dir_p[..., None]
                p_rev = dir_p.transpose(-1, -2)[..., None]
            rel_f = torch.cat([rel_geom, p_fwd, p_rev], dim=-1)
        else:
            rel_f = rel_geom
        vmask = valid[:, :, None] * valid[:, None, :]

        for qp, kp, vp, rb, n1, ffn, n2 in zip(
                self.q_proj, self.k_proj, self.v_proj, self.rel_bias, self.norms1, self.ffns, self.norms2):
            q = qp(h)
            k = kp(h)
            scores = torch.einsum('bih,bjh->bij', q, k) / math.sqrt(self.hidden) + rb(rel_f)[..., 0]
            scores = scores.masked_fill(vmask < 0.5, -1e4)
            attn = scores.softmax(dim=-1) * vmask
            v_in = torch.cat([h[:, None].expand(-1, n, -1, -1), rel_f], dim=-1)
            agg = torch.einsum('bij,bijh->bih', attn, vp(v_in))
            h = n1(h + agg) * valid[..., None]
            h = n2(h + ffn(h)) * valid[..., None]

        row = torch.arange(b, device=x.device)
        h_pool = (h * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_tgt = h[row, obs_batch['target_idx']]
        g_ctx = torch.cat([h_pool, h_tgt], dim=-1)
        return h, g_ctx, valid


class GeneralistObjectCentricActorCritic(ObjectCentricActorCritic):
    """Matched-capacity (hidden=160) generalist actor-critic for Gen-PPO / Gen-SAC / Gen-MBPO-PPO."""

    def __init__(self, hidden=160, ctx_dim=18, dropout=0.0):
        super().__init__(hidden=hidden, use_abducted_ctx=False, ctx_dim=ctx_dim, dropout=dropout, rich_policy=True)
        node_in = 9 + 9 + 9 + 17 + 3 + ctx_dim + 18 + 7
        self.node_enc = mlp(node_in, hidden, hidden, dropout)

    def _encode_nodes(self, obs_batch, abducted_ctx=None):
        x = obs_batch['x']
        fact = obs_batch['fact']
        fa = obs_batch['fa']
        role = obs_batch['role']
        parts = obs_batch['parts']
        pmask = obs_batch['part_mask']
        goal = obs_batch['goal']
        b, n, _ = x.shape

        valid = (role.sum(dim=-1) > 0.5).to(x)
        attr = torch.cat([role, parts.flatten(-2), pmask], dim=-1)
        ref_x = fact[:, -1] if obs_batch['is_retro'] else x
        v_fact = fact[:, -1] - fact[:, -2]

        tgt_bit = F.one_hot(obs_batch['target_idx'], num_classes=n).to(x)[..., None]
        ctrl_bit = obs_batch['ctrl_mask'][..., None]
        coll_bit = obs_batch['coll_mask'][..., None]

        cur = fact[:, :-1]
        dv = fact[:, 1:] - cur
        fa_t = fa[:, None].expand(-1, 5, -1, -1)
        f_in = self.fact_step(torch.cat([symlog(cur), symlog(dv), fa_t], dim=-1))
        self.fact_gru.flatten_parameters()
        _, h_last = self.fact_gru(f_in.transpose(1, 2).reshape(b * n, 5, -1))
        ctx = h_last.squeeze(0).reshape(b, n, self.ctx_dim)

        a_iface = _action_interface_feat(obs_batch, n)
        feat = torch.cat([
            symlog(ref_x), symlog(ref_x - goal[:, None]), symlog(v_fact),
            attr, tgt_bit, ctrl_bit, coll_bit, ctx,
            symlog(x), symlog(fact[:, -1] - x), a_iface,
        ], dim=-1)
        h = self.node_enc(feat) * valid[..., None]

        pos = ref_x[..., :3]
        rel = pos[:, None, :, :] - pos[:, :, None, :]
        rel_f = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1)
        vmask = valid[:, :, None] * valid[:, None, :]

        for qp, kp, vp, rb, n1, ffn, n2 in zip(
                self.q_proj, self.k_proj, self.v_proj, self.rel_bias, self.norms1, self.ffns, self.norms2):
            q = qp(h)
            k = kp(h)
            scores = torch.einsum('bih,bjh->bij', q, k) / math.sqrt(self.hidden) + rb(rel_f)[..., 0]
            scores = scores.masked_fill(vmask < 0.5, -1e4)
            attn = scores.softmax(dim=-1) * vmask
            v_in = torch.cat([h[:, None].expand(-1, n, -1, -1), rel_f], dim=-1)
            agg = torch.einsum('bij,bijh->bih', attn, vp(v_in))
            h = n1(h + agg) * valid[..., None]
            h = n2(h + ffn(h)) * valid[..., None]

        row = torch.arange(b, device=x.device)
        h_pool = (h * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_tgt = h[row, obs_batch['target_idx']]
        g_ctx = torch.cat([h_pool, h_tgt], dim=-1)
        return h, g_ctx, valid


class GeneralistTwinCritic(nn.Module):
    """Matched-capacity Twin Q-Critic for Generalist Off-Policy SAC."""

    def __init__(self, hidden=160, ctx_dim=18):
        super().__init__()
        self.enc1 = GeneralistObjectCentricActorCritic(hidden=hidden, ctx_dim=ctx_dim)
        self.enc2 = GeneralistObjectCentricActorCritic(hidden=hidden, ctx_dim=ctx_dim)
        self.q1_head = mlp(hidden * 3 + 6, 1, hidden, 0.0)
        self.q2_head = mlp(hidden * 3 + 6, 1, hidden, 0.0)

    def forward(self, obs_batch, node_idx, u_tanh):
        b = obs_batch['x'].size(0)
        row = torch.arange(b, device=obs_batch['x'].device)
        h1, g1, _ = self.enc1._encode_nodes(obs_batch)
        h2, g2, _ = self.enc2._encode_nodes(obs_batch)
        f1 = torch.cat([h1[row, node_idx], g1, u_tanh], dim=-1)
        f2 = torch.cat([h2[row, node_idx], g2, u_tanh], dim=-1)
        return self.q1_head(f1)[..., 0], self.q2_head(f2)[..., 0]


# =============================================================================
# 2. Live CF-JEPA-Style Additive Residual-Reuse Adapter (Balestriero & LeCun, arXiv:2611.24778)
# =============================================================================
class CFJEPAResidualAdapter:
    """Faithful state-space implementation of CF-JEPA first-order additive residual reuse:

        x_hat^{cf}(a') = f_dense(x_t, a') + [x_obs^{fact} - f_dense(x_fact0, a_fact)]

    Uses the EXACT frozen 9-domain Dense world model (`nop_dense9-calibrated`, 2.70M) with zero
    causal graph, zero counterfactual training, and zero latent abduction — isolating the exact
    difference between linear additive residual reuse vs nonlinear Directed Neural SCM abduction!
    """

    def __init__(self, dense_adapter: NeuralSCMAdapter):
        self.dense = dense_adapter
        self.model = dense_adapter.model
        self.device = dense_adapter.device

    @torch.no_grad()
    def evaluate_candidates(self, obs_batch, actions):
        b, k, n, _ = actions.shape
        zero_a = actions.new_zeros((b, 1, n, 7))
        all_a = torch.cat([actions, zero_a], dim=1)                      # (B, K+1, N, 7)
        d = make_wm_query(obs_batch, all_a)
        o = self.model(d)
        pose_seq_raw = o['pose'][:, :k]                                  # (B, K, 5, N, 9)
        pose_end_all = o['pose'][:, :, -1]                               # (B, K+1, N, 9)

        # Compute exact factual prediction f_dense(x_fact0, a_fact) to get observed residual Delta_res
        g = extract_generic(d, self.model.attr_dim)
        facts0 = self.model._abduct(g, d, soft=0.0)
        fa_act = g['fa'][:, None]                                        # (B, 1, N, 7)
        fa_rst = g['x'].new_zeros((b, 1, n, self.model.state_dim))
        f_out = self.model._rollout(
            g, d, facts0, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
            x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
            is_factual_pass=True,
        )
        pred_fact_end = f_out['pose'][:, 0, -1]                          # (B, N, 9)
        obs_fact_end = g['fact'][:, -1]                                  # (B, N, 9)
        valid = g['valid'][:, :, None]                                   # (B, N, 1)
        # First-order additive residual (exact CF-JEPA Eq. 2!)
        delta_res = (obs_fact_end - pred_fact_end) * valid               # (B, N, 9)

        pose_end_cf = pose_end_all + delta_res[:, None, :, :]            # (B, K+1, N, 9)
        # Propagate residual linearly over the 5-frame rollout window for 2-step chaining
        t_frac = torch.linspace(0.2, 1.0, pose_seq_raw.size(2), device=actions.device)[None, None, :, None, None]
        pose_seq_cf = pose_seq_raw + t_frac * delta_res[:, None, None, :, :]

        util_all, _, d_next_all, _ = universal_utility_torch(obs_batch, pose_end_cf)
        return dict(
            util=util_all[:, :k],
            util_zero=util_all[:, k],
            d_next=d_next_all[:, :k],
            pose_end=pose_end_cf[:, :k],
            pose_seq=pose_seq_cf,
        )


def run_cf_jepa_rr(domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, num_envs=16):
    """Evaluate CF-JEPA-Style Additive Residual-Reuse MPC (1-step & 2-step) across ALL 9 OOD benchmarks."""
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / 'eval_s46_cf_jepa_rr.json'
    results = json.loads(out_p.read_text()) if out_p.exists() else {}
    if all(d in results for d in domains):
        print(f'[SKIP] {out_p.name} already complete.', flush=True)
        return results

    dense_ad = NeuralSCMAdapter('nop_dense9-calibrated', dev)
    cfj_ad = CFJEPAResidualAdapter(dense_ad)
    venv = VectorControlEnv(num_envs=num_envs)
    try:
        for dom in domains:
            if dom in results:
                continue
            t0 = time.monotonic()
            r1 = evaluate_controller(
                dom, venv,
                lambda obs, t: cem_plan(cfj_ad, obs, iters=3, pop=24, elite=6, seed=100 + t),
                dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
            )
            r2 = evaluate_controller(
                dom, venv,
                lambda obs, t: cem_plan_2step(cfj_ad, obs, t, pop=48, m_ref=36, elite=8, seed=200 + t),
                dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
            )
            results[dom] = dict(rr_1step=r1, rr_2step=r2)
            print(
                f'[CF-JEPA-RR] {dom:12s} ({time.monotonic()-t0:4.1f}s) | '
                f'1S={r1["mean_return"]:+.3f}({r1["agg_gdr_pct"]:+5.1f}%,h={r1["harm_rate_pct"]:4.1f}%) | '
                f'2S={r2["mean_return"]:+.3f}({r2["agg_gdr_pct"]:+5.1f}%,h={r2["harm_rate_pct"]:4.1f}%)',
                flush=True,
            )
            out_p.write_text(json.dumps(results, indent=2) + '\n')
        for k in ('rr_1step', 'rr_2step'):
            mr = np.mean([results[d][k]['mean_return'] for d in domains])
            mg = np.mean([results[d][k]['agg_gdr_pct'] for d in domains])
            mh = np.mean([results[d][k]['harm_rate_pct'] for d in domains])
            print(f'=== [CF-JEPA-RR {k}] All-{len(domains)} ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)
    finally:
        venv.close()
    return results


# =============================================================================
# 3. Generalist Multi-Domain Trainers (100% Shared Weights, Zero Domain IDs!)
# =============================================================================
def train_generalist_ppo_or_mbpo(train_domains, venv, dev, wm_marginal=None, n_iters=12, seed=20261127):
    """Train ONE generalist PPO or MBPO-PPO policy jointly across `train_domains` (0 domain IDs)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = GeneralistObjectCentricActorCritic(hidden=160).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=6e-4, weight_decay=1e-4, eps=1e-5)
    gamma, lam = 0.92, 0.95
    bs = venv.num_envs
    replay = {d: [] for d in train_domains}

    for it in range(n_iters):
        dom_batches = []
        for di, dom in enumerate(train_domains):
            h = HORIZON[dom]
            seeds = [TRAIN_SEED_BASE + di * 10000 + it * bs + i for i in range(bs)]
            obs_list = venv.reset_batch(dom, 'train', seeds)
            t_obs, t_node, t_u, t_lp, t_val, t_rew, t_done = [], [], [], [], [], [], []
            for t in range(h):
                obs_b = pack_obs_batch(obs_list, dev)
                if wm_marginal is not None:
                    replay[dom].extend(_unbatch_obs(obs_b))
                with torch.no_grad():
                    act7, n_idx, u_raw, lp, val = policy.sample(obs_b, num_samples=1)
                step_res = venv.step_batch(act7[:, 0].cpu().numpy())
                rew = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
                done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)
                t_obs.append(obs_b); t_node.append(n_idx[:, 0]); t_u.append(u_raw[:, 0])
                t_lp.append(lp[:, 0]); t_val.append(val); t_rew.append(rew); t_done.append(done)
                obs_list = [r[0] for r in step_res]

            with torch.no_grad():
                last_obs = pack_obs_batch(obs_list, dev)
                _, _, _, _, next_val = policy.sample(last_obs, deterministic=True, num_samples=1)
            advs, rets = [None] * h, [None] * h
            gae, nv = torch.zeros(bs, device=dev), next_val
            for t in reversed(range(h)):
                mask = 1.0 - t_done[t]
                delta = t_rew[t] + gamma * nv * mask - t_val[t]
                gae = delta + gamma * lam * mask * gae
                advs[t] = gae; rets[t] = gae + t_val[t]; nv = t_val[t]
            all_adv = torch.stack(advs, dim=0)
            all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-6)
            dom_batches.append((h, t_obs, t_node, t_u, t_lp, all_adv, rets))

        # Balanced multi-domain gradient accumulation across all training domains
        for _ep in range(4):
            opt.zero_grad()
            for h, t_obs, t_node, t_u, t_lp, all_adv, rets in dom_batches:
                d_loss = 0.0
                for t in range(h):
                    lp_new, ent, val_new = policy.evaluate_actions(t_obs[t], t_node[t][:, None], t_u[t][:, None])
                    ratio = (lp_new[:, 0] - t_lp[t]).exp()
                    a_t = all_adv[t]
                    p_loss = -torch.minimum(ratio * a_t, ratio.clamp(0.8, 1.2) * a_t).mean()
                    v_loss = F.smooth_l1_loss(val_new, rets[t])
                    d_loss = d_loss + (p_loss + 0.5 * v_loss - 0.01 * ent.mean()) / (h * len(train_domains))
                d_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        if wm_marginal is not None:
            for dom in train_domains:
                if len(replay[dom]) > 1024:
                    replay[dom] = replay[dom][-1024:]
            for _u in range(3):
                m_data = []
                for dom in train_domains:
                    buf = replay[dom]
                    idx = np.random.choice(len(buf), size=min(16, len(buf)), replace=False)
                    mb = _collate_obs_list(buf, idx, dev)
                    mb_b = mb['x'].size(0)
                    h = HORIZON[dom]
                    with torch.no_grad():
                        a_im, n_im, u_im, lp_im, v_im = policy.sample(mb, num_samples=8)
                        res_im = wm_marginal.evaluate_candidates(mb, a_im)
                        if h > 1:
                            nxt_obs = _clone_obs_with_next_traj(mb, res_im['pose_seq'], a_im)
                            _, _, _, _, v_nxt = policy.sample(nxt_obs, deterministic=True, num_samples=1)
                            q_im = res_im['util'] + (0.5 * gamma) * v_nxt.view(mb_b, 8)
                        else:
                            q_im = res_im['util']
                        adv_im = q_im - v_im[:, None]
                        adv_im = (adv_im - adv_im.mean()) / (adv_im.std() + 1e-6)
                        v_targ = q_im.mean(dim=-1)
                    m_data.append((mb, n_im, u_im, lp_im, adv_im, v_targ))
                for _ep in range(2):
                    opt.zero_grad()
                    for mb, n_im, u_im, lp_im, adv_im, v_targ in m_data:
                        lp_new, ent, val_new = policy.evaluate_actions(mb, n_im, u_im)
                        ratio = (lp_new - lp_im).exp()
                        surr = torch.minimum(ratio * adv_im, ratio.clamp(0.8, 1.2) * adv_im)
                        loss = (-surr.mean() + 0.5 * F.smooth_l1_loss(val_new, v_targ) - 0.01 * ent.mean()) / len(train_domains)
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt.step()

    policy.eval()
    return policy


def train_generalist_sac(train_domains, venv, dev, n_iters=12, seed=20261127):
    """Train ONE generalist Off-Policy SAC policy jointly across `train_domains` (0 domain IDs)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    actor = GeneralistObjectCentricActorCritic(hidden=160).to(dev)
    critic = GeneralistTwinCritic(hidden=160).to(dev)
    critic_targ = copy.deepcopy(critic).to(dev)
    for p in critic_targ.parameters():
        p.requires_grad_(False)

    opt_a = torch.optim.AdamW(actor.parameters(), lr=6e-4, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=1e-4)
    log_alpha = torch.tensor(-2.0, device=dev, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=5e-4)
    target_ent = -3.0
    gamma, tau = 0.92, 0.01
    bs = venv.num_envs
    buf = {d: [] for d in train_domains}

    for it in range(n_iters):
        for di, dom in enumerate(train_domains):
            h = HORIZON[dom]
            seeds = [TRAIN_SEED_BASE + di * 10000 + it * bs + i for i in range(bs)]
            obs_list = venv.reset_batch(dom, 'train', seeds)
            for _t in range(h):
                obs_b = pack_obs_batch(obs_list, dev)
                with torch.no_grad():
                    act7, n_idx, u_raw, _, _ = actor.sample(obs_b, num_samples=1)
                step_res = venv.step_batch(act7[:, 0].cpu().numpy())
                nxt_list = [r[0] for r in step_res]
                nxt_b = pack_obs_batch(nxt_list, dev)
                obs_sc, nxt_sc = _unbatch_obs(obs_b), _unbatch_obs(nxt_b)
                u_t, ni = torch.tanh(u_raw[:, 0]).detach().cpu(), n_idx[:, 0].detach().cpu()
                for i in range(bs):
                    buf[dom].append((obs_sc[i], ni[i], u_t[i], float(step_res[i][1]), float(step_res[i][2]), nxt_sc[i]))
                obs_list = nxt_list
            if len(buf[dom]) > 1536:
                buf[dom] = buf[dom][-1536:]

        # Balanced multi-domain SAC updates (20 steps/iter accumulating across all training domains)
        for _ in range(20):
            alpha = log_alpha.exp().detach()
            opt_c.zero_grad(); opt_a.zero_grad(); opt_alpha.zero_grad()
            ent_vals = []
            for dom in train_domains:
                db = buf[dom]
                idx = np.random.choice(len(db), size=min(24, len(db)), replace=False)
                mb_obs = _collate_obs_list([db[i][0] for i in idx], list(range(len(idx))), dev)
                mb_n = torch.stack([db[i][1] for i in idx], dim=0).to(dev)
                mb_u = torch.stack([db[i][2] for i in idx], dim=0).to(dev)
                mb_r = torch.tensor([db[i][3] for i in idx], device=dev, dtype=torch.float32)
                mb_d = torch.tensor([db[i][4] for i in idx], device=dev, dtype=torch.float32)
                mb_nxt = _collate_obs_list([db[i][5] for i in idx], list(range(len(idx))), dev)
                with torch.no_grad():
                    _, nn_nxt, uu_nxt, lp_nxt, _ = actor.sample(mb_nxt, num_samples=1)
                    q1_t, q2_t = critic_targ(mb_nxt, nn_nxt[:, 0], torch.tanh(uu_nxt[:, 0]))
                    y = mb_r + gamma * (1.0 - mb_d) * (torch.minimum(q1_t, q2_t) - alpha * lp_nxt[:, 0])
                q1, q2 = critic(mb_obs, mb_n, mb_u)
                ((F.smooth_l1_loss(q1, y) + F.smooth_l1_loss(q2, y)) / len(train_domains)).backward()

                _, nn_a, uu_a, lp_a, _ = actor.sample(mb_obs, num_samples=1)
                q1_a, q2_a = critic(mb_obs, nn_a[:, 0], torch.tanh(uu_a[:, 0]))
                ((alpha * lp_a[:, 0] - torch.minimum(q1_a, q2_a)).mean() / len(train_domains)).backward()
                ent_vals.append(lp_a[:, 0].detach())

            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt_a.step()
            lp_cat = torch.cat(ent_vals, dim=0)
            (-(log_alpha * (lp_cat + target_ent)).mean()).backward(); opt_alpha.step()
            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                    pt.data.mul_(1.0 - tau).add_(tau * p.data)

    actor.eval()
    return actor


def train_generalist_cf_cappo(train_domains, venv, wm_adapter, dev, n_iters=12, replay_updates=14, seed=20261127):
    """Train ONE shared Generalist CF-CAPPO v7.1 policy across `train_domains` (0 domain IDs!).

    Key Cross-Scene Generalization Mechanism:
      Per-scene Shared-Context Counterfactual Advantage normalization across the K+1 counterfactual
      siblings makes policy gradients 100% reward-scale invariant across heterogeneous unseen domains,
      while conditioning on universal abducted physics (M, U) and directed causal graph P_{i->j}!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = GeneralistCausalGraphActorCritic(
        hidden=160, ctx_dim=18, layers=3, use_graph_attn=True, use_abstain=True,
    ).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters), eta_min=1.2e-4)

    gamma = 0.92
    k_on, k_wide = 12, 12
    tau_boltz = 0.20
    alpha_tgt, alpha_coll, harm_eps = 0.28, 0.12, 0.48
    lam_topo, lam_harm, b_lcb, path_w = 0.65, 0.35, 0.55, 0.55
    bs = venv.num_envs
    n_dom = len(train_domains)
    replay_obs = {d: [] for d in train_domains}
    replay_ctx = {d: [] for d in train_domains}
    replay_dp = {d: [] for d in train_domains}

    def _eval_q_k(obs_b, ctx_b, dirp_b, acts_k, do_2, diff=False):
        b_sz, m_k = acts_k.shape[:2]
        wm_r = wm_adapter.evaluate_candidates_diff(obs_b, acts_k) if diff else wm_adapter.evaluate_candidates(obs_b, acts_k)
        is_nz = (acts_k[..., 0].sum(dim=-1) > 0.5).to(wm_r['util'].dtype)
        u_sq = _action_norm_sq(obs_b, acts_k)
        q1 = wm_r['util'] - b_lcb * wm_r['coupled_sd'] * is_nz - 0.025 * u_sq * is_nz
        q_zero = wm_r['util_zero'][:, None]
        if do_2:
            nxt = _clone_obs_with_next_traj(obs_b, wm_r['pose_seq'], acts_k)
            ctx_e = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
            dp_e = dirp_b[:, None].expand(b_sz, m_k, *dirp_b.shape[1:]).reshape(b_sz * m_k, *dirp_b.shape[1:])
            if diff:
                a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
                wm_2 = wm_adapter.evaluate_candidates_diff(nxt, a2)
            else:
                with torch.no_grad():
                    a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1)
                    wm_2 = wm_adapter.evaluate_candidates(nxt, a2)
            is_nz2 = (a2[..., 0].sum(dim=-1) > 0.5).to(wm_2['util'].dtype)
            u2_sq = _action_norm_sq(nxt, a2)
            q2_a = wm_2['util'][:, 0] - (1.15 * b_lcb) * wm_2['coupled_sd'][:, 0] * is_nz2[:, 0] - 0.025 * u2_sq[:, 0] * is_nz2[:, 0]
            q2_best = torch.maximum(q2_a, wm_2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5)
            return q1 + gamma * q2_best, q_zero + gamma * q_zero.clamp_min(0.0), wm_r
        return q1, q_zero, wm_r

    for it in range(n_iters):
        all_dom_recs = []
        for di, dom in enumerate(train_domains):
            h = HORIZON[dom]
            do_2_now = (h > 1 and it >= 1)
            seeds = [TRAIN_SEED_BASE + di * 10000 + it * bs + i for i in range(bs)]
            obs_list = venv.reset_batch(dom, 'train', seeds)
            step_records, real_rews, real_dones = [], [], []
            for t in range(h):
                obs_b = pack_obs_batch(obs_list, dev)
                with torch.no_grad():
                    ctx, dir_p = abduct_graph_ctx(wm_adapter, obs_b)
                    act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dir_p, num_samples=1 + k_on)
                replay_obs[dom].extend(_unbatch_obs(obs_b))
                replay_ctx[dom].extend([ctx[i].detach().cpu() for i in range(bs)])
                replay_dp[dom].extend([dir_p[i].detach().cpu() for i in range(bs)])

                step_res = venv.step_batch(act_all[:, 0].cpu().numpy())
                r_real = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
                done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)
                with torch.no_grad():
                    q_hat, q_zref, wm_res = _eval_q_k(obs_b, ctx, dir_p, act_all, do_2=(do_2_now and t + 1 < h), diff=False)
                    phi_dir = _directed_frontier_score(obs_b, wm_res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=True)
                    is_nz = (act_all[..., 0].sum(dim=-1) > 0.5).to(q_hat.dtype)
                    harm_pen = (wm_res['harm_prob'] - harm_eps).clamp_min(0.0) * is_nz
                step_records.append(dict(
                    obs=obs_b, ctx=ctx, dir_p=dir_p, n_all=n_all, u_all=u_all, lp_all=lp_all,
                    q_hat=q_hat, q_zref=q_zref, phi_dir=phi_dir, harm_pen=harm_pen,
                ))
                real_rews.append(r_real); real_dones.append(done)
                obs_list = [r[0] for r in step_res]

            with torch.no_grad():
                last_obs = pack_obs_batch(obs_list, dev)
                last_ctx, last_dp = abduct_graph_ctx(wm_adapter, last_obs)
                _, _, _, _, nv = policy.sample(last_obs, last_ctx, last_dp, deterministic=True, num_samples=1)
                g_reals = [None] * h
                ret = nv
                for t in reversed(range(h)):
                    ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                    g_reals[t] = ret
            for t, rec in enumerate(step_records):
                q_hat, q_zref, phi, h_pen = rec['q_hat'], rec['q_zref'], rec['phi_dir'], rec['harm_pen']
                m_tot = q_hat.size(1)
                q_loo = (q_hat.sum(dim=-1, keepdim=True) - q_hat) / max(1, m_tot - 1)
                adv_val = q_hat - torch.maximum(q_loo, q_zref)
                adv_val[:, 0] = adv_val[:, 0] + (g_reals[t] - q_hat[:, 0]).clamp(-2.0, 2.0)
                phi_loo = (phi.sum(dim=-1, keepdim=True) - phi) / max(1, m_tot - 1)
                adv_total = adv_val + lam_topo * (phi - phi_loo) - lam_harm * h_pen
                rec['adv'] = (adv_total / adv_total.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
                rec['v_target'] = (0.5 * g_reals[t] + 0.5 * q_hat.mean(dim=-1)).detach()
            all_dom_recs.append((h, step_records))
            if len(replay_obs[dom]) > 1024:
                replay_obs[dom] = replay_obs[dom][-1024:]
                replay_ctx[dom] = replay_ctx[dom][-1024:]
                replay_dp[dom] = replay_dp[dom][-1024:]

        # 1. Balanced Multi-Domain Online DR-PPO
        for _ep in range(3):
            opt.zero_grad()
            for h, step_records in all_dom_recs:
                d_loss = 0.0
                for rec in step_records:
                    lp_new, ent, val_new = policy.evaluate_actions(rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dir_p'])
                    ratio = (lp_new - rec['lp_all']).exp()
                    adv = rec['adv']
                    surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                    p_loss = -surr[:, 0].mean() - 1.2 * surr[:, 1:].mean()
                    v_loss = F.smooth_l1_loss(val_new, rec['v_target'])
                    d_loss = d_loss + (p_loss + 0.45 * v_loss - 0.005 * ent.mean()) / (h * n_dom)
                d_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

        # 2. Balanced Multi-Domain Decoupled Boltzmann CF M-Step + Pathwise Causal Gradient
        for u_step in range(replay_updates):
            m_data = []
            for dom in train_domains:
                do_2_d = (HORIZON[dom] > 1 and it >= 1)
                mb_sz = min(12, len(replay_obs[dom]))
                idx = np.random.choice(len(replay_obs[dom]), size=mb_sz, replace=False)
                mb = _collate_obs_list(replay_obs[dom], idx, dev)
                mb_ctx = torch.stack([replay_ctx[dom][i] for i in idx], dim=0).to(dev)
                mb_dp = torch.stack([replay_dp[dom][i] for i in idx], dim=0).to(dev)
                n = mb['x'].size(1)
                with torch.no_grad():
                    a_on, n_on, u_on, lp_on, _ = policy.sample(mb, mb_ctx, mb_dp, num_samples=k_on)
                    np_p = mb['ctrl_mask'] / mb['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0)
                    n_w = torch.multinomial(np_p, k_wide, replacement=True)
                    u_w = 0.85 * torch.randn((mb_sz, k_wide, 6), device=dev)
                    a_w = build_action_tensor(n_w, torch.tanh(u_w) * mb['act_scale'][:, None], n, mb['is_retro'])
                    n_abs = torch.full((mb_sz, 1), n, device=dev, dtype=torch.long)
                    u_abs = torch.zeros((mb_sz, 1, 6), device=dev)
                    a_abs = mb['x'].new_zeros((mb_sz, 1, n, 7))
                    a_mix = torch.cat([a_on, a_w, a_abs], dim=1)
                    n_mix = torch.cat([n_on, n_w, n_abs], dim=1)
                    u_mix = torch.cat([u_on, u_w, u_abs], dim=1)

                    q_mix, q_zref, wm_r = _eval_q_k(mb, mb_ctx, mb_dp, a_mix, do_2=do_2_d, diff=False)
                    phi_mix = _directed_frontier_score(mb, wm_r, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
                    is_nz_m = (a_mix[..., 0].sum(dim=-1) > 0.5).to(q_mix.dtype)
                    h_pen_m = (wm_r['harm_prob'] - harm_eps).clamp_min(0.0) * is_nz_m
                    m_all = q_mix.size(1)
                    q_loo_m = (q_mix.sum(dim=-1, keepdim=True) - q_mix) / max(1, m_all - 1)
                    phi_loo_m = (phi_mix.sum(dim=-1, keepdim=True) - phi_mix) / max(1, m_all - 1)
                    adv_m = (q_mix - torch.maximum(q_loo_m, q_zref)) + (0.45 * lam_topo) * (phi_mix - phi_loo_m) - lam_harm * h_pen_m
                    adv_norm = (adv_m / adv_m.std(dim=-1, keepdim=True).clamp_min(0.06)).clamp(-4.0, 4.0)
                    w_boltz = (adv_norm / tau_boltz).softmax(dim=-1)
                    n_act_m = k_on + k_wide
                    w_boltz_act = (adv_norm[:, :n_act_m] / tau_boltz).softmax(dim=-1)
                    v_targ_m = q_mix.max(dim=-1).values.detach()
                m_data.append((dom, do_2_d, mb, mb_ctx, mb_dp, n, n_mix, u_mix, lp_on, adv_norm, w_boltz, w_boltz_act, v_targ_m, n_act_m))

            for _ep in range(2):
                opt.zero_grad()
                for _, _, mb, mb_ctx, mb_dp, n, n_mix, u_mix, lp_on, adv_norm, w_boltz, w_boltz_act, v_targ_m, n_act_m in m_data:
                    lp_node, lp_cont, ent, val_new = policy.evaluate_actions_split(mb, n_mix, u_mix, mb_ctx, mb_dp)
                    is_act_m = (n_mix < n).to(lp_node.dtype)
                    lp_new = lp_node + is_act_m * lp_cont
                    l_b = -(w_boltz * lp_node).sum(dim=-1).mean() - (w_boltz_act * lp_cont[:, :n_act_m]).sum(dim=-1).mean()
                    rat_on = (lp_new[:, :k_on] - lp_on).exp()
                    a_on_n = adv_norm[:, :k_on]
                    l_c = -torch.minimum(rat_on * a_on_n, rat_on.clamp(0.8, 1.2) * a_on_n).mean()
                    v_loss = F.smooth_l1_loss(val_new, v_targ_m)
                    ((l_b + 0.35 * l_c + 0.30 * v_loss - 0.004 * ent.mean()) / n_dom).backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

            if path_w > 0.0 and (u_step % 2 == 0):
                opt.zero_grad()
                any_ok = False
                with torch.backends.cudnn.flags(enabled=False):
                    for _, do_2_d, mb, mb_ctx, mb_dp, *_ in m_data:
                        a_p, _, _, _, _ = policy.sample(mb, mb_ctx, mb_dp, deterministic=False, num_samples=2, allow_abstain=False)
                        q_p, _, wm_p = _eval_q_k(mb, mb_ctx, mb_dp, a_p, do_2=do_2_d, diff=True)
                        phi_p = _directed_frontier_score(mb, wm_p, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
                        hp_p = (wm_p['harm_prob'] - harm_eps).clamp_min(0.0)
                        lp_d = -(path_w / n_dom) * (q_p + (0.30 * lam_topo) * phi_p - lam_harm * hp_p).mean()
                        if torch.isfinite(lp_d):
                            lp_d.backward()
                            any_ok = True
                if any_ok:
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        sched.step()

    policy.eval()
    return policy


# =============================================================================
# 4. Runners: Cross-Scene 3-Fold Baselines, Cross-Scene 3-Fold CF-CAPPO, Double Zero-Shot
# =============================================================================
def _eval_cf_cappo_tiers(policy, ad, domains, venv, dev, n_eval=32, seed=20261127, tag='gen_cf_cappo'):
    out = {}
    for dom in domains:
        r_pol = evaluate_controller(
            dom, venv,
            lambda obs, t, p=policy: p.sample(obs, *abduct_graph_ctx(ad, obs), deterministic=True, num_samples=1)[0][:, 0],
            dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
        )
        torch.manual_seed(seed + 101)
        r_f1 = evaluate_controller(
            dom, venv,
            lambda obs, t, p=policy: cappo_v7_select_fast(p, ad, obs, t, two_step=False),
            dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
        )
        torch.manual_seed(seed + 202)
        r_f2 = evaluate_controller(
            dom, venv,
            lambda obs, t, p=policy: cappo_v7_select_fast(p, ad, obs, t, two_step=True),
            dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
        )
        torch.manual_seed(seed + 1337)
        r_full = evaluate_controller(
            dom, venv,
            lambda obs, t, p=policy: cappo_v7_select_rerank(p, ad, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=6),
            dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
        )
        out[dom] = dict(policy=r_pol, fast_1pass=r_f1, fast_2step=r_f2, full=r_full)
        print(
            f'[{tag}] 0-SHOT {dom:12s} | Pol={r_pol["mean_return"]:+.3f}({r_pol["agg_gdr_pct"]:+5.1f}%,h={r_pol["harm_rate_pct"]:4.1f}%) | '
            f'F1={r_f1["mean_return"]:+.3f} | F2={r_f2["mean_return"]:+.3f} | '
            f'Full={r_full["mean_return"]:+.3f}({r_full["agg_gdr_pct"]:+5.1f}%,h={r_full["harm_rate_pct"]:4.1f}%)',
            flush=True,
        )
    return out


def run_cross_scene_baselines(device='cuda', n_eval=32, num_envs=16, seed=20261127):
    """Run 3-Fold Leave-3-Domains-Out Zero-Shot Cross-Scene RL baselines: Gen-PPO, Gen-SAC, Gen-MBPO-PPO, Gen-TD-MPC2."""
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / 'eval_s46_cross_scene_baselines.json'
    results = json.loads(out_p.read_text()) if out_p.exists() else {}
    dense_ad = NeuralSCMAdapter('nop_dense9-calibrated', dev)
    venv = VectorControlEnv(num_envs=num_envs)
    try:
        for fname, held_out in CROSS_SCENE_FOLDS.items():
            if fname in results and all(m in results[fname] for m in ('gen_ppo', 'gen_sac', 'gen_mbpo_ppo', 'gen_tdmpc2')):
                print(f'[SKIP] baselines {fname} already done.', flush=True)
                continue
            train_doms = tuple(d for d in ALL_CTRL_DOMAINS if d not in held_out)
            t0 = time.monotonic()
            print(f'\n=== Cross-Scene Baselines {fname}: train6={train_doms} -> 0-shot={held_out} ===', flush=True)
            f_res = results.get(fname, {})

            if 'gen_ppo' not in f_res:
                pol_ppo = train_generalist_ppo_or_mbpo(train_doms, venv, dev, wm_marginal=None, n_iters=12, seed=seed)
                f_res['gen_ppo'] = {}
                for dom in held_out:
                    r = evaluate_controller(dom, venv, lambda obs, t, p=pol_ppo: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0], dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE)
                    f_res['gen_ppo'][dom] = r
                    print(f'  [Gen-PPO     ] 0-SHOT {dom:12s} | ret={r["mean_return"]:+.3f} ({r["agg_gdr_pct"]:+5.1f}%, h={r["harm_rate_pct"]:4.1f}%)', flush=True)

            if 'gen_sac' not in f_res:
                pol_sac = train_generalist_sac(train_doms, venv, dev, n_iters=12, seed=seed)
                f_res['gen_sac'] = {}
                for dom in held_out:
                    r = evaluate_controller(dom, venv, lambda obs, t, p=pol_sac: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0], dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE)
                    f_res['gen_sac'][dom] = r
                    print(f'  [Gen-SAC     ] 0-SHOT {dom:12s} | ret={r["mean_return"]:+.3f} ({r["agg_gdr_pct"]:+5.1f}%, h={r["harm_rate_pct"]:4.1f}%)', flush=True)

            if 'gen_mbpo_ppo' not in f_res or 'gen_tdmpc2' not in f_res:
                pol_mb = train_generalist_ppo_or_mbpo(train_doms, venv, dev, wm_marginal=dense_ad, n_iters=12, seed=seed)
                f_res['gen_mbpo_ppo'] = {}
                f_res['gen_tdmpc2'] = {}
                for dom in held_out:
                    r_mb = evaluate_controller(dom, venv, lambda obs, t, p=pol_mb: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0], dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE)
                    torch.manual_seed(seed + 77)
                    r_td = evaluate_controller(dom, venv, lambda obs, t, p=pol_mb: mbpo_actor_mpc_plan(p, dense_ad, obs, t), dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE)
                    f_res['gen_mbpo_ppo'][dom] = r_mb
                    f_res['gen_tdmpc2'][dom] = r_td
                    print(f'  [Gen-MBPO    ] 0-SHOT {dom:12s} | ret={r_mb["mean_return"]:+.3f} ({r_mb["agg_gdr_pct"]:+5.1f}%, h={r_mb["harm_rate_pct"]:4.1f}%)', flush=True)
                    print(f'  [Gen-TD-MPC2 ] 0-SHOT {dom:12s} | ret={r_td["mean_return"]:+.3f} ({r_td["agg_gdr_pct"]:+5.1f}%, h={r_td["harm_rate_pct"]:4.1f}%)', flush=True)

            results[fname] = f_res
            out_p.write_text(json.dumps(results, indent=2) + '\n')
            print(f'=== Done baselines {fname} ({time.monotonic()-t0:.1f}s) ===', flush=True)

        # Print pooled 9-domain zero-shot summary
        for m in ('gen_ppo', 'gen_sac', 'gen_mbpo_ppo', 'gen_tdmpc2'):
            pooled = {d: results[f][m][d] for f, ds in CROSS_SCENE_FOLDS.items() for d in ds}
            mr = np.mean([pooled[d]['mean_return'] for d in ALL_CTRL_DOMAINS])
            mg = np.mean([pooled[d]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
            mh = np.mean([pooled[d]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
            print(f'SUMMARY [{m:12s}] All-9 Unseen 0-Shot: ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)
    finally:
        venv.close()
    return results


def run_cross_scene_cappo(device='cuda', n_eval=32, num_envs=16, seed=20261127):
    """Run 3-Fold Leave-3-Domains-Out Zero-Shot Generalist CF-CAPPO v7.1 (0-label Unsup Directed WM)."""
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / 'eval_s46_cross_scene_cappo_unsup.json'
    results = json.loads(out_p.read_text()) if out_p.exists() else {}
    ad = NeuralSCMAdapter('dnop_shared9_unsup-calibrated', dev)
    venv = VectorControlEnv(num_envs=num_envs)
    try:
        for fname, held_out in CROSS_SCENE_FOLDS.items():
            if fname in results and all(d in results[fname] for d in held_out):
                print(f'[SKIP] gen_cf_cappo {fname} already done.', flush=True)
                continue
            train_doms = tuple(d for d in ALL_CTRL_DOMAINS if d not in held_out)
            t0 = time.monotonic()
            print(f'\n=== Generalist CF-CAPPO (0-label) {fname}: train6={train_doms} -> 0-shot={held_out} ===', flush=True)
            pol = train_generalist_cf_cappo(train_doms, venv, ad, dev, n_iters=12, replay_updates=14, seed=seed)
            results[fname] = _eval_cf_cappo_tiers(pol, ad, held_out, venv, dev, n_eval=n_eval, seed=seed, tag=f'Gen-CAPPO:{fname}')
            results[fname]['train_sec'] = round(time.monotonic() - t0, 1)
            out_p.write_text(json.dumps(results, indent=2) + '\n')
            print(f'=== Done Gen-CAPPO {fname} ({time.monotonic()-t0:.1f}s) ===', flush=True)

        for tier in ('policy', 'fast_1pass', 'fast_2step', 'full'):
            pooled = {d: results[f][d][tier] for f, ds in CROSS_SCENE_FOLDS.items() for d in ds}
            mr = np.mean([pooled[d]['mean_return'] for d in ALL_CTRL_DOMAINS])
            mg = np.mean([pooled[d]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
            mh = np.mean([pooled[d]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
            print(f'SUMMARY [Gen-CAPPO {tier:10s}] All-9 Unseen 0-Shot: ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)
    finally:
        venv.close()
    return results


def run_double_zeroshot_pymunk(device='cuda', n_eval=32, num_envs=16, seed=20261127):
    """True DOUBLE ZERO-SHOT Cross-Engine Control:
    NEITHER the World Model NOR the Generalist Policy EVER saw PyMunk (`pusht`, `multipush2d`) or `picking`!
    Compares Gen-PPO, Gen-SAC, Gen-CF-CAPPO (Undirected `nop_unseen_pusht6`) vs Gen-CF-CAPPO (Directed `dnop_unseen_pusht6`).
    """
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / 'eval_s46_double_zs_pymunk.json'
    results = json.loads(out_p.read_text()) if out_p.exists() else {}
    venv = VectorControlEnv(num_envs=num_envs)
    try:
        if 'gen_ppo' not in results:
            pol = train_generalist_ppo_or_mbpo(PYBULLET_TRAIN6, venv, dev, wm_marginal=None, n_iters=12, seed=seed)
            results['gen_ppo'] = {
                d: evaluate_controller(d, venv, lambda obs, t, p=pol: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0], dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE)
                for d in PYMUNK_UNSEEN
            }
            out_p.write_text(json.dumps(results, indent=2) + '\n')

        if 'gen_sac' not in results:
            pol = train_generalist_sac(PYBULLET_TRAIN6, venv, dev, n_iters=12, seed=seed)
            results['gen_sac'] = {
                d: evaluate_controller(d, venv, lambda obs, t, p=pol: p.sample(obs, deterministic=True, num_samples=1)[0][:, 0], dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE)
                for d in PYMUNK_UNSEEN
            }
            out_p.write_text(json.dumps(results, indent=2) + '\n')

        for tag, wm_name in (
            ('gen_cappo_undir_dzs', 'nop_unseen_pusht6-calibrated'),
            ('gen_cappo_dir_dzs', 'dnop_unseen_pusht6-calibrated'),
        ):
            if tag in results:
                print(f'[SKIP] double_zs {tag} already done.', flush=True)
                continue
            t0 = time.monotonic()
            ad = NeuralSCMAdapter(wm_name, dev)
            pol = train_generalist_cf_cappo(PYBULLET_TRAIN6, venv, ad, dev, n_iters=12, replay_updates=14, seed=seed)
            results[tag] = _eval_cf_cappo_tiers(pol, ad, PYMUNK_UNSEEN, venv, dev, n_eval=n_eval, seed=seed, tag=tag)
            results[tag]['train_sec'] = round(time.monotonic() - t0, 1)
            out_p.write_text(json.dumps(results, indent=2) + '\n')

        print('\n=== DOUBLE ZERO-SHOT PYMUNK SUMMARY (0 WM frames AND 0 policy episodes!) ===', flush=True)
        for m in ('gen_ppo', 'gen_sac'):
            mr = np.mean([results[m][d]['mean_return'] for d in PYMUNK_UNSEEN])
            mg = np.mean([results[m][d]['agg_gdr_pct'] for d in PYMUNK_UNSEEN])
            mh = np.mean([results[m][d]['harm_rate_pct'] for d in PYMUNK_UNSEEN])
            print(f'  {m:22s} | Unseen-3 ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)
        for m in ('gen_cappo_undir_dzs', 'gen_cappo_dir_dzs'):
            for tier in ('policy', 'fast_2step', 'full'):
                mr = np.mean([results[m][d][tier]['mean_return'] for d in PYMUNK_UNSEEN])
                mg = np.mean([results[m][d][tier]['agg_gdr_pct'] for d in PYMUNK_UNSEEN])
                mh = np.mean([results[m][d][tier]['harm_rate_pct'] for d in PYMUNK_UNSEEN])
                print(f'  {m:22s} {tier:10s} | Unseen-3 ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)
    finally:
        venv.close()
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cf_jepa_rr', 'cs_baselines', 'cs_cappo', 'double_zs', 'all'], required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.mode in ('cf_jepa_rr', 'all'):
        run_cf_jepa_rr(device=args.device)
    if args.mode in ('cs_baselines', 'all'):
        run_cross_scene_baselines(device=args.device)
    if args.mode in ('cs_cappo', 'all'):
        run_cross_scene_cappo(device=args.device)
    if args.mode in ('double_zs', 'all'):
        run_double_zeroshot_pymunk(device=args.device)
