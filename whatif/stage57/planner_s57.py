"""Stage 57 Fork-JEPA-Aligned Goal-State CEM Planner (`stable-worldmodel@21446f1e` & `Fork-JEPA` App. B.3).

Fixes EVERY Stage 56 controller mismatch cleanly without modifying Stage 48–56:
  1. Unified Action Block Structure (`frameskip = 5` independent sequential native actions across ALL 8 domains):
       - `pusht`: `(P, H=5, 10)`, `fetch_*`: `(P, H=5, 20)`, `ogbench_*`: `(P, H=5, 25)`, `cw_*`: `(P, H=5, 45)`.
       - Executes all 5 sequential native actions of planned block 0 via `OfficialEnvS57.step()` before replanning.
  2. Goal Source & Horizon Match:
       - Uses full physical 25-step-ahead reachable goal states `o_goal` from `data/stage57/eval_goals_s57.pt`
         (`32` strictly disjoint seeds `EVAL_SEEDS_S57_DISJOINT = [9000000..9000031]` — ZERO overlap with train/val/test!).
       - Horizon `H = 5` blocks = `25` native steps matches `goal_offset = 25` 1:1; eval budget = `10` blocks (`50` native steps).
  3. Search Scoring (Strict Parity — ZERO Phase-2 Readout Used by JEPA at Test Time!):
       - JEPA baselines (`lewm_s57`, `fork_jepa_s57_forks_only`, `fork_jepa_s57`, `cf_jepa_s57`):
         Runs STRICTLY `(E, F)` — minimizes terminal latent MSE `||h_hat_H - E(o_goal)||_2^2`!
       - `WhatIf-v8`: maps the same physical goal state `o_goal` onto pure graph nodes `(x_goal, pro_goal)` and
         minimizes generic terminal node-pose goal matching cost (`OBJ` pose + `EE` alignment); on OGBench,
         JEPA's static `inf['goal']` tail is normalized to the live episode tail while preserving 100% of `o_goal[:phys_len]`.
  4. Documented Fork-JEPA App. B.3 & `stable-worldmodel` CEM Solver Internals (upstream repo not locally vendored):
       - Standardized action search space (`act_norm_stats_s57.pt`, train-only).
       - ZERO `hold_still` warm-start and ZERO `seqs[1] = a_hold` lock!
       - Pure elite moment update `mu = elites.mean(0), std = elites.std(0).clamp_min(1e-4)` (ZERO `momentum=0.25`!).
       - Returns FINAL ELITE MEAN `mu[0]` (NOT single-sample outlier `best_seq[0]`!).
       - Budget: `P=300, topk=30, var_scale=1.0, I=30` (`pusht`) / `I=10` (other 7 domains).
       - Logs native `official_env_reward_mean` (summed across all executed native substeps) and block-endpoint
         `official_env_any_success_rate` (max over executed block endpoints `info['official_success']`).
"""
import math
import time

import numpy as np
import torch

from whatif.stage55.planner_s55 import paper_cem_iters_for_domain
from whatif.stage57.official_envs_s57 import (
    BLOCK_STEPS_S57,
    OFFICIAL_SPEC_S57,
    OfficialEnvS57,
    block_act_dim_s57,
    block_raw_to_pure_graph_node_action,
    official_obs_to_pure_graph_torch,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57


# Physical passive-object goal-matching tolerances (aligned with upstream physical tolerances)
GOAL_TOL_PHYS_S57 = {
    'fetch_push':     dict(pos_tol=0.05, unit='m',  scale_to_phys=1.0 / 5.0),     # 5 cm (official Fetch)
    'fetch_slide':    dict(pos_tol=0.05, unit='m',  scale_to_phys=1.0 / 5.0),     # 5 cm (official Fetch)
    'ogbench_single': dict(pos_tol=0.04, unit='m',  scale_to_phys=0.1),           # 4 cm (cube_env.py:715 & xyz_scaler=10.0!)
    'ogbench_double': dict(pos_tol=0.04, unit='m',  scale_to_phys=0.1),           # 4 cm per cube (xyz_scaler=10.0!)
    'pusht':          dict(pos_tol=20.0, ang_tol=0.35, unit='px', scale_to_phys=100.0),  # 20 px & 20 deg
    'cw_pushing':     dict(pos_tol=0.03, unit='m',  scale_to_phys=0.065),         # 3 cm physical cube match
    'cw_picking':     dict(pos_tol=0.03, unit='m',  scale_to_phys=0.065),         # 3 cm physical cube match
    'cw_stacking2':   dict(pos_tol=0.03, unit='m',  scale_to_phys=0.065),         # 3 cm per cube physical match
}


def compute_goal_state_metrics_s57(domain, x_cur, x_goal):
    """Compute exact physical passive-object & effector distance to target state `x_goal`."""
    spec = GOAL_TOL_PHYS_S57[domain]
    sc = float(spec['scale_to_phys'])
    if domain == 'pusht':
        oi, ei = [0], [1]
    elif domain in ('fetch_push', 'fetch_slide'):
        oi, ei = [1], [0]
    elif domain == 'ogbench_single':
        oi, ei = [1], [0]
    elif domain == 'ogbench_double':
        oi, ei = [1, 2], [0]
    elif domain in ('cw_pushing', 'cw_picking'):
        oi, ei = [0], [1, 2, 3]
    elif domain == 'cw_stacking2':
        oi, ei = [0, 1], [2, 3, 4]
    else:
        raise ValueError(f'Unknown domain={domain}')

    obj_dists = [float(np.linalg.norm(x_cur[i, :3] - x_goal[i, :3])) * sc for i in oi]
    ee_dist = float(np.mean([np.linalg.norm(x_cur[i, :3] - x_goal[i, :3]) * sc for i in ei]))
    max_obj_dist = float(max(obj_dists))
    mean_obj_dist = float(np.mean(obj_dists))

    if domain == 'pusht':
        th_cur = math.atan2(float(x_cur[0, 4]), float(x_cur[0, 3]))
        th_goal = math.atan2(float(x_goal[0, 4]), float(x_goal[0, 3]))
        ang_err = abs((th_cur - th_goal + math.pi) % (2.0 * math.pi) - math.pi)
        succ = float((max_obj_dist <= spec['pos_tol']) and (ang_err <= spec['ang_tol']))
    else:
        ang_err = 0.0
        succ = float(max_obj_dist <= spec['pos_tol'])
    return dict(
        obj_dist_max=max_obj_dist,
        obj_dist_mean=mean_obj_dist,
        ee_dist=ee_dist,
        ang_err=float(ang_err),
        goal_success=succ,
    )


class Stage57GoalStateAdapter:
    """Unified Goal-State Scoring Adapter: PURE `(E, F)` Latent MSE for JEPA vs Pure-Graph Pose Matching for WhatIf-v8!

    INVARIANT: `self.is_jepa` NEVER holds or calls ANY Phase-2 state readout decoder during CEM planning!
    """

    def __init__(self, model_kind, model=None, device='cuda', cf_jepa_prosp=False, chunk_size=2400, use_bf16=True):
        self.model_kind = str(model_kind)
        self.model = model.eval() if model is not None else None
        self.device = torch.device(device)
        self.is_whatif = self.model_kind.startswith('whatif_') or self.model_kind.startswith('ab_')
        self.is_jepa = (not self.is_whatif) and (self.model_kind != 'random_ref')
        self.use_mem = bool(self.is_whatif and model is not None and getattr(model, 'use_recurrent_mem', False))
        self.cf_jepa_prosp = bool(cf_jepa_prosp)
        self.chunk_size = int(chunk_size)
        self.use_bf16 = bool(use_bf16 and self.device.type == 'cuda')

        self._mem_map = {}
        self._step_cache_batch = None
        self._cfj_delta_h_batch = None
        self._goal_map = {}

    def reset_memory(self):
        self._mem_map = {}
        self._step_cache_batch = None
        self._cfj_delta_h_batch = None
        self._goal_map = {}

    def _to_batch_tensors(self, obs_list):
        def _st(key, dt=torch.float32):
            return torch.as_tensor(np.stack([o[key] for o in obs_list], axis=0), device=self.device, dtype=dt)

        return dict(
            obs_hist=_st('obs_hist'),
            ent_hist=_st('ent_hist'),
            pro_hist=_st('pro_hist'),
            act_hist_raw=_st('act_hist_raw'),     # (B, 2, 5, 9)
            act_hist_node=_st('act_hist_node'),   # (B, 2, 5, 7, 10)
            hist_valid=_st('hist_valid'),
            obs_mask=_st('obs_mask'),
            role=_st('role'),
            parts=_st('parts'),
            part_mask=_st('part_mask'),
            domain_id=torch.tensor([int(o['domain_id']) for o in obs_list], device=self.device, dtype=torch.long),
        )

    @torch.no_grad()
    def prepare_goals_batch(self, domain, obs_list, o_goals_np, env_ids):
        """Pre-encode target goal observations `o_goals` ONCE per episode batch, keyed by `env_id`."""
        if self.model_kind == 'random_ref':
            return
        db = self._to_batch_tensors(obs_list)
        o_g_list = [np.asarray(g, dtype=np.float32).copy() for g in o_goals_np]
        # Upstream OGBench semantics (`ogbench/manipspace/envs/cube_env.py:initialize_episode:L50`):
        # `flat_o = cat([obs(28|37), inf['goal'](28|37)])`, where `obs` & `inf['goal'][19:]` (cube goals)
        # are 100% deterministic under `reset(seed)`, while `inf['goal'][:19]` is produced by upstream
        # unseeded settling steps (`action_space.sample()`). Copying ONLY the static upstream `inf['goal']`
        # tail from the live episode preserves 100% of the physical goal state `o_g[:phys_len]` while
        # ensuring JEPA's `E(o_goal)` vs `E(o_t)` differs purely on physical state, not unseeded arm-goal noise.
        if domain in ('ogbench_single', 'ogbench_double'):
            phys_len = 28 if domain == 'ogbench_single' else 37
            for i in range(len(o_g_list)):
                o_g_list[i][phys_len:] = obs_list[i]['obs_pad'][phys_len:]
        o_g = torch.as_tensor(np.stack(o_g_list, axis=0), device=self.device, dtype=torch.float32)  # (B, 84)
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                h_goal = self.model.encode_obs(o_g, db['obs_mask'], db['domain_id']).float()  # (B, 192)
            for i, eid in enumerate(env_ids):
                self._goal_map[eid] = dict(h_goal=h_goal[i:i + 1])
        else:
            x_goal, pro_goal = official_obs_to_pure_graph_torch(domain, o_g)
            for i, eid in enumerate(env_ids):
                self._goal_map[eid] = dict(x_goal=x_goal[i:i + 1].float(), pro_goal=pro_goal[i:i + 1].float())

    @torch.no_grad()
    def prepare_step_batch(self, obs_list, env_ids, update_memory=True):
        self._step_cache_batch = None
        self._cfj_delta_h_batch = None
        db = self._to_batch_tensors(obs_list)
        has_prev = db['hist_valid'][:, 1]
        if self.is_whatif:
            attr, valid = extract_attr_s57(db)
            prev = None
            if self.use_mem and all(eid in self._mem_map for eid in env_ids):
                prev = torch.cat([self._mem_map[eid] for eid in env_ids], dim=0)
            c = self.model.abduct_cached(
                db['ent_hist'], db['pro_hist'], db['act_hist_node'],
                attr, valid, db['domain_id'], prev_mem=prev, hist_valid=db['hist_valid'],
            )
            self._step_cache_batch = c
            if update_memory and self.use_mem:
                mn = c['mem_next'].detach()
                for i, eid in enumerate(env_ids):
                    if float(has_prev[i].item()) > 0.5:
                        self._mem_map[eid] = mn[i:i + 1]
        elif self.cf_jepa_prosp:
            # Pure latent prospective correction `delta_h = E(o_t) - F(h_{t-1}, a_{t-1})` (ZERO readout!)
            o_prev_hist = torch.cat([torch.zeros_like(db['obs_hist'][:, 0:1]), db['obs_hist'][:, 0:2]], dim=1)
            a_prev_hist = torch.cat([torch.zeros_like(db['act_hist_raw'][:, 0:1]), db['act_hist_raw'][:, 0:1]], dim=1)
            hv_prev = torch.cat([torch.zeros_like(db['hist_valid'][:, 0:1]), db['hist_valid'][:, 0:2]], dim=1)
            hv_prev_safe = hv_prev.clone()
            hv_prev_safe[:, -1] = 1.0
            a_last = db['act_hist_raw'][:, 1:2, None, :, :]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                h_pred_t = self.model.rollout_latents(
                    o_prev_hist, a_prev_hist, a_last, db['obs_mask'], db['domain_id'], hist_valid=hv_prev_safe,
                )['h_seq'][:, 0, 0].float()
                h_true_t = self.model.encode_obs(db['obs_hist'][:, 2], db['obs_mask'], db['domain_id']).float()
            dh = (h_true_t - h_pred_t).clamp(-3.0, 3.0)
            self._cfj_delta_h_batch = dh * has_prev.unsqueeze(-1)

    @torch.no_grad()
    def score_sequences_batch(self, obs_list, action_block_seqs_batch, env_ids):
        """Roll out `(B_a, P, H=5, 5*d_a)` and return terminal goal-state scores `(B_a, P)` (higher = better!)."""
        dom = obs_list[0]['domain']
        adim = int(OFFICIAL_SPEC_S57[dom]['act_dim'])
        b_a, p_cnt, h_len, _ = action_block_seqs_batch.shape
        db = self._to_batch_tensors(obs_list)

        if self.is_jepa:
            a_blk_pad, _ = pad_act_block_s57(action_block_seqs_batch, adim, flat=True)  # (B_a, P, H, 5, 9)
            h_goal = torch.cat([self._goal_map[eid]['h_goal'] for eid in env_ids], dim=0)  # (B_a, 192)
            cfj_dh = self._cfj_delta_h_batch
            p_chunk = max(1, self.chunk_size // max(1, b_a))
            scores_parts = []
            for lo in range(0, p_cnt, p_chunk):
                hi = min(p_cnt, lo + p_chunk)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                    h_seq = self.model.rollout_latents(
                        db['obs_hist'], db['act_hist_raw'], a_blk_pad[:, lo:hi],
                        db['obs_mask'], db['domain_id'], hist_valid=db['hist_valid'],
                    )['h_seq'].float()                                                  # (B_a, pc, H, 192)
                if cfj_dh is not None:
                    h_seq = h_seq + cfj_dh[:, None, None, :]
                # EXACT Fork-JEPA / LeWM terminal latent MSE cost: -||h_hat_H - E(o_goal)||^2!
                h_term = h_seq[:, :, -1, :]                                             # (B_a, pc, 192)
                mse = (h_term - h_goal[:, None, :]).pow(2).mean(dim=-1)                 # (B_a, pc)
                scores_parts.append(-mse)
            return torch.cat(scores_parts, dim=1)                                       # (B_a, P)

        # Pure-graph `WhatIf-v8`: generic terminal physical node-pose goal-state matching!
        attr, valid = extract_attr_s57(db)
        role = db['role']                                                               # (B_a, 7, 4)
        is_obj = (role[:, :, 0] > 0.5).float()                                          # (B_a, 7)
        is_ee = (role[:, :, 1] > 0.5).float()                                           # (B_a, 7)
        x_goal = torch.cat([self._goal_map[eid]['x_goal'] for eid in env_ids], dim=0)   # (B_a, 7, 18)
        a_node_blk = block_raw_to_pure_graph_node_action(dom, action_block_seqs_batch, flat=True)
        exo_w = 1.0 if self.model.exo_mode == 'neural' else 0.0
        p_chunk = max(1, self.chunk_size // max(1, b_a))
        scores_parts = []
        for lo in range(0, p_cnt, p_chunk):
            hi = min(p_cnt, lo + p_chunk)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                x_seq = self.model.rollout_from_cache(
                    db['ent_hist'][:, 2], db['pro_hist'][:, 2], a_node_blk[:, lo:hi],
                    attr, valid, db['domain_id'], self._step_cache_batch,
                    gate_soft=0.25, exo_weight=exo_w, return_inv=False,
                )['pose'].float()                                                       # (B_a, pc, H, 7, 18)
            x_term = x_seq[:, :, -1]                                                    # (B_a, pc, 7, 18)
            dp_sq = (x_term[..., :3] - x_goal[:, None, :, :3]).pow(2).sum(dim=-1)       # (B_a, pc, 7)
            dr_sq = (x_term[..., 3:9] - x_goal[:, None, :, 3:9]).pow(2).mean(dim=-1)    # (B_a, pc, 7)
            obj_cost = ((dp_sq + 0.15 * dr_sq) * is_obj[:, None, :]).sum(dim=-1) / is_obj.sum(dim=-1, keepdim=True).clamp_min(1.0)
            ee_cost = (dp_sq * is_ee[:, None, :]).sum(dim=-1) / is_ee.sum(dim=-1, keepdim=True).clamp_min(1.0)
            scores_parts.append(-(obj_cost + 0.20 * ee_cost))
        return torch.cat(scores_parts, dim=1)


class ForkJEPAAlignedCEMS57:
    """Exact `stable-worldmodel@21446f1e/planning/solver/cem.py` Solver (`mu[0]` output, NO `hold_still`, NO momentum)."""

    def __init__(
        self,
        domain,
        act_mean,
        act_std,
        horizon=5,
        num_samples=300,
        num_elites=30,
        num_iters=None,
        var_scale=1.0,
        min_std=1e-4,
        device='cuda',
    ):
        self.domain = str(domain)
        self.frameskip = BLOCK_STEPS_S57
        self.native_act_dim = int(OFFICIAL_SPEC_S57[domain]['act_dim'])
        self.block_dim = int(block_act_dim_s57(domain))
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = int(min(num_elites, num_samples))
        self.num_iters = int(paper_cem_iters_for_domain(domain) if num_iters is None else num_iters)
        self.var_scale = float(var_scale)
        self.min_std = float(min_std)
        self.device = torch.device(device)
        self.act_mean = torch.as_tensor(act_mean, device=self.device, dtype=torch.float32).reshape(1, 1, 1, self.block_dim)
        self.act_std = torch.as_tensor(act_std, device=self.device, dtype=torch.float32).reshape(1, 1, 1, self.block_dim)
        self._prev_mu_map = {}

    def reset(self):
        self._prev_mu_map = {}

    def _to_raw(self, z_std):
        return (z_std * self.act_std + self.act_mean).clamp(-1.0, 1.0)

    @torch.no_grad()
    def plan_batch(self, adapter, obs_list, env_ids, rng_seed=0):
        b_a = len(obs_list)
        adapter.prepare_step_batch(obs_list, env_ids, update_memory=True)

        # Warm-shift previous elite mean in standardized action space (ZERO hold_still injection!)
        mu = torch.zeros((b_a, self.horizon, self.block_dim), device=self.device, dtype=torch.float32)
        for i, eid in enumerate(env_ids):
            pm = self._prev_mu_map.get(eid)
            if pm is not None:
                mu[i, :-1] = pm[1:]
                mu[i, -1] = 0.0
        std = torch.full_like(mu, self.var_scale)

        gen = torch.Generator(device=self.device).manual_seed(int(rng_seed))
        for _it in range(self.num_iters):
            eps = torch.randn((b_a, self.num_samples, self.horizon, self.block_dim), generator=gen, device=self.device)
            z_seqs = mu[:, None] + std[:, None] * eps
            # Candidate 0 = current mean (no hold_still lock!)
            z_seqs[:, 0] = mu
            raw_seqs = self._to_raw(z_seqs)
            scores = adapter.score_sequences_batch(obs_list, raw_seqs, env_ids)       # (B_a, P)
            topk_idx = torch.topk(scores, k=self.num_elites, dim=1, largest=True).indices
            elites = torch.gather(
                z_seqs, 1,
                topk_idx[:, :, None, None].expand(b_a, self.num_elites, self.horizon, self.block_dim),
            )
            # Exact `stable-worldmodel/cem.py` update: pure elite mean & std (NO momentum=0.25!)
            mu = elites.mean(dim=1)
            std = elites.std(dim=1, unbiased=False).clamp_min(self.min_std)

        for i, eid in enumerate(env_ids):
            self._prev_mu_map[eid] = mu[i].detach().clone()

        # Return FINAL ELITE MEAN `mu[:, 0]` (exact `stable-worldmodel/cem.py`!) decoded to `(B_a, 5, d_a)`!
        best_blk = self._to_raw(mu[:, None, 0:1, :])[:, 0, 0, :].reshape(b_a, self.frameskip, self.native_act_dim)
        return best_blk.detach().cpu().numpy()


def evaluate_cem_goal_state_s57(
    domain,
    adapter,
    goal_episodes,
    act_mean,
    act_std,
    eval_blocks=10,
    horizon=5,
    num_samples=300,
    num_elites=30,
    num_iters=None,
    batch_envs=8,
    device='cuda',
):
    """Evaluate a model on the exact 32-episode disjoint 25-step reachable goal-state manifest."""
    n_eps = len(goal_episodes)
    planner = ForkJEPAAlignedCEMS57(
        domain=domain, act_mean=act_mean, act_std=act_std,
        horizon=horizon, num_samples=num_samples, num_elites=num_elites,
        num_iters=num_iters, device=device,
    )
    ep_results = []
    plan_times = []

    for start in range(0, n_eps, batch_envs):
        chunk = goal_episodes[start:start + batch_envs]
        b_cur = len(chunk)
        envs = [OfficialEnvS57(domain, frameskip=BLOCK_STEPS_S57) for _ in range(b_cur)]
        try:
            obs_list = []
            for i in range(b_cur):
                o_i = envs[i].reset(seed=int(chunk[i]['seed']))
                for w_blk in chunk[i].get('warmup_actions', []):
                    o_i, _, _, _, _ = envs[i].step(w_blk)
                obs_list.append(o_i)
            o_goals = [c['o_goal'] for c in chunk]
            x_goals = [c['x_goal'] for c in chunk]
            env_ids = [int(c['seed']) for c in chunk]

            init_m = [compute_goal_state_metrics_s57(domain, obs_list[i]['x'], x_goals[i]) for i in range(b_cur)]
            best_succ = [init_m[i]['goal_success'] for i in range(b_cur)]
            best_dist = [init_m[i]['obj_dist_max'] for i in range(b_cur)]
            off_rew_sum = [0.0] * b_cur
            off_succ_any = [0.0] * b_cur
            off_succ_last = [0.0] * b_cur
            active = [True] * b_cur

            planner.reset()
            adapter.reset_memory()
            adapter.prepare_goals_batch(domain, obs_list, o_goals, env_ids)

            for step_i in range(int(eval_blocks)):
                act_idx = [i for i in range(b_cur) if active[i]]
                if not act_idx:
                    break
                cur_obs = [obs_list[i] for i in act_idx]
                cur_ids = [env_ids[i] for i in act_idx]
                t0 = time.monotonic()
                if adapter.model_kind == 'random_ref':
                    rng = np.random.default_rng(int(chunk[act_idx[0]]['seed']) * 131 + step_i * 17)
                    a_blks = rng.uniform(-1.0, 1.0, size=(len(act_idx), BLOCK_STEPS_S57, envs[0].act_dim)).astype(np.float32)
                else:
                    a_blks = planner.plan_batch(adapter, cur_obs, cur_ids, rng_seed=int(chunk[act_idx[0]]['seed']) * 97 + step_i)
                plan_times.append((time.monotonic() - t0) / float(len(act_idx)))

                for loc_j, gi in enumerate(act_idx):
                    o_next, off_r, term, trunc, inf = envs[gi].step(a_blks[loc_j])
                    obs_list[gi] = o_next
                    off_rew_sum[gi] += float(off_r)
                    os_i = float(inf.get('official_success', 0.0))
                    off_succ_last[gi] = os_i
                    off_succ_any[gi] = max(off_succ_any[gi], os_i)
                    m_now = compute_goal_state_metrics_s57(domain, o_next['x'], x_goals[gi])
                    best_succ[gi] = max(best_succ[gi], m_now['goal_success'])
                    best_dist[gi] = min(best_dist[gi], m_now['obj_dist_max'])
                    if term or trunc:
                        active[gi] = False

            for i in range(b_cur):
                fin_m = compute_goal_state_metrics_s57(domain, obs_list[i]['x'], x_goals[i])
                d0 = float(init_m[i]['obj_dist_max'])
                df = float(fin_m['obj_dist_max'])
                db = float(best_dist[i])
                ep_results.append(dict(
                    seed=int(chunk[i]['seed']),
                    init_obj_dist=d0,
                    final_obj_dist=df,
                    best_obj_dist=db,
                    final_ee_dist=float(fin_m['ee_dist']),
                    final_ang_err=float(fin_m['ang_err']),
                    final_success=float(fin_m['goal_success']),
                    any_success=float(best_succ[i]),
                    dist_reduction_pct=float(100.0 * (d0 - df) / max(d0, 1e-6)),
                    best_dist_reduction_pct=float(100.0 * (d0 - db) / max(d0, 1e-6)),
                    official_env_reward_sum=float(off_rew_sum[i]),
                    official_env_final_success=float(off_succ_last[i]),
                    official_env_any_success=float(off_succ_any[i]),
                ))
        finally:
            for e in envs:
                e.close()

    def _m(k):
        return float(np.mean([r[k] for r in ep_results]))

    return dict(
        domain=domain,
        model=adapter.model_kind,
        n_episodes=n_eps,
        unit=GOAL_TOL_PHYS_S57[domain]['unit'],
        pos_tol=GOAL_TOL_PHYS_S57[domain]['pos_tol'],
        final_success_rate=_m('final_success'),
        any_success_rate=_m('any_success'),
        mean_init_obj_dist=_m('init_obj_dist'),
        mean_final_obj_dist=_m('final_obj_dist'),
        mean_best_obj_dist=_m('best_obj_dist'),
        mean_dist_reduction_pct=_m('dist_reduction_pct'),
        mean_best_dist_reduction_pct=_m('best_dist_reduction_pct'),
        mean_final_ee_dist=_m('final_ee_dist'),
        official_env_reward_mean=_m('official_env_reward_sum'),
        official_env_final_success_rate=_m('official_env_final_success'),
        official_env_block_endpoint_any_success_rate=_m('official_env_any_success'),
        official_env_any_success_rate=_m('official_env_any_success'),  # block-endpoint max across executed blocks
        official_env_success_granularity='block_endpoint (max over executed 5-step block endpoints, not per-substep max)',
        plan_ms_per_block=float(np.mean(plan_times) * 1000.0) if plan_times else 0.0,
        episodes=ep_results,
    )


__all__ = [
    'ForkJEPAAlignedCEMS57',
    'GOAL_TOL_PHYS_S57',
    'Stage57GoalStateAdapter',
    'compute_goal_state_metrics_s57',
    'evaluate_cem_goal_state_s57',
]
