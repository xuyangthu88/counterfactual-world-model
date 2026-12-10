"""Stage 53 Fork-JEPA / LeWM Aligned Receding-Horizon Multi-Step Trajectory CEM Planner.

Directly aligns the planning algorithm and controller interface across ALL world models
(`WhatIf-v6`, `Fork-JEPA`, `LeWM`, `CF-JEPA`, `DINO-WM`, `Slot-SSM`, `Official-EGNN-Vel`)
and `Oracle-Physics CEM`:
  - Receding-horizon multi-step continuous trajectory CEM over official action sequences
    `A in [-1, 1]^{P x H x act_dim}` (LeWM / Fork-JEPA standard: `H=5`, `P=256..300`, `E=30`,
    `I=8..10` iterations, momentum update, warm-started receding horizon `k_exec=1`).
  - 100% IDENTICAL controller interface & scoring objective (`official_aligned_score_torch`)
    for EVERY world model — ZERO hidden policy/ctx asymmetry!
  - Exact memory reset on episode boundaries (ZERO cross-episode memory contamination!).
  - Standardized CUDA-synchronized `batch_size=1` planning latency logging.
"""
import time

import numpy as np
import torch

from whatif.stage53.official_envs_s53 import (
    OFFICIAL_SPEC_S53,
    official_action_to_node_action,
    official_aligned_score_torch,
)

# Standard timing template matching 5-frame transitions (`widths = [1, 1, 2, 2, 2]`, `T_nat = 8`)
_TIMING_NP = dict(
    widths=np.array([1.0, 1.0, 2.0, 2.0, 2.0], np.float32),
    native_widths=np.ones(8, np.float32),
    nominal_widths=np.array([1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], np.float32),
    end_idx=np.array([0, 1, 3, 5, 7], np.int64),
    window=np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1],
    ], dtype=bool),
)


class Stage53WMPlannerAdapter:
    """Strictly symmetric world-model wrapper for Fork-JEPA-aligned multi-step trajectory CEM.

    EVERY model (WhatIf-v6, Fork-JEPA, LeWM, CF-JEPA, DINO-WM, Slot-SSM, Official-EGNN-Vel)
    receives the EXACT SAME official entity history `(x, fact, fa, role, parts, part_mask, widths)`
    and unrolls the EXACT SAME continuous official action sequences `A: (P, H, act_dim)`.
    """

    def __init__(self, model_kind, model, device='cuda', use_mem=True, cf_jepa_naive_prosp=False, chunk_size=1024, use_bf16=True):
        self.model_kind = model_kind
        self.model = model.eval()
        self.device = torch.device(device)
        self.is_whatif = model_kind.startswith('whatif_')
        self.use_mem = bool(use_mem and self.is_whatif and getattr(model, 'use_recurrent_mem', False))
        self.cf_jepa_naive_prosp = bool(cf_jepa_naive_prosp)
        self.chunk_size = int(chunk_size)
        self.use_bf16 = bool(use_bf16 and self.device.type == 'cuda')
        self._mem = None
        self._step_cache = None
        self._cfj_delta = None
        self._mem_map = {}
        self._step_cache_batch = None
        self._cfj_delta_batch = None
        self._tm = {
            k: torch.as_tensor(v, device=self.device)
            for k, v in _TIMING_NP.items()
        }

    def reset_memory(self):
        self._mem = None
        self._step_cache = None
        self._cfj_delta = None
        self._mem_map = {}
        self._step_cache_batch = None
        self._cfj_delta_batch = None

    def _batch_base_dict(self, obs_list):
        b_sz = len(obs_list)
        def _cat(key):
            return torch.as_tensor(np.stack([o[key] for o in obs_list], axis=0), device=self.device, dtype=torch.float32)

        return dict(
            x=_cat('x'),
            fact=_cat('fact'),
            fa=_cat('fa'),
            role=_cat('role'),
            geom=_cat('geom'),
            parts=_cat('parts'),
            part_mask=_cat('part_mask'),
            goal=_cat('goal'),
            widths=self._tm['widths'][None].expand(b_sz, -1).contiguous(),
            native_widths=self._tm['native_widths'][None].expand(b_sz, -1).contiguous(),
            nominal_widths=self._tm['nominal_widths'][None].expand(b_sz, -1).contiguous(),
            end_idx=self._tm['end_idx'][None].expand(b_sz, -1).contiguous(),
            window=self._tm['window'][None].expand(b_sz, -1, -1).contiguous(),
            has_concurrent_fact=False,
        )

    @torch.no_grad()
    def prepare_step_batch(self, obs_list, env_ids, update_memory=True):
        """Batched per-step physics abduction with strictly isolated per-episode memory slots."""
        self._step_cache_batch = None
        self._cfj_delta_batch = None
        b_a = len(obs_list)
        d_b = self._batch_base_dict(obs_list)
        if self.is_whatif:
            d_b['a'] = d_b['x'].new_zeros((b_a, 1, 6, 7))
            d_b['reset'] = d_b['x'].new_zeros((b_a, 1, 6, 9))
            prev = None
            if self.use_mem and all(eid in self._mem_map for eid in env_ids):
                keys = list(self._mem_map[env_ids[0]].keys())
                prev = {k: torch.cat([self._mem_map[eid][k] for eid in env_ids], dim=0) for k in keys}
            c = self.model.abduct_cached(d_b, prev_mem=prev, soft=0.0)
            self._step_cache_batch = c
            if update_memory and self.use_mem:
                mn = c['mem_next']
                for i, eid in enumerate(env_ids):
                    self._mem_map[eid] = {k: v[i:i + 1].detach() for k, v in mn.items()}
        elif self.cf_jepa_naive_prosp:
            d_f = dict(d_b)
            d_f['x'] = d_b['fact'][:, 0]
            d_f['a'] = d_b['fa'][:, None]
            d_f['reset'] = d_b['x'].new_zeros((b_a, 1, 6, 9))
            d_f['fact'] = d_b['fact'][:, 0:1].expand_as(d_b['fact']).clone()
            d_f['fa'] = torch.zeros_like(d_b['fa'])
            pred_f = self.model(d_f)['pose'][:, 0, -1]
            valid = (d_b['role'].sum(-1) > 0.5).to(pred_f.dtype)
            self._cfj_delta_batch = ((d_b['fact'][:, -1] - pred_f) * valid[..., None]).clamp(-3.0, 3.0)

    @torch.no_grad()
    def rollout_sequences_batch(self, obs_list, action_seqs_batch):
        """Batched rollout across `B_a` independent episodes (`action_seqs_batch: (B_a, P, H, act_dim)`)."""
        dom = obs_list[0]['domain']
        b_a, p_cnt, h_len, _ = action_seqs_batch.shape
        bp = b_a * p_cnt
        node_acts = official_action_to_node_action(dom, action_seqs_batch)  # (B_a, P, H, 6, 7)

        d_b = self._batch_base_dict(obs_list)
        def _tile_bp(t):
            return t[:, None].expand(b_a, p_cnt, *t.shape[1:]).reshape(bp, *t.shape[1:]).contiguous()

        d_full = {k: (_tile_bp(v) if torch.is_tensor(v) else v) for k, v in d_b.items()}
        x_cur = d_full['x'].clone()
        fact_cur = d_full['fact'].clone()
        fa_cur = d_full['fa'].clone()
        cfj_tile = _tile_bp(self._cfj_delta_batch) if self._cfj_delta_batch is not None else None
        cache_exp = (
            self.model.expand_cache(self._step_cache_batch, p_cnt)
            if (self.is_whatif and self._step_cache_batch is not None) else None
        )
        traj = []

        for t in range(h_len):
            if t == 0 and self.is_whatif and self._step_cache_batch is not None:
                d0 = dict(d_b)
                d0['a'] = node_acts[:, :, 0].contiguous()  # (B_a, P, 6, 7)
                d0['reset'] = x_cur.new_zeros((b_a, p_cnt, 6, 9))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                    p_step = self.model.rollout_from_cache(d0, self._step_cache_batch, soft=0.0)['pose'].float()  # (B_a, P, 5, 6, 9)
                p_step = p_step.reshape(bp, 5, 6, 9)
                a_flat = node_acts[:, :, 0].reshape(bp, 6, 7)
            else:
                a_t = node_acts[:, :, t].reshape(bp, 1, 6, 7)
                rst_t = x_cur.new_zeros((bp, 1, 6, 9))
                preds_c = []
                for lo in range(0, bp, self.chunk_size):
                    hi = min(bp, lo + self.chunk_size)
                    d_sub = {
                        'x': x_cur[lo:hi],
                        'fact': fact_cur[lo:hi],
                        'fa': fa_cur[lo:hi],
                        'role': d_full['role'][lo:hi],
                        'geom': d_full['geom'][lo:hi],
                        'parts': d_full['parts'][lo:hi],
                        'part_mask': d_full['part_mask'][lo:hi],
                        'goal': d_full['goal'][lo:hi],
                        'widths': d_full['widths'][lo:hi],
                        'native_widths': d_full['native_widths'][lo:hi],
                        'nominal_widths': d_full['nominal_widths'][lo:hi],
                        'end_idx': d_full['end_idx'][lo:hi],
                        'window': d_full['window'][lo:hi],
                        'a': a_t[lo:hi],
                        'reset': rst_t[lo:hi],
                        'has_concurrent_fact': False,
                    }
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                        if cache_exp is not None:
                            c_sub = dict(
                                facts={k: (v[lo:hi] if v.ndim > 0 else v) for k, v in cache_exp['facts'].items()},
                                mem_next=None,
                            )
                            p_seq = self.model.rollout_from_cache(d_sub, c_sub, soft=0.0)['pose'][:, 0].float()
                        else:
                            p_seq = self.model(d_sub)['pose'][:, 0].float()
                            if cfj_tile is not None:
                                p_seq = p_seq + cfj_tile[lo:hi, None]
                    preds_c.append(p_seq)
                p_step = torch.cat(preds_c, dim=0)
                a_flat = a_t[:, 0]
            x_next = p_step[:, -1]
            traj.append(x_next)
            fact_cur = torch.cat([x_cur[:, None], p_step], dim=1)
            fa_cur = a_flat
            x_cur = x_next

        return torch.stack(traj, dim=1).reshape(b_a, p_cnt, h_len, 6, 9)

    def _base_dict(self, obs_dict, b_sz):
        def _t(arr, dt=torch.float32):
            x = torch.as_tensor(arr, device=self.device, dtype=dt)
            return x[None].expand(b_sz, *x.shape).contiguous()

        d = dict(
            x=_t(obs_dict['x']),
            fact=_t(obs_dict['fact']),
            fa=_t(obs_dict['fa']),
            role=_t(obs_dict['role']),
            geom=_t(obs_dict['geom']),
            parts=_t(obs_dict['parts']),
            part_mask=_t(obs_dict['part_mask']),
            goal=_t(obs_dict['goal']),
            widths=self._tm['widths'][None].expand(b_sz, -1),
            native_widths=self._tm['native_widths'][None].expand(b_sz, -1),
            nominal_widths=self._tm['nominal_widths'][None].expand(b_sz, -1),
            end_idx=self._tm['end_idx'][None].expand(b_sz, -1),
            window=self._tm['window'][None].expand(b_sz, -1, -1),
            has_concurrent_fact=False,
        )
        return d

    @torch.no_grad()
    def prepare_step(self, obs_dict, update_memory=True):
        """Run one-time per-step latent physics abduction (WhatIf) or leak-free baseline setup."""
        self._step_cache = None
        self._cfj_delta = None
        if self.is_whatif:
            d1 = self._base_dict(obs_dict, 1)
            d1['a'] = d1['x'].new_zeros((1, 1, 6, 7))
            d1['reset'] = d1['x'].new_zeros((1, 1, 6, 9))
            prev = self._mem if self.use_mem else None
            c = self.model.abduct_cached(d1, prev_mem=prev, soft=0.0)
            self._step_cache = c
            if update_memory and self.use_mem:
                self._mem = c['mem_next']
        elif self.cf_jepa_naive_prosp:
            # Explicit diagnostic ONLY: naive prospective CF-JEPA Eq. 2 residual reuse from last step!
            d1 = self._base_dict(obs_dict, 1)
            d_f = dict(d1)
            d_f['x'] = d1['fact'][:, 0]
            d_f['a'] = d1['fa'][:, None]
            d_f['reset'] = d1['x'].new_zeros((1, 1, 6, 9))
            d_f['fact'] = d1['fact'][:, 0:1].expand_as(d1['fact']).clone()
            d_f['fa'] = torch.zeros_like(d1['fa'])
            pred_f = self.model(d_f)['pose'][:, 0, -1]
            valid = (d1['role'].sum(-1) > 0.5).to(pred_f.dtype)
            self._cfj_delta = ((d1['fact'][:, -1] - pred_f) * valid[..., None]).clamp(-3.0, 3.0)

    @torch.no_grad()
    def rollout_sequences(self, obs_dict, action_seqs):
        """Autoregressively unroll `P` official continuous action sequences of length `H`.

        Args:
          obs_dict: current official observation dict from `OfficialEnvS53`.
          action_seqs: `(P, H, act_dim)` float32 tensor in `[-1, 1]` on `self.device`.
        Returns:
          pred_traj: `(P, H, 6, 9)` predicted entity poses at every horizon step `t = 0..H-1`.
        """
        dom = obs_dict['domain']
        p_cnt, h_len, _ = action_seqs.shape
        node_acts = official_action_to_node_action(dom, action_seqs)  # (P, H, 6, 7)

        # Preserve real physics history `(fact_real, fa_real)` across horizon steps for ALL models!
        d_full = self._base_dict(obs_dict, p_cnt)
        x_cur = d_full['x'].clone()
        fact_cur = d_full['fact'].clone()
        fa_cur = d_full['fa'].clone()
        traj = []

        for t in range(h_len):
            a_t = node_acts[:, t:t + 1]  # (P, 1, 6, 7)
            if t == 0 and self.is_whatif and self._step_cache is not None:
                # Exact mathematical identity at t=0: all P branches share the exact same x_0,
                # so evaluating (B=1, K=P) shares ONE zero-reference slot instead of P duplicates!
                d1 = self._base_dict(obs_dict, 1)
                d1['a'] = node_acts[:, 0:1].transpose(0, 1).contiguous()  # (1, P, 6, 7)
                d1['reset'] = x_cur.new_zeros((1, p_cnt, 6, 9))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                    p_step = self.model.rollout_from_cache(d1, self._step_cache, soft=0.0)['pose'][0].float()  # (P, 5, 6, 9)
            else:
                rst_t = x_cur.new_zeros((p_cnt, 1, 6, 9))
                preds_c = []
                for lo in range(0, p_cnt, self.chunk_size):
                    hi = min(p_cnt, lo + self.chunk_size)
                    m = hi - lo
                    d_sub = {
                        'x': x_cur[lo:hi],
                        'fact': fact_cur[lo:hi],
                        'fa': fa_cur[lo:hi],
                        'role': d_full['role'][lo:hi],
                        'geom': d_full['geom'][lo:hi],
                        'parts': d_full['parts'][lo:hi],
                        'part_mask': d_full['part_mask'][lo:hi],
                        'goal': d_full['goal'][lo:hi],
                        'widths': d_full['widths'][lo:hi],
                        'native_widths': d_full['native_widths'][lo:hi],
                        'nominal_widths': d_full['nominal_widths'][lo:hi],
                        'end_idx': d_full['end_idx'][lo:hi],
                        'window': d_full['window'][lo:hi],
                        'a': a_t[lo:hi],
                        'reset': rst_t[lo:hi],
                        'has_concurrent_fact': False,
                    }
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                        if self.is_whatif and self._step_cache is not None:
                            c_m = self.model.expand_cache(self._step_cache, m)
                            p_seq = self.model.rollout_from_cache(d_sub, c_m, soft=0.0)['pose'][:, 0].float()  # (m, 5, 6, 9)
                        else:
                            p_seq = self.model(d_sub)['pose'][:, 0].float()  # (m, 5, 6, 9)
                            if self._cfj_delta is not None:
                                p_seq = p_seq + self._cfj_delta[:, None]
                    preds_c.append(p_seq)
                p_step = torch.cat(preds_c, dim=0)  # (P, 5, 6, 9)
            x_next = p_step[:, -1]              # (P, 6, 9)
            traj.append(x_next)
            # Update autoregressive state & short-term motion context for next horizon step!
            # Keep initial real probe at t=0, then roll forward predicted motion frames.
            fact_cur = torch.cat([x_cur[:, None], p_step], dim=1)
            fa_cur = a_t[:, 0]
            x_cur = x_next

        return torch.stack(traj, dim=1)  # (P, H, 6, 9)


class OraclePhysicsPlannerAdapter:
    """Exact True-Simulator Adapter plugging directly into `ForkJEPATrajectoryCEM` for solvability verification!"""

    def __init__(self, env, device='cpu'):
        self.env = env
        self.device = torch.device(device)
        self.model_kind = 'oracle_physics'

    def reset_memory(self):
        pass

    def prepare_step(self, obs_dict, update_memory=True):
        pass

    @torch.no_grad()
    def rollout_sequences(self, obs_dict, action_seqs):
        seqs_np = action_seqs.detach().cpu().numpy()
        end_poses, _, _ = self.env.rollout_action_sequences(seqs_np)
        # Return `(P, 1, 6, 9)` terminal pose (or replicate across H for uniform interface)
        ep_t = torch.as_tensor(end_poses, device=action_seqs.device, dtype=torch.float32)
        return ep_t[:, None].expand(-1, action_seqs.size(1), -1, -1)


class ForkJEPATrajectoryCEM:
    """Fork-JEPA / LeWM Aligned Receding-Horizon Multi-Step Continuous Trajectory CEM Planner.

    Optimizes continuous official action sequences `A in [-1, 1]^{H x act_dim}` via iterative
    Gaussian Cross-Entropy Method (`I` iterations, `P` samples, `E` elites, momentum update,
    warm-started receding-horizon MPC executing first action `a*_0`).
    """

    def __init__(
        self,
        domain,
        horizon=5,
        num_samples=256,
        num_elites=30,
        num_iters=8,
        momentum=0.25,
        init_std=0.65,
        min_std=0.05,
        gamma=0.95,
        terminal_weight=2.0,
        include_approach=True,
        device='cuda',
    ):
        self.domain = domain
        self.act_dim = int(OFFICIAL_SPEC_S53[domain]['act_dim'])
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = int(min(num_elites, num_samples))
        self.num_iters = int(num_iters)
        self.momentum = float(momentum)
        self.init_std = float(init_std)
        self.min_std = float(min_std)
        self.gamma = float(gamma)
        self.terminal_weight = float(terminal_weight)
        self.include_approach = bool(include_approach)
        self.device = torch.device(device)
        self._prev_mu = None
        self._prev_mu_map = {}

    def reset(self):
        self._prev_mu = None
        self._prev_mu_map = {}

    @torch.no_grad()
    def plan_batch(self, adapter, obs_list, env_ids, seeds):
        """Vectorized receding-horizon CEM across `B_a` independent episodes (mathematically identical to `plan()`!)."""
        b_a = len(obs_list)
        rem = max(1, int(obs_list[0]['max_steps']) - int(obs_list[0]['step_count']))
        h_eff = min(self.horizon, rem)
        dev = self.device

        gens = []
        for s in seeds:
            g = torch.Generator(device=dev)
            g.manual_seed(int(s))
            gens.append(g)

        adapter.prepare_step_batch(obs_list, env_ids, update_memory=True)

        mu = torch.zeros((b_a, h_eff, self.act_dim), device=dev)
        for i, eid in enumerate(env_ids):
            pm = self._prev_mu_map.get(eid)
            if pm is not None and pm.size(0) >= h_eff and h_eff > 1:
                mu[i, :-1] = pm[1:h_eff]
        std = torch.full((b_a, h_eff, self.act_dim), self.init_std, device=dev)

        goal_b = torch.as_tensor(np.stack([o['goal_blocks'] for o in obs_list], axis=0), device=dev, dtype=torch.float32)  # (B_a, 2, 9)
        disc = torch.tensor([self.gamma ** t for t in range(h_eff)], device=dev, dtype=torch.float32)
        disc[-1] = disc[-1] + self.terminal_weight

        best_seq = mu.clone()
        best_score = torch.full((b_a,), -1e18, device=dev)

        for it in range(self.num_iters):
            eps = torch.stack([
                torch.randn((self.num_samples, h_eff, self.act_dim), device=dev, generator=g)
                for g in gens
            ], dim=0)  # (B_a, P, H, act_dim)
            seqs = (mu[:, None] + std[:, None] * eps).clamp(-1.0, 1.0)
            seqs[:, 0] = mu.clamp(-1.0, 1.0)
            if it == 0 and self.num_samples >= 2:
                seqs[:, 1] = 0.0

            pred_traj = adapter.rollout_sequences_batch(obs_list, seqs)  # (B_a, P, H, 6, 9)
            g_tile = goal_b[:, None, None].expand(b_a, self.num_samples, h_eff, -1, -1)
            step_scores = official_aligned_score_torch(
                self.domain, pred_traj, g_tile, include_approach=self.include_approach
            )  # (B_a, P, H)
            traj_scores = (step_scores * disc[None, None]).sum(dim=-1)  # (B_a, P)

            top_vals, top_idx = torch.topk(traj_scores, k=self.num_elites, dim=1)  # (B_a, E)
            b_arange = torch.arange(b_a, device=dev)
            improved = top_vals[:, 0] > best_score
            best_score = torch.where(improved, top_vals[:, 0], best_score)
            cand_best = seqs[b_arange, top_idx[:, 0]]
            best_seq = torch.where(improved[:, None, None], cand_best, best_seq)

            elites = seqs[b_arange[:, None], top_idx]  # (B_a, E, H, act_dim)
            e_mean = elites.mean(dim=1)
            e_std = elites.std(dim=1, unbiased=False).clamp(self.min_std, 1.0)
            mu = self.momentum * mu + (1.0 - self.momentum) * e_mean
            std = (self.momentum * std + (1.0 - self.momentum) * e_std).clamp(self.min_std, 1.0)

        for i, eid in enumerate(env_ids):
            self._prev_mu_map[eid] = best_seq[i].clone()
        return best_seq[:, 0].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def plan(self, adapter, obs_dict, seed=0):
        """Plan one receding-horizon MPC step and return official action `np.ndarray(act_dim,)` in `[-1, 1]`."""
        rem = max(1, int(obs_dict['max_steps']) - int(obs_dict['step_count']))
        h_eff = min(self.horizon, rem)
        dev = self.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

        adapter.prepare_step(obs_dict, update_memory=True)

        # Warm-start mean by shifting previous optimal sequence (standard LeWM/Fork-JEPA MPC-CEM!)
        if self._prev_mu is not None and self._prev_mu.size(0) >= h_eff:
            mu = torch.zeros((h_eff, self.act_dim), device=dev)
            if h_eff > 1:
                mu[:-1] = self._prev_mu[1:h_eff]
        else:
            mu = torch.zeros((h_eff, self.act_dim), device=dev)
        std = torch.full((h_eff, self.act_dim), self.init_std, device=dev)

        goal_b = torch.as_tensor(obs_dict['goal_blocks'], device=dev, dtype=torch.float32)  # (2, 9)
        disc = torch.tensor([self.gamma ** t for t in range(h_eff)], device=dev, dtype=torch.float32)
        disc[-1] = disc[-1] + self.terminal_weight

        best_seq = mu.clone()
        best_score = -1e18

        for it in range(self.num_iters):
            eps = torch.randn((self.num_samples, h_eff, self.act_dim), device=dev, generator=gen)
            seqs = (mu[None] + std[None] * eps).clamp(-1.0, 1.0)
            # Always keep current mean & zero-action sequence in candidate pool (guaranteed non-regression!)
            seqs[0] = mu.clamp(-1.0, 1.0)
            if it == 0 and self.num_samples >= 2:
                seqs[1] = 0.0

            pred_traj = adapter.rollout_sequences(obs_dict, seqs)  # (P, H, 6, 9)
            g_tile = goal_b[None, None].expand(self.num_samples, h_eff, -1, -1)
            step_scores = official_aligned_score_torch(
                self.domain, pred_traj, g_tile, include_approach=self.include_approach
            )  # (P, H)
            traj_scores = (step_scores * disc[None]).sum(dim=-1)  # (P,)

            top_vals, top_idx = torch.topk(traj_scores, k=self.num_elites, dim=0)
            if float(top_vals[0].item()) > best_score:
                best_score = float(top_vals[0].item())
                best_seq = seqs[top_idx[0]].clone()

            elites = seqs[top_idx]  # (E, H, act_dim)
            e_mean = elites.mean(dim=0)
            e_std = elites.std(dim=0, unbiased=False).clamp(self.min_std, 1.0)
            mu = self.momentum * mu + (1.0 - self.momentum) * e_mean
            std = (self.momentum * std + (1.0 - self.momentum) * e_std).clamp(self.min_std, 1.0)

        self._prev_mu = best_seq.clone()
        return best_seq[0].detach().cpu().numpy().astype(np.float32)


def evaluate_planner_on_official_env(
    domain, adapter, planner, eval_seeds, device='cuda', benchmark_latency=True, batch_envs=8
):
    """Evaluate ANY world model or Oracle-Physics inside `ForkJEPATrajectoryCEM` on 100% OFFICIAL env!"""
    from whatif.stage53.official_envs_s53 import OfficialEnvS53

    dev = torch.device(device)
    off_rets, sparse_rets, off_succs, off_fracs, step_ms = [], [], [], [], []
    bs1_ms = None

    # Fast vectorized multi-episode waves for GPU world models (exact same per-episode RNG/CEM/memory!)
    if isinstance(adapter, Stage53WMPlannerAdapter) and int(batch_envs) > 1 and len(eval_seeds) > 1:
        n_tot = len(eval_seeds)
        off_rets = [0.0] * n_tot
        sparse_rets = [0.0] * n_tot
        off_succs = [0.0] * n_tot
        off_fracs = [0.0] * n_tot
        w_sz = min(int(batch_envs), n_tot)
        envs = [OfficialEnvS53(domain) for _ in range(w_sz)]
        try:
            for lo in range(0, n_tot, w_sz):
                hi = min(n_tot, lo + w_sz)
                m = hi - lo
                wave_ids = list(range(lo, hi))
                obs_cur = [envs[i].reset(seed=int(eval_seeds[lo + i])) for i in range(m)]
                adapter.reset_memory()
                planner.reset()

                # Standardized CUDA-synced bs=1 single-episode latency benchmark on episode 0
                if benchmark_latency and bs1_ms is None:
                    o0 = obs_cur[0]
                    for _w in range(1):
                        adapter.reset_memory(); planner.reset()
                        _ = planner.plan(adapter, o0, seed=999)
                    ts_l = []
                    for _r in range(3):
                        adapter.reset_memory(); planner.reset()
                        if dev.type == 'cuda':
                            torch.cuda.synchronize(dev)
                        t0 = time.perf_counter()
                        _ = planner.plan(adapter, o0, seed=999 + _r)
                        if dev.type == 'cuda':
                            torch.cuda.synchronize(dev)
                        ts_l.append((time.perf_counter() - t0) * 1000.0)
                    bs1_ms = round(float(np.mean(ts_l)), 2)
                    adapter.reset_memory(); planner.reset()

                done = [False] * m
                ep_r = [0.0] * m
                ep_sp = [0.0] * m
                any_s = [0.0] * m
                max_f = [0.0] * m
                last_s = [0.0] * m
                last_f = [0.0] * m
                max_steps = envs[0].max_steps
                for t in range(max_steps):
                    act_slots = [i for i in range(m) if not done[i]]
                    if not act_slots:
                        break
                    a_obs = [obs_cur[i] for i in act_slots]
                    a_eids = [wave_ids[i] for i in act_slots]
                    a_seeds = [10000 + wave_ids[i] * 100 + t for i in act_slots]
                    acts = planner.plan_batch(adapter, a_obs, a_eids, a_seeds)
                    for idx_k, slot_i in enumerate(act_slots):
                        o_n, off_r, term, trunc, inf = envs[slot_i].step(acts[idx_k])
                        obs_cur[slot_i] = o_n
                        ep_r[slot_i] += float(off_r)
                        ep_sp[slot_i] += float(inf.get('official_sparse_reward', 0.0))
                        ls = float(inf['official_success'])
                        lf = float(inf['official_frac_success'])
                        last_s[slot_i] = ls
                        last_f[slot_i] = lf
                        any_s[slot_i] = max(any_s[slot_i], ls)
                        max_f[slot_i] = max(max_f[slot_i], lf)
                        if term or trunc:
                            done[slot_i] = True
                for i in range(m):
                    off_rets[lo + i] = ep_r[i]
                    sparse_rets[lo + i] = ep_sp[i]
                    off_succs[lo + i] = any_s[i] if domain == 'pusht' else last_s[i]
                    off_fracs[lo + i] = max_f[i] if domain == 'pusht' else last_f[i]
        finally:
            for e in envs:
                e.close()
    else:
        env = OfficialEnvS53(domain)
        try:
            for ei, sd in enumerate(eval_seeds):
                obs = env.reset(seed=int(sd))
                adapter.reset_memory()
                planner.reset()

                # Standardized CUDA-synced bs=1 single-step latency benchmark (warmup + 3 runs) on ep 0
                if benchmark_latency and bs1_ms is None and not isinstance(adapter, OraclePhysicsPlannerAdapter):
                    for _w in range(1):
                        adapter.reset_memory(); planner.reset()
                        _ = planner.plan(adapter, obs, seed=999)
                    ts_l = []
                    for _r in range(3):
                        adapter.reset_memory(); planner.reset()
                        if dev.type == 'cuda':
                            torch.cuda.synchronize(dev)
                        t0 = time.perf_counter()
                        _ = planner.plan(adapter, obs, seed=999 + _r)
                        if dev.type == 'cuda':
                            torch.cuda.synchronize(dev)
                        ts_l.append((time.perf_counter() - t0) * 1000.0)
                    bs1_ms = round(float(np.mean(ts_l)), 2)
                    adapter.reset_memory(); planner.reset()

                ep_ret = 0.0
                ep_sparse = 0.0
                any_succ = 0.0
                max_frac = 0.0
                last_succ = 0.0
                last_frac = 0.0
                for t in range(env.max_steps):
                    t0 = time.perf_counter()
                    act = planner.plan(adapter, obs, seed=10000 + ei * 100 + t)
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                    obs, off_r, term, trunc, inf = env.step(act)
                    ep_ret += float(off_r)
                    ep_sparse += float(inf.get('official_sparse_reward', 0.0))
                    last_succ = float(inf['official_success'])
                    last_frac = float(inf['official_frac_success'])
                    any_succ = max(any_succ, last_succ)
                    max_frac = max(max_frac, last_frac)
                    if term or trunc:
                        break
                off_rets.append(ep_ret)
                sparse_rets.append(ep_sparse)
                # PushT terminates upon coverage > 0.95 (any_succ); MuJoCo/CW evaluate final/achieved official success
                off_succs.append(any_succ if domain == 'pusht' else last_succ)
                off_fracs.append(max_frac if domain == 'pusht' else last_frac)
        finally:
            env.close()

    return dict(
        domain=domain,
        upstream=OFFICIAL_SPEC_S53[domain]['upstream'],
        n_eval=len(eval_seeds),
        official_return_mean=round(float(np.mean(off_rets)), 4),
        official_return_std=round(float(np.std(off_rets)), 4),
        official_sparse_return_mean=round(float(np.mean(sparse_rets)), 4),
        official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
        official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
        plan_ms_bs1=bs1_ms if bs1_ms is not None else round(float(np.mean(step_ms)), 2),
        planner=dict(
            type='ForkJEPATrajectoryCEM',
            horizon=planner.horizon,
            num_samples=planner.num_samples,
            num_elites=planner.num_elites,
            num_iters=planner.num_iters,
        ),
    )
