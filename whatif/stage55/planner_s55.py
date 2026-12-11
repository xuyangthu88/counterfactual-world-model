"""Stage 55 Official-Reward-Only Paper-Budget Trajectory CEM Planner.

Upgrades over Stage 54 (`whatif/stage54/fork_jepa_planner_s54.py`):
  1. 100% Official-Simulator Reward Across ALL 8 Benchmarks (ZERO custom proxy!):
     - Uses `official_simulator_reward_s55_torch` everywhere, INCLUDING exact official sparse `{0, 1}`
       reward on `ogbench_single` and `ogbench_double` (removes Stage 54's negative-L2 OGBench proxy!).
     - Uses exact raw-quaternion `cw_pushing` reward (`MAE = 1.1e-5` vs Stage 54's `1.14`!).
  2. Paper-Aligned CEM Budget (`arXiv:2611.28350` App. B.3 & `lucas-maes/le-wm@8edfeb33/config/eval/solver/cem.yaml`):
     - `horizon = 5`, `num_samples = 300`, `num_elites = 30`, `init_std = 1.0`,
       `num_iters = 30` on `pusht` and `num_iters = 10` on the other 7 official domains,
       receding-horizon MPC executing 1 step before replanning!
  3. 100% Symmetric Adapter (`Stage55UnifiedAdapter`):
     - Supports BOTH two-phase `PaperAlignedJEPA + PostHocStateReadoutS55` (`fork_jepa_s55`, `lewm_s55`,
       `cf_jepa_s55`) AND object-centric `PureNeuralSCMWhatIfV6S54` (`whatif_v6_full`, `ab_no_exo`, etc.)
       under identical observations, seeds, horizon, budget, and official simulator rewards.
  4. Uses `OfficialEnvS55` with proper Gymnasium early-termination break inside `frameskip > 1`.
"""
import time

import numpy as np
import torch

from whatif.stage54.whatif_v6_s54 import extract_attr_s54
from whatif.stage55.fork_jepa_s55 import decode_rollout_with_readout
from whatif.stage55.official_rewards_s55 import (
    MAX_ACT_DIM,
    OFFICIAL_SPEC_S54,
    OfficialEnvS55,
    hold_still_action,
    official_action_to_node_action,
    official_obs_to_entities_torch,
    official_simulator_reward_s55_torch,
)


def paper_cem_iters_for_domain(domain):
    """Exact Fork-JEPA App. B.3 & LeWM App. D iteration budget: 30 on PushT, 10 on all other envs."""
    return 30 if str(domain) == 'pusht' else 10


class Stage55UnifiedAdapter:
    """Zero-bias unified world-model adapter for Stage 55 JEPA+Readout & WhatIf-v6 models."""

    def __init__(
        self,
        model_kind,
        model,
        readout_head=None,
        device='cuda',
        cf_jepa_prosp=False,
        chunk_size=2400,
        use_bf16=True,
    ):
        self.model_kind = str(model_kind)
        self.model = model.eval()
        self.readout_head = readout_head.eval() if readout_head is not None else None
        self.device = torch.device(device)
        self.is_whatif = self.model_kind.startswith('whatif_') or self.model_kind.startswith('ab_')
        self.use_mem = bool(self.is_whatif and getattr(model, 'use_recurrent_mem', False))
        self.cf_jepa_prosp = bool(cf_jepa_prosp)
        self.chunk_size = int(chunk_size)
        self.use_bf16 = bool(use_bf16 and self.device.type == 'cuda')

        self._mem = None
        self._step_cache = None
        self._cfj_delta = None
        self._mem_map = {}
        self._step_cache_batch = None
        self._cfj_delta_batch = None

    def reset_memory(self):
        self._mem = None
        self._step_cache = None
        self._cfj_delta = None
        self._mem_map = {}
        self._step_cache_batch = None
        self._cfj_delta_batch = None

    def _to_batch_tensors(self, obs_list):
        def _st(key, dt=torch.float32):
            return torch.as_tensor(np.stack([o[key] for o in obs_list], axis=0), device=self.device, dtype=dt)

        return dict(
            obs_hist=_st('obs_hist'),
            ent_hist=_st('ent_hist'),
            act_hist_raw=_st('act_hist_raw'),
            act_hist_node=_st('act_hist_node'),
            hist_valid=_st('hist_valid'),
            obs_mask=_st('obs_mask'),
            role=_st('role'),
            parts=_st('parts'),
            part_mask=_st('part_mask'),
            domain_id=torch.tensor([int(o['domain_id']) for o in obs_list], device=self.device, dtype=torch.long),
        )

    @torch.no_grad()
    def prepare_step(self, obs_dict, update_memory=True):
        self._step_cache = None
        self._cfj_delta = None
        d1 = self._to_batch_tensors([obs_dict])
        has_prev = d1['hist_valid'][:, 1]
        if self.is_whatif:
            attr, valid = extract_attr_s54(d1)
            prev = self._mem if (self.use_mem and float(has_prev[0].item()) > 0.5) else None
            c = self.model.abduct_cached(
                d1['ent_hist'][:, 1], d1['ent_hist'][:, 2], d1['act_hist_node'][:, 1],
                attr, valid, d1['obs_hist'][:, 1], d1['obs_hist'][:, 2], d1['obs_mask'], d1['domain_id'],
                prev_mem=prev, has_prev=has_prev,
            )
            self._step_cache = c
            if update_memory and self.use_mem and float(has_prev[0].item()) > 0.5:
                self._mem = c['mem_next']
        elif self.cf_jepa_prosp:
            if float(has_prev[0].item()) > 0.5:
                o_prev_hist = torch.cat([torch.zeros_like(d1['obs_hist'][:, 0:1]), d1['obs_hist'][:, 0:2]], dim=1)
                a_prev_hist = torch.cat([torch.zeros_like(d1['act_hist_raw'][:, 0:1]), d1['act_hist_raw'][:, 0:1]], dim=1)
                hv_prev = torch.cat([torch.zeros_like(d1['hist_valid'][:, 0:1]), d1['hist_valid'][:, 0:2]], dim=1)
                a_last = d1['act_hist_raw'][:, 1:2, None, :]
                pred_last = decode_rollout_with_readout(
                    self.model, self.readout_head, o_prev_hist, a_prev_hist, a_last,
                    d1['obs_mask'], d1['domain_id'], hist_valid=hv_prev,
                )['obs_seq'][:, 0, 0]
                self._cfj_delta = ((d1['obs_hist'][:, 2] - pred_last) * d1['obs_mask']).clamp(-5.0, 5.0)
            else:
                self._cfj_delta = torch.zeros_like(d1['obs_hist'][:, 2])

    @torch.no_grad()
    def prepare_step_batch(self, obs_list, env_ids, update_memory=True):
        self._step_cache_batch = None
        self._cfj_delta_batch = None
        db = self._to_batch_tensors(obs_list)
        has_prev = db['hist_valid'][:, 1]
        if self.is_whatif:
            attr, valid = extract_attr_s54(db)
            prev = None
            if self.use_mem and all(eid in self._mem_map for eid in env_ids):
                keys = list(self._mem_map[env_ids[0]].keys())
                prev = {k: torch.cat([self._mem_map[eid][k] for eid in env_ids], dim=0) for k in keys}
            c = self.model.abduct_cached(
                db['ent_hist'][:, 1], db['ent_hist'][:, 2], db['act_hist_node'][:, 1],
                attr, valid, db['obs_hist'][:, 1], db['obs_hist'][:, 2], db['obs_mask'], db['domain_id'],
                prev_mem=prev, has_prev=has_prev,
            )
            self._step_cache_batch = c
            if update_memory and self.use_mem:
                mn = c['mem_next']
                for i, eid in enumerate(env_ids):
                    if float(has_prev[i].item()) > 0.5:
                        self._mem_map[eid] = {k: v[i:i + 1].detach() for k, v in mn.items()}
        elif self.cf_jepa_prosp:
            o_prev_hist = torch.cat([torch.zeros_like(db['obs_hist'][:, 0:1]), db['obs_hist'][:, 0:2]], dim=1)
            a_prev_hist = torch.cat([torch.zeros_like(db['act_hist_raw'][:, 0:1]), db['act_hist_raw'][:, 0:1]], dim=1)
            hv_prev = torch.cat([torch.zeros_like(db['hist_valid'][:, 0:1]), db['hist_valid'][:, 0:2]], dim=1)
            hv_prev_safe = hv_prev.clone()
            hv_prev_safe[:, -1] = 1.0
            a_last = db['act_hist_raw'][:, 1:2, None, :]
            pred_last = decode_rollout_with_readout(
                self.model, self.readout_head, o_prev_hist, a_prev_hist, a_last,
                db['obs_mask'], db['domain_id'], hist_valid=hv_prev_safe,
            )['obs_seq'][:, 0, 0]
            delta = ((db['obs_hist'][:, 2] - pred_last) * db['obs_mask']).clamp(-5.0, 5.0)
            self._cfj_delta_batch = delta * has_prev.unsqueeze(-1)

    @torch.no_grad()
    def rollout_sequences(self, obs_dict, action_seqs, return_obs=False):
        out = self.rollout_sequences_batch([obs_dict], action_seqs[None], single_cache=True, return_obs=return_obs)
        return (out[0][0], out[1][0]) if return_obs else out[0]

    @torch.no_grad()
    def rollout_sequences_batch(self, obs_list, action_seqs_batch, single_cache=False, return_obs=False):
        dom = obs_list[0]['domain']
        b_a, p_cnt, h_len, adim = action_seqs_batch.shape
        db = self._to_batch_tensors(obs_list)

        a_pad = action_seqs_batch.new_zeros((b_a, p_cnt, h_len, MAX_ACT_DIM))
        a_pad[..., :adim] = action_seqs_batch.clamp(-1.0, 1.0)

        if self.is_whatif:
            attr, valid = extract_attr_s54(db)
            cache = self._step_cache if single_cache else self._step_cache_batch
            a_node = official_action_to_node_action(dom, action_seqs_batch)
            x_start = db['ent_hist'][:, 2]
            o_start = db['obs_hist'][:, 2]
            exo_w = 1.0 if self.model.exo_mode == 'neural' else 0.0
            p_chunk = max(1, self.chunk_size // max(1, b_a))
            parts, obs_parts = [], []
            for lo in range(0, p_cnt, p_chunk):
                hi = min(p_cnt, lo + p_chunk)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                    ro = self.model.rollout_from_cache_multistep(
                        x_start, o_start, a_node[:, lo:hi], a_pad[:, lo:hi],
                        attr, valid, db['obs_mask'], db['domain_id'], cache, exo_weight=exo_w,
                    )
                parts.append(ro['pose'].float())
                obs_parts.append(ro['obs_pred'].float())
            ent_all = torch.cat(parts, dim=1)
            obs_all = torch.cat(obs_parts, dim=1)
            return (ent_all, obs_all) if return_obs else ent_all

        # Two-phase PaperAlignedJEPA + PostHocStateReadoutS55!
        cfj_d = self._cfj_delta if single_cache else self._cfj_delta_batch
        p_chunk = max(1, self.chunk_size // max(1, b_a))
        obs_parts = []
        for lo in range(0, p_cnt, p_chunk):
            hi = min(p_cnt, lo + p_chunk)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                o_seq = decode_rollout_with_readout(
                    self.model, self.readout_head, db['obs_hist'], db['act_hist_raw'],
                    a_pad[:, lo:hi], db['obs_mask'], db['domain_id'], hist_valid=db['hist_valid'],
                )['obs_seq'].float()
                if cfj_d is not None:
                    o_seq = o_seq + cfj_d[:, None, None, :]
            obs_parts.append(o_seq)
        obs_pred = torch.cat(obs_parts, dim=1)
        ent_pred = official_obs_to_entities_torch(dom, obs_pred)
        return (ent_pred, obs_pred) if return_obs else ent_pred


class PaperAlignedOfficialCEMS55:
    """Paper-Budget Continuous Trajectory CEM Scoring STRICTLY With Official Simulator Rewards!

    Defaults match Fork-JEPA App. B.3 & LeWM App. D (`config/eval/solver/cem.yaml`):
      - `horizon = 5`, `num_samples = 300`, `num_elites = 30`, `init_std = 1.0`,
        `num_iters = 30` on `pusht` and `10` on the other 7 official domains.
      - Scores ALL 8 domains strictly via `official_simulator_reward_s55_torch` (ZERO custom proxy
        even on sparse `{0, 1}` OGBench!).
    """

    def __init__(
        self,
        domain,
        horizon=5,
        num_samples=300,
        num_elites=30,
        num_iters=None,
        momentum=0.25,
        init_std=1.0,
        min_std=0.05,
        gamma=0.99,
        device='cuda',
    ):
        self.domain = str(domain)
        self.act_dim = int(OFFICIAL_SPEC_S54[domain]['act_dim'])
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = int(min(num_elites, num_samples))
        self.num_iters = int(paper_cem_iters_for_domain(domain) if num_iters is None else num_iters)
        self.momentum = float(momentum)
        self.init_std = float(init_std)
        self.min_std = float(min_std)
        self.gamma = float(gamma)
        self.device = torch.device(device)
        self._prev_mu = None
        self._prev_mu_map = {}

    def reset(self):
        self._prev_mu = None
        self._prev_mu_map = {}

    def _score_traj_official(self, x_start, pred_traj, goal_blocks, obs_start=None, pred_obs=None):
        """Exact cumulative official simulator horizon return `sum_{t=0}^{H-1} gamma^t * r_official_t`."""
        h_len = pred_traj.size(-3)
        prev_seq = torch.cat([x_start.unsqueeze(-3), pred_traj[..., :-1, :, :]], dim=-3)
        g_exp = goal_blocks.unsqueeze(-3).expand(*pred_traj.shape[:-2], 2, 9)
        prev_o = (
            torch.cat([obs_start.unsqueeze(-2), pred_obs[..., :-1, :]], dim=-2)
            if (obs_start is not None and pred_obs is not None) else None
        )
        step_r = official_simulator_reward_s55_torch(
            self.domain, prev_seq, pred_traj, g_exp, prev_obs=prev_o, cur_obs=pred_obs,
        )
        disc = torch.tensor([self.gamma ** t for t in range(h_len)], device=pred_traj.device, dtype=pred_traj.dtype)
        return (step_r * disc).sum(dim=-1)

    @torch.no_grad()
    def plan(self, adapter, obs_dict, seed=0):
        rem = max(1, int(obs_dict['max_steps']) - int(obs_dict['step_count']))
        h_eff = min(self.horizon, rem)
        dev = self.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

        adapter.prepare_step(obs_dict, update_memory=True)

        a_hold = torch.as_tensor(hold_still_action(self.domain, obs_dict['official_obs']), device=dev, dtype=torch.float32)
        if self._prev_mu is not None and self._prev_mu.size(0) >= h_eff:
            mu = a_hold[None].expand(h_eff, -1).clone()
            if h_eff > 1:
                mu[:-1] = self._prev_mu[1:h_eff]
        else:
            mu = a_hold[None].expand(h_eff, -1).clone()
        std = torch.full((h_eff, self.act_dim), self.init_std, device=dev)

        x0 = torch.as_tensor(obs_dict['x'], device=dev, dtype=torch.float32)[None].expand(self.num_samples, -1, -1)
        o0 = torch.as_tensor(obs_dict['obs_pad'], device=dev, dtype=torch.float32)[None].expand(self.num_samples, -1)
        g0 = torch.as_tensor(obs_dict['goal_blocks'], device=dev, dtype=torch.float32)[None].expand(self.num_samples, -1, -1)

        best_seq = mu.clone()
        best_score = -1e18

        for it in range(self.num_iters):
            eps = torch.randn((self.num_samples, h_eff, self.act_dim), device=dev, generator=gen)
            seqs = (mu[None] + std[None] * eps).clamp(-1.0, 1.0)
            seqs[0] = mu.clamp(-1.0, 1.0)
            if it == 0 and self.num_samples >= 2:
                seqs[1] = a_hold[None].expand(h_eff, -1)

            pred_traj, pred_obs = adapter.rollout_sequences(obs_dict, seqs, return_obs=True)
            traj_scores = self._score_traj_official(x0, pred_traj, g0, obs_start=o0, pred_obs=pred_obs)

            top_vals, top_idx = torch.topk(traj_scores, k=self.num_elites, dim=0)
            if float(top_vals[0].item()) > best_score:
                best_score = float(top_vals[0].item())
                best_seq = seqs[top_idx[0]].clone()

            elites = seqs[top_idx]
            mu = self.momentum * mu + (1.0 - self.momentum) * elites.mean(dim=0)
            std = (
                self.momentum * std
                + (1.0 - self.momentum) * elites.std(dim=0, unbiased=False).clamp(self.min_std, 1.0)
            ).clamp(self.min_std, 1.0)

        self._prev_mu = best_seq.clone()
        return best_seq[0].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def plan_batch(self, adapter, obs_list, env_ids, seeds):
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

        a_hold = torch.as_tensor(
            np.stack([hold_still_action(self.domain, o['official_obs']) for o in obs_list], axis=0),
            device=dev, dtype=torch.float32,
        )
        mu = a_hold[:, None, :].expand(b_a, h_eff, -1).clone()
        for i, eid in enumerate(env_ids):
            pm = self._prev_mu_map.get(eid)
            if pm is not None and pm.size(0) >= h_eff and h_eff > 1:
                mu[i, :-1] = pm[1:h_eff]
        std = torch.full((b_a, h_eff, self.act_dim), self.init_std, device=dev)

        x0 = torch.as_tensor(np.stack([o['x'] for o in obs_list], axis=0), device=dev, dtype=torch.float32)[:, None].expand(b_a, self.num_samples, -1, -1)
        o0 = torch.as_tensor(np.stack([o['obs_pad'] for o in obs_list], axis=0), device=dev, dtype=torch.float32)[:, None].expand(b_a, self.num_samples, -1)
        g0 = torch.as_tensor(np.stack([o['goal_blocks'] for o in obs_list], axis=0), device=dev, dtype=torch.float32)[:, None].expand(b_a, self.num_samples, -1, -1)

        best_seq = mu.clone()
        best_score = torch.full((b_a,), -1e18, device=dev)
        b_arange = torch.arange(b_a, device=dev)

        for it in range(self.num_iters):
            eps = torch.stack([
                torch.randn((self.num_samples, h_eff, self.act_dim), device=dev, generator=g)
                for g in gens
            ], dim=0)
            seqs = (mu[:, None] + std[:, None] * eps).clamp(-1.0, 1.0)
            seqs[:, 0] = mu.clamp(-1.0, 1.0)
            if it == 0 and self.num_samples >= 2:
                seqs[:, 1] = a_hold[:, None, :].expand(b_a, h_eff, -1)

            pred_traj, pred_obs = adapter.rollout_sequences_batch(obs_list, seqs, return_obs=True)
            traj_scores = self._score_traj_official(x0, pred_traj, g0, obs_start=o0, pred_obs=pred_obs)

            top_vals, top_idx = torch.topk(traj_scores, k=self.num_elites, dim=1)
            improved = top_vals[:, 0] > best_score
            best_score = torch.where(improved, top_vals[:, 0], best_score)
            best_seq = torch.where(improved[:, None, None], seqs[b_arange, top_idx[:, 0]], best_seq)

            elites = seqs[b_arange[:, None], top_idx]
            mu = self.momentum * mu + (1.0 - self.momentum) * elites.mean(dim=1)
            std = (
                self.momentum * std
                + (1.0 - self.momentum) * elites.std(dim=1, unbiased=False).clamp(self.min_std, 1.0)
            ).clamp(self.min_std, 1.0)

        for i, eid in enumerate(env_ids):
            self._prev_mu_map[eid] = best_seq[i].clone()
        return best_seq[:, 0].detach().cpu().numpy().astype(np.float32)


def evaluate_planner_s55(
    domain,
    adapter,
    planner,
    eval_seeds,
    seed_offset=0,
    device='cuda',
    benchmark_latency=True,
    batch_envs=8,
):
    """Evaluate ANY Stage 55 world model strictly on `OfficialEnvS55` with per-episode result tracking."""
    dev = torch.device(device)
    n_tot = len(eval_seeds)
    off_rets = [0.0] * n_tot
    sparse_rets = [0.0] * n_tot
    off_succs = [0.0] * n_tot
    off_fracs = [0.0] * n_tot
    bs1_ms = None

    w_sz = min(int(batch_envs), n_tot)
    envs = [OfficialEnvS55(domain) for _ in range(w_sz)]
    try:
        for lo in range(0, n_tot, w_sz):
            hi = min(n_tot, lo + w_sz)
            m = hi - lo
            wave_ids = [seed_offset + lo + i for i in range(m)]
            obs_cur = [envs[i].reset(seed=int(eval_seeds[lo + i])) for i in range(m)]
            adapter.reset_memory()
            planner.reset()

            if benchmark_latency and bs1_ms is None:
                o0 = obs_cur[0]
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
            for t in range(envs[0].max_steps):
                act_slots = [i for i in range(m) if not done[i]]
                if not act_slots:
                    break
                a_obs = [obs_cur[i] for i in act_slots]
                a_eids = [wave_ids[i] for i in act_slots]
                a_seeds = [20000 + wave_ids[i] * 100 + t for i in act_slots]
                acts = planner.plan_batch(adapter, a_obs, a_eids, a_seeds)
                for k_i, slot_i in enumerate(act_slots):
                    o_n, off_r, term, trunc, inf = envs[slot_i].step(acts[k_i])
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

    return dict(
        domain=domain,
        upstream=OFFICIAL_SPEC_S54[domain]['upstream'],
        eval_seeds=[int(s) for s in eval_seeds],
        n_eval=n_tot,
        per_seed_return=[round(float(v), 5) for v in off_rets],
        per_seed_sparse_return=[round(float(v), 5) for v in sparse_rets],
        per_seed_success=[round(float(v), 4) for v in off_succs],
        per_seed_frac_success=[round(float(v), 4) for v in off_fracs],
        official_return_mean=round(float(np.mean(off_rets)), 4),
        official_return_std=round(float(np.std(off_rets)), 4),
        official_sparse_return_mean=round(float(np.mean(sparse_rets)), 4),
        official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
        official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
        plan_ms_bs1=bs1_ms,
        planner=dict(
            type='PaperAlignedOfficialCEMS55',
            scoring='100% official_simulator_reward_s55_torch across ALL 8 domains (including official sparse {0,1} on OGBench!)',
            horizon=planner.horizon,
            num_samples=planner.num_samples,
            num_elites=planner.num_elites,
            num_iters=planner.num_iters,
            init_std=planner.init_std,
            replan_every_steps=1,
        ),
    )
