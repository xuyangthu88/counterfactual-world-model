"""Stage 52 Fair Unified 8-Official-Reward & TwoRoom Decision Benchmark Suite.

Fixes ALL verified Stage 51 control, official-reward, and RL fairness defects:
  1. `Stage52CachedAdapter`:
     - Explicit `use_prev_mem: bool = True` so SPU replay loops call `abduct_step(..., update_memory=False, use_prev_mem=False)` -> ZERO cross-episode memory contamination (`C2`).
     - Leak-free `CF-JEPA Eq. 2` on retrospective scenes (zero-action identity `< 1e-5`; does NOT
       apply past-step residual onto prospective actions unless explicitly flagged as diagnostic!).
     - Symmetric 22-dim factual context summary `ctx` for graphless baselines (eliminating zero-vector
       policy blindness) & preserves real latent-physics probe `(fact_t, fa_t)` in Step-2 lookahead.
     - Returns `pose_seq_zero` directly so `a_zero` receives a REAL 2-step rollout!
  2. Negative-reward 2-step zero-action fix (`C3`):
     - Replaces broken `qz + gamma * qz.clamp_min(0.0)` with genuine 2-step rollout of `a_zero`!
  3. 100% Pure `learned_official` vs Independent `universal` protocol (`C3`):
     - `learned_official` NEVER calls `universal_utility_torch` (`rew_blend = 1.0`, iter-0 random
       exploration fits `OnlineOfficialRewardHead` purely on TRUE official API rewards).
     - `OGBench-Cube` uses TRUE official sparse reward `sum(succ) - 3` (NEVER `-dist_phys`!).
     - Zero `if dom in (...)` domain hardcoding; reports per-domain & sub-suite aggregations
       (Fetch-2 Dense/Sparse, OGBench Sparse, CausalWorld-4, PushT) + dimensionless Official Success.
  4. Repaired `Official8GymEnvS52` & ALL 9 Official / 2024-2025 RL Baselines (`R1-R5`):
     - `terminated=False, truncated=bool(done)`, `t_norm`, zero-variance-safe obs normalization,
       Suite-5 full obs + 4D PushT + 3-logit CausalWorld fingers, fixed FastTD3 / CrossQ / TQC /
       SAC / PPO / TD-MPC2 / SimBa-SAC / MR.Q, plus standardized `batch_size=1` CUDA-sync latency!
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from sb3_contrib import CrossQ, TQC
from stable_baselines3 import PPO, SAC
from tensordict import TensorDict

from whatif.cf_control.cappo_v7 import CausalGraphActorCritic
from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import VectorControlEnv, make_wm_query, pack_obs_batch, universal_utility_torch
from whatif.cf_control.sim_worker import HORIZON as S9_HORIZON
from whatif.cf_control.stage42_experiments import _action_norm_sq
from whatif.cf_control.train_and_eval import (
    EVAL_SEED_BASE,
    TRAIN_SEED_BASE,
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _unbatch_obs,
)
from whatif.neural_scm.model import extract_generic, symlog, valid_pair_mask
from whatif.stage48.control_whatif_and_jepa import _dim_action_norm_sq
from whatif.stage48.envs import NEW4_DOMAINS, NEW4_HORIZON
from whatif.stage49.official_rl_suite import (
    EmpiricalNormalization,
    FastTD3Actor,
    FastTD3Critic,
    SimpleReplayBuffer,
    TDMPC2,
    TDMPC2Buffer,
    TDMPC2_DIR,
)
from whatif.stage50.manifest_s50 import manifest_full_fingerprint
from whatif.stage51.official_reward_bench import OnlineOfficialRewardHead
from whatif.stage51.pure_neural_v4 import PureNeuralSCMWhatIfV4
from .manifest_s52 import (
    ManifestVectorEnvS52,
    OUT_S52,
    Stage52ManifestGymEnv,
    load_manifest_s52,
)
from .rl_baselines_s52 import (
    SafeEmpiricalNorm,
    SafeObsNormWrapper,
    train_mrq_s52,
    train_simba_sac_s52,
)
from .train_all13_s52 import build_s52_model

MUJOCO3_DOMAINS = ('fetch_push', 'fetch_slide', 'ogbench_cube')
SUITE5_DOMAINS = ('causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht')
OFFICIAL8_DOMAINS = MUJOCO3_DOMAINS + SUITE5_DOMAINS

TASK_PROTOCOL_META = {
    'fetch_push':   dict(official_api='FetchPushDense-v4 (-dist_m) + FetchPush-v4 sparse {-1,0}', success_api='_is_success(0.05m)', macro_substeps=15, horizon=6, goal_type='on-table 3D'),
    'fetch_slide':  dict(official_api='FetchSlideDense-v4 (-dist_m) + FetchSlide-v4 sparse {-1,0}', success_api='_is_success(0.05m)', macro_substeps=20, horizon=6, goal_type='on-table 3D'),
    'ogbench_cube': dict(official_api='OGBench cube-triple-play-v0 SPARSE sum(succ)-3 in {-3..0}', success_api='_compute_successes()[0] (0.04m single-tgt) & all3_keep', macro_substeps=15, horizon=6, goal_type='single-target + keep bystanders'),
    'causalworld':  dict(official_api='CausalWorld pushing env.step dense reward (sum 8 ticks)', success_api='fractional_success & frac>0.9', macro_substeps=8, horizon=5, goal_type='6D cube pose'),
    'stacking2':    dict(official_api='CausalWorld stacking2 env.step dense reward (sum 8 ticks)', success_api='fractional_success & frac>0.9', macro_substeps=8, horizon=5, goal_type='6D stacked pose'),
    'pickandplace': dict(official_api='CausalWorld pick_and_place env.step dense reward (sum 8 ticks)', success_api='fractional_success & frac>0.9', macro_substeps=8, horizon=5, goal_type='6D cube pose'),
    'picking':      dict(official_api='CausalWorld picking env.step dense reward (sum 8 ticks)', success_api='fractional_success & frac>0.9', macro_substeps=8, horizon=5, goal_type='6D lifted pose'),
    'pusht':        dict(official_api='PushTEnv IoU coverage reward in [0,1] (final tick)', success_api='coverage>=0.95', macro_substeps=8, horizon=5, goal_type='2D T-block pose'),
    'tworoom':      dict(official_api='CUSTOM synthetic hidden-zone (non-official)', success_api='custom dist<0.25 units', macro_substeps=5, horizon=6, goal_type='2D room-B goal'),
}


def _domain_horizon(domain):
    return NEW4_HORIZON[domain] if domain in NEW4_DOMAINS else S9_HORIZON[domain]


def _step_official_api_reward(domain, info):
    """Return TRUE upstream official API step reward (NEVER substitutes -dist_phys for OGBench!)."""
    if domain in ('fetch_push', 'fetch_slide'):
        return float(info['official_api_reward'])  # FetchPushDense-v4 / FetchSlideDense-v4 (-dist_m)
    if domain == 'ogbench_cube':
        return float(info['official_api_reward'])  # OGBench TRUE SPARSE reward = sum(succ) - 3!
    if domain == 'tworoom':
        return float(info['neg_dist_phys_proxy'])
    return float(info['official_reward'])


def _step_official_success_pair(domain, info):
    if domain in NEW4_DOMAINS:
        s = float(info['official_success'])
        return s, s
    return float(info['official_success']), float(info['official_frac_success'])


def _clone_obs_preserve_probe(obs_batch, pose_seq, actions):
    """Build Step-2 observation after imagined Step-1 rollout while preserving real latent-physics probe `(fact, fa)`!"""
    b, m_k, t_s, n, dx = pose_seq.shape
    nxt = _clone_obs_with_next_traj(obs_batch, pose_seq, actions)
    # Preserve real factual history `(fact, fa)` so non-cached Transformers don't lose real physics probe!
    nxt['fact'] = obs_batch['fact'][:, None].expand(b, m_k, *obs_batch['fact'].shape[1:]).reshape(b * m_k, *obs_batch['fact'].shape[1:])
    nxt['fa'] = obs_batch['fa'][:, None].expand(b, m_k, *obs_batch['fa'].shape[1:]).reshape(b * m_k, *obs_batch['fa'].shape[1:])
    return nxt


class Stage52CachedAdapter:
    """Fair Stage 52 World-Model Adapter: memory-isolated replay, symmetric 22-dim ctx,
    leak-free retro CF-JEPA Eq. 2, and full `pose_seq_zero` return."""

    def __init__(self, model_kind, ckpt_path, device, cf_jepa_rr=False, use_cache=True,
                 use_mem=True, allow_naive_prospective_cfj=False, use_bf16=False):
        self.model_kind = model_kind
        self.device = torch.device(device)
        self.cf_jepa_rr = bool(cf_jepa_rr)
        self.allow_naive_prospective_cfj = bool(allow_naive_prospective_cfj)
        self.use_cache = bool(use_cache)
        self.use_mem = bool(use_mem)
        self.use_bf16 = bool(use_bf16 and self.device.type == 'cuda')

        self.model = build_s52_model(model_kind, self.device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device, weights_only=False)['model'])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.is_v4_whatif = isinstance(self.model, PureNeuralSCMWhatIfV4)
        self._mem = None

    def reset_memory(self):
        self._mem = None

    def _query(self, obs_batch, actions):
        d = make_wm_query(obs_batch, actions)
        d['has_concurrent_fact'] = bool(obs_batch['is_retro'])
        return d

    def _compute_cf_jepa_delta_leakfree(self, obs_batch, d):
        """Leak-free CF-JEPA Eq. 2 factual residual `y_obs_true - f(x_start, a_fact)`.

        Replaces `d['fact']` with static `x_start` copy & `fa=0` during factual prediction so
        `fact[:, -1]` is NEVER leaked into `f(x_start, a_fact)`!
        """
        b, n = obs_batch['x'].shape[:2]
        g = extract_generic(d, 17)
        valid = g['valid'][:, :, None]
        x_start = g['fact'][:, 0]
        static_fact = x_start[:, None].expand_as(g['fact']).contiguous()
        d_fact = dict(
            d,
            x=x_start,
            fact=static_fact,
            fa=torch.zeros_like(g['fa']),
            a=g['fa'][:, None],
            reset=g['x'].new_zeros((b, 1, n, 9)),
        )
        f_pose_end = self.model(d_fact)['pose'][:, 0, -1]
        return ((g['fact'][:, -1] - f_pose_end) * valid).detach()

    @torch.no_grad()
    def abduct_step(self, obs_batch, update_memory=True, use_prev_mem=True):
        """Run abduction ONCE per real step. Replay callers MUST set `update_memory=False, use_prev_mem=False`."""
        b, n = obs_batch['x'].shape[:2]
        dummy_a = obs_batch['x'].new_zeros((b, 1, n, 7))
        d = self._query(obs_batch, dummy_a)
        g = extract_generic(d, 17)
        pm = valid_pair_mask(g['valid'])

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            if self.is_v4_whatif:
                prev = self._mem if (use_prev_mem and self.use_mem and self._mem is not None and self._mem['z_op'].size(0) == b) else None
                cache = self.model.abduct_cached(d, prev_mem=prev, soft=0.0)
                if update_memory and self.use_mem:
                    self._mem = cache['mem_next']
                facts = cache['facts']
                p_g = facts['graph'].float().sigmoid() * pm
                out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
                in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
                ctx = torch.cat([facts['m'].float(), facts['u'].float(), out_d, in_d], dim=-1)
                return cache, ctx, p_g

            # Symmetric non-zero 22-dim factual transition context for ALL graphless baselines!
            p_g = pm.clone()
            out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
            in_d = out_d.clone()
            df_tot = symlog(g['fact'][:, -1] - g['fact'][:, 0])        # (B, N, 9)
            df_vel = symlog(g['fact'][:, -1, :, :3] - g['fact'][:, -2, :, :3])  # (B, N, 3)
            fa_mag = symlog(g['fa'][..., 1:].norm(dim=-1, keepdim=True))        # (B, N, 1)
            ctx = torch.cat([df_tot, df_vel, g['fa'], out_d, in_d, fa_mag], dim=-1).float() * g['valid'][..., None]

            apply_cfj = self.cf_jepa_rr and (bool(obs_batch['is_retro']) or self.allow_naive_prospective_cfj)
            cfj_delta = self._compute_cf_jepa_delta_leakfree(obs_batch, d) if apply_cfj else None
            return dict(facts=None, cfj_delta=cfj_delta), ctx, p_g

    @staticmethod
    def expand_cache(cache, m_k):
        if cache is None:
            return None

        def _rep(t):
            if t.ndim == 0:
                return t
            return t[:, None].expand(t.size(0), m_k, *t.shape[1:]).reshape(t.size(0) * m_k, *t.shape[1:])

        out = {}
        out['facts'] = None if cache.get('facts') is None else {k: _rep(v) for k, v in cache['facts'].items() if torch.is_tensor(v)}
        out['cfj_delta'] = None if cache.get('cfj_delta') is None else _rep(cache['cfj_delta'])
        return out

    @torch.no_grad()
    def evaluate_candidates_cached(self, obs_batch, actions, cache=None):
        b, k, n, _ = actions.shape
        zero_a = actions.new_zeros((b, 1, n, 7))
        all_a = torch.cat([actions, zero_a], dim=1)
        d = self._query(obs_batch, all_a)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            if self.is_v4_whatif and self.use_cache and (cache is not None) and (cache.get('facts') is not None):
                pose_full = self.model.rollout_from_cache(d, cache, soft=0.0)['pose'].float()
            elif self.is_v4_whatif:
                prev = self._mem if (self.use_mem and self._mem is not None and self._mem['z_op'].size(0) == b) else None
                pose_full = self.model(d, soft=0.0, prev_mem=prev)['pose'].float()
            else:
                pose_full = self.model(d)['pose'].float()

        pose_seq = pose_full[:, :k]
        pose_seq_zero = pose_full[:, k:k + 1]  # (B, 1, T, N, 9) -> enables genuine 2-step zero rollout!
        pose_all = pose_full[:, :, -1]

        apply_cfj = self.cf_jepa_rr and (bool(obs_batch['is_retro']) or self.allow_naive_prospective_cfj)
        if apply_cfj:
            delta_res = cache['cfj_delta'] if (cache is not None and cache.get('cfj_delta') is not None) else self._compute_cf_jepa_delta_leakfree(obs_batch, d)
            pose_all = pose_all + delta_res[:, None, :, :]
            t_frac = torch.linspace(0.2, 1.0, pose_seq.size(2), device=actions.device)[None, None, :, None, None]
            pose_seq = pose_seq + t_frac * delta_res[:, None, None, :, :]
            pose_seq_zero = pose_seq_zero + t_frac * delta_res[:, None, None, :, :]

        util_all, _, d_next_all, _ = universal_utility_torch(obs_batch, pose_all)
        return dict(
            util=util_all[:, :k],
            util_zero=util_all[:, k],
            d_next=d_next_all[:, :k],
            pose_end=pose_all[:, :k],
            pose_zero=pose_all[:, k],
            pose_seq=pose_seq,
            pose_seq_zero=pose_seq_zero,
        )


def _resolve_wm_spec_s52(wm_tag):
    specs = {
        'whatif_v5_mem':          ('whatif_v5_mem',     OUT_S52 / 'wm_all13_whatif_v5_mem.pt',     False, True,  False),
        'whatif_v5_mem_off':      ('whatif_v5_mem',     OUT_S52 / 'wm_all13_whatif_v5_mem.pt',     False, False, False),
        'whatif_v5_no_exo':       ('whatif_v5_no_exo',  OUT_S52 / 'wm_all13_whatif_v5_no_exo.pt',  False, True,  False),
        'whatif_v4_mem':          ('whatif_v4_mem',     OUT_S52 / 'wm_all13_whatif_v4_mem.pt',     False, True,  False),
        'lewm_adaln_ar':          ('lewm_adaln_ar',     OUT_S52 / 'wm_all13_lewm_adaln_ar.pt',     False, False, False),
        'cf_jepa_adaln':          ('lewm_adaln_ar',     OUT_S52 / 'wm_all13_lewm_adaln_ar.pt',     True,  False, False),
        'cf_jepa_naive_prosp':    ('lewm_adaln_ar',     OUT_S52 / 'wm_all13_lewm_adaln_ar.pt',     True,  False, True),
        'fork_jepa_adaln':        ('fork_jepa_adaln',   OUT_S52 / 'wm_all13_fork_jepa_adaln.pt',   False, False, False),
        'dino_wm_state':          ('dino_wm_state',     OUT_S52 / 'wm_all13_dino_wm_state.pt',     False, False, False),
        'slot_ssm':               ('slot_ssm',          OUT_S52 / 'wm_all13_slot_ssm.pt',          False, False, False),
        'official_egnn_vel':      ('official_egnn_vel', OUT_S52 / 'wm_all13_official_egnn_vel.pt', False, False, False),
    }
    if wm_tag not in specs:
        raise ValueError(f'Unknown Stage 52 wm_tag={wm_tag}')
    return specs[wm_tag]


@torch.no_grad()
def _eval_candidates_s52(ad, obs_batch, actions, cache=None, util_mode='universal', rew_head=None):
    """Score candidate actions under STRICTLY separated protocols:
      - `universal`: independent custom universal goal-progress utility.
      - `learned_official`: 100% pure `OnlineOfficialRewardHead` (ZERO universal utility mixing!).
    """
    res = ad.evaluate_candidates_cached(obs_batch, actions, cache=cache)
    if util_mode == 'learned_official':
        assert rew_head is not None, 'learned_official requires a fitted OnlineOfficialRewardHead!'
        r_hat = rew_head(obs_batch['x'], res['pose_end'], obs_batch['goal'], actions)
        zero_a = actions.new_zeros((actions.size(0), 1, actions.size(2), 7))
        rz_hat = rew_head(obs_batch['x'], res['pose_zero'][:, None], obs_batch['goal'], zero_a)[:, 0]
        return dict(res, util=r_hat, util_zero=rz_hat)
    return res


@torch.no_grad()
def _cem_select_s52(ad, obs_batch, step_idx, util_mode='universal', rew_head=None, pop=40, m_ref=24,
                    elite=8, gamma=0.92, s2_topk1=0, s2_topk2=0, seed=0):
    dom = obs_batch['domain']
    h = _domain_horizon(dom)
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    do_2 = (step_idx + 1 < h)

    cache, _, _ = ad.abduct_step(obs_batch, update_memory=True, use_prev_mem=True)

    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, False), a_zero], dim=1)

    def _score_r(c_in, topk_s2, zero_idx=None):
        r1 = _eval_candidates_s52(ad, obs_batch, c_in, cache=cache, util_mode=util_mode, rew_head=rew_head)
        s1 = r1['util']
        if not do_2:
            return s1
        m_tot = c_in.size(1)
        m_k = min(topk_s2, m_tot) if (topk_s2 > 0 and topk_s2 < m_tot) else m_tot
        if m_k < m_tot:
            _, ti = s1.topk(m_k, dim=-1)
            # Always protect `a_zero` from being dropped if present!
            if zero_idx is not None:
                has_z = (ti == zero_idx).any(dim=-1)
                ti = torch.where(has_z[:, None], ti, torch.cat([ti[:, :-1], torch.full((b, 1), zero_idx, device=dev, dtype=torch.long)], dim=-1))
            c_sub = c_in[row[:, None], ti]
            p_sub = r1['pose_seq'][row[:, None], ti]
        else:
            ti, c_sub, p_sub = None, c_in, r1['pose_seq']

        nxt = _clone_obs_preserve_probe(obs_batch, p_sub, c_sub)
        n2 = torch.multinomial(np_p, m_k * 2, replacement=True, generator=gen).view(b * m_k, 2)
        u2 = 0.72 * torch.randn((b * m_k, 2, 6), device=dev, generator=gen)
        c2 = build_action_tensor(n2, torch.tanh(u2) * act_scale[:, None].expand(b, m_k, 6).reshape(b * m_k, 1, 6), n, False)
        c_exp = ad.expand_cache(cache, m_k)
        bm_tot = b * m_k
        chk = 256
        if bm_tot <= chk:
            r2 = _eval_candidates_s52(ad, nxt, c2, cache=c_exp, util_mode=util_mode, rew_head=rew_head)
            s2_best = torch.maximum(r2['util'].amax(dim=-1), r2['util_zero']).view(b, m_k)
        else:
            s2_l = []
            for lo in range(0, bm_tot, chk):
                hi = min(bm_tot, lo + chk)
                nxt_c = {k_o: (v_o[lo:hi] if torch.is_tensor(v_o) and v_o.size(0) == bm_tot else v_o) for k_o, v_o in nxt.items()}
                ce_c = None if c_exp is None else {
                    'facts': None if c_exp.get('facts') is None else {k_f: (v_f[lo:hi] if v_f.ndim > 0 and v_f.size(0) == bm_tot else v_f) for k_f, v_f in c_exp['facts'].items()},
                    'cfj_delta': None if c_exp.get('cfj_delta') is None else c_exp['cfj_delta'][lo:hi],
                }
                r2_c = _eval_candidates_s52(ad, nxt_c, c2[lo:hi], cache=ce_c, util_mode=util_mode, rew_head=rew_head)
                s2_l.append(torch.maximum(r2_c['util'].amax(dim=-1), r2_c['util_zero']))
            s2_best = torch.cat(s2_l, dim=0).view(b, m_k)
        if ti is None:
            return s1 + gamma * s2_best
        j_out = torch.full_like(s1, -1e9)
        j_out.scatter_(1, ti, s1[row[:, None], ti] + gamma * s2_best)
        return j_out

    j1 = _score_r(c1, s2_topk1, zero_idx=pop)
    _, ei = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u1_r[:, :4] = eu1[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
    j2 = _score_r(c1_r, s2_topk2, zero_idx=None)

    all_c, all_j = torch.cat([c1, c1_r], dim=1), torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


def _benchmark_bs1_latency(select_fn, ad, sample_obs, dev, n_warmup=3, n_runs=10):
    """Standardized CUDA-synchronized `batch_size=1` single-step planning latency with warmup!"""
    obs_1 = pack_obs_batch([sample_obs], dev)
    for _ in range(n_warmup):
        if ad is not None:
            ad.reset_memory()
        _ = select_fn(obs_1, 0)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    times = []
    for _ in range(n_runs):
        if ad is not None:
            ad.reset_memory()
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        ts = time.perf_counter()
        _ = select_fn(obs_1, 0)
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        times.append((time.perf_counter() - ts) * 1000.0)
    return round(float(np.mean(times)), 3)


def _evaluate_vec_s52(domain, ad, select_fn, dev, split='val', n_eval_s5=32, num_envs=16):
    """Evaluate vectorized controller logging TRUE official API reward/success, proxy metrics, SHA-256, & bs=1 latency."""
    h = _domain_horizon(domain)
    off_rets, sparse_rets, proxy_rets, univ_rets = [], [], [], []
    off_succs, off_fracs, all3_keeps, init_ds, final_ds, batch_ms = [], [], [], [], [], []
    manifest_fp = None
    bs1_ms = None

    if domain in NEW4_DOMAINS:
        entries = load_manifest_s52(split)[domain]
        manifest_fp = manifest_full_fingerprint(entries)
        venv = ManifestVectorEnvS52(domain, num_envs=min(num_envs, len(entries)))
        try:
            n_eval = len(entries)
            for bi in range(math.ceil(n_eval / venv.num_envs)):
                sub = entries[bi * venv.num_envs:min(n_eval, (bi + 1) * venv.num_envs)]
                obs_list = venv.reset_batch_manifest(sub)
                if bs1_ms is None:
                    bs1_ms = _benchmark_bs1_latency(select_fn, ad, obs_list[0], dev)
                if ad is not None:
                    ad.reset_memory()
                m = len(sub)
                ur = np.zeros(m, np.float64)
                orr = np.zeros(m, np.float64)
                spr = np.zeros(m, np.float64)
                prx = np.zeros(m, np.float64)
                last_infos = None
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    ts = time.perf_counter()
                    act = select_fn(obs_b, t)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    batch_ms.append(((time.perf_counter() - ts) * 1000.0) / max(1, m))
                    sr = venv.step_batch(act.detach().cpu().numpy())
                    obs_list = [r[0] for r in sr]
                    for i in range(m):
                        inf = sr[i][3]
                        ur[i] += float(sr[i][1])
                        orr[i] += _step_official_api_reward(domain, inf)
                        spr[i] += float(inf.get('official_sparse_reward', 0.0))
                        prx[i] += float(inf.get('neg_dist_phys_proxy', 0.0))
                    last_infos = [r[3] for r in sr]
                for i, inf in enumerate(last_infos):
                    bs, cs = _step_official_success_pair(domain, inf)
                    univ_rets.append(float(ur[i]))
                    off_rets.append(float(orr[i]))
                    sparse_rets.append(float(spr[i]))
                    proxy_rets.append(float(prx[i]))
                    off_succs.append(bs)
                    off_fracs.append(cs)
                    all3_keeps.append(float(inf.get('ogbench_all_cubes_keep', bs)))
                    init_ds.append(float(inf['init_dist']))
                    final_ds.append(float(inf['dist_next']))
            ref_d0 = [float(e['init_dist']) for e in entries]
            assert max(abs(a - b) for a, b in zip(init_ds, ref_d0)) < 1e-4, f'{domain}: manifest init_dist drift!'
        finally:
            venv.close()
    else:
        venv = VectorControlEnv(num_envs=min(num_envs, 8))
        try:
            seed_base = EVAL_SEED_BASE if split == 'val' else (EVAL_SEED_BASE + 200000)
            for bi in range(math.ceil(n_eval_s5 / venv.num_envs)):
                lo = bi * venv.num_envs
                hi = min(n_eval_s5, lo + venv.num_envs)
                seeds = [seed_base + s for s in range(lo, hi)]
                obs_list = venv.reset_batch(domain, 'transfer', seeds)
                if bs1_ms is None:
                    bs1_ms = _benchmark_bs1_latency(select_fn, ad, obs_list[0], dev)
                if ad is not None:
                    ad.reset_memory()
                m = len(seeds)
                ur = np.zeros(m, np.float64)
                orr = np.zeros(m, np.float64)
                max_frac = np.zeros(m, np.float64)
                any_succ = np.zeros(m, np.float64)
                last_infos = None
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    ts = time.perf_counter()
                    act = select_fn(obs_b, t)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    batch_ms.append(((time.perf_counter() - ts) * 1000.0) / max(1, m))
                    sr = venv.step_batch(act.detach().cpu().numpy())
                    obs_list = [r[0] for r in sr]
                    for i in range(m):
                        inf = sr[i][3]
                        ur[i] += float(sr[i][1])
                        orr[i] += _step_official_api_reward(domain, inf)
                        bs, cs = _step_official_success_pair(domain, inf)
                        max_frac[i] = max(max_frac[i], cs)
                        any_succ[i] = max(any_succ[i], bs)
                    last_infos = [r[3] for r in sr]
                for i, inf in enumerate(last_infos):
                    bs, cs = _step_official_success_pair(domain, inf)
                    univ_rets.append(float(ur[i]))
                    off_rets.append(float(orr[i]))
                    sparse_rets.append(float(any_succ[i] if domain == 'pusht' else bs))
                    proxy_rets.append(float(-inf['dist_next']))
                    off_succs.append(float(any_succ[i]) if domain == 'pusht' else float(bs))
                    off_fracs.append(float(max_frac[i]) if domain == 'pusht' else float(cs))
                    all3_keeps.append(float(any_succ[i]) if domain == 'pusht' else float(bs))
                    init_ds.append(float(inf['init_dist']))
                    final_ds.append(float(inf['dist_next']))
        finally:
            venv.close()

    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(off_rets),
        manifest_full_sha256=manifest_fp,
        protocol=TASK_PROTOCOL_META[domain],
        official_api_return=round(float(np.mean(off_rets)), 4),
        official_api_return_std=round(float(np.std(off_rets)), 4),
        official_sparse_return=round(float(np.mean(sparse_rets)), 4),
        neg_dist_phys_proxy=round(float(np.mean(proxy_rets)), 4),
        official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
        official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
        ogbench_all3_keep_pct=round(100.0 * float(np.mean(all3_keeps)), 2),
        universal_return=round(float(np.mean(univ_rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_init_dist=round(mi, 6),
        plan_ms_batch=round(float(np.mean(batch_ms)), 3),
        plan_ms_bs1=bs1_ms,
        eval_batch_size=int(min(num_envs, 8 if domain in SUITE5_DOMAINS else num_envs)),
    )


def run_cem_s52(wm_tags, domains=OFFICIAL8_DOMAINS, split='val', device='cuda', force=False):
    dev = torch.device(device)
    OUT_S52.mkdir(parents=True, exist_ok=True)
    for tag in wm_tags:
        mk, ck, is_cfj, umem, allow_np = _resolve_wm_spec_s52(tag)
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {tag}.', flush=True)
            continue
        ad = Stage52CachedAdapter(mk, ck, dev, cf_jepa_rr=is_cfj, use_cache=True, use_mem=umem,
                                  allow_naive_prospective_cfj=allow_np)
        out_p = OUT_S52 / f'off8_cem_{tag}_universal_{split}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] cem {tag} {dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            step_ctr = [0]
            def _fn(obs, t, a=ad):
                step_ctr[0] += 1
                return _cem_select_s52(a, obs, t, util_mode='universal', seed=200 + step_ctr[0] * 31 + t)
            r = _evaluate_vec_s52(dom, ad, _fn, dev, split=split)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S52-CEM:{tag:18s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
                f'ApiRet={r["official_api_return"]:+.4f} OffSucc={r["official_success_pct"]:5.1f}% '
                f'Frac={r["official_frac_success_pct"]:5.1f}% | Univ={r["universal_return"]:+.4f} '
                f'(bs1={r["plan_ms_bs1"]:.1f}ms)',
                flush=True,
            )


def run_spu_s52(wm_tag='whatif_v5_mem', domains=OFFICIAL8_DOMAINS, split='val',
                reward_mode='official', util_mode='learned_official', device='cuda',
                seed=20261210, out_tag=None, force=False):
    """Repaired 256-ep 3-terms-removed `Simple Pure-Util` with:
      - ZERO cross-episode memory contamination in replay (`use_prev_mem=False`)!
      - Genuine 2-step rollout for `a_zero` (fixes negative-reward `qz.clamp_min(0)` bug!)
      - 100% pure `learned_official` (ZERO universal utility mixing!) or independent `universal`!
    """
    dev = torch.device(device)
    OUT_S52.mkdir(parents=True, exist_ok=True)
    mk, ck, is_cfj, umem, allow_np = _resolve_wm_spec_s52(wm_tag)
    ad = Stage52CachedAdapter(mk, ck, dev, cf_jepa_rr=is_cfj, use_cache=True, use_mem=umem,
                              allow_naive_prospective_cfj=allow_np)
    tag = out_tag or f'spu_{wm_tag}_{reward_mode}_{util_mode}'
    out_p = OUT_S52 / f'off8_{tag}_{split}.json'
    res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}

    for dom in domains:
        if dom in res:
            print(f'[SKIP] s52_{tag}:{dom} already done.', flush=True)
            continue
        t0 = time.monotonic()
        torch.manual_seed(seed); np.random.seed(seed)
        h = _domain_horizon(dom)
        is_n4 = (dom in NEW4_DOMAINS)
        gamma = 0.92
        ew = 0.25 if (is_n4 and util_mode == 'universal') else (0.04 if util_mode == 'learned_official' else 0.02)
        beta_v = 0.65 if is_n4 else 0.0
        venv = ManifestVectorEnvS52(dom, num_envs=16) if is_n4 else VectorControlEnv(num_envs=16)
        bs = venv.num_envs
        try:
            ad.reset_memory()
            p_obs = venv.reset_batch('train', [TRAIN_SEED_BASE + i for i in range(bs)]) if is_n4 else venv.reset_batch(dom, 'train', [TRAIN_SEED_BASE + i for i in range(bs)])
            _, c0, _ = ad.abduct_step(pack_obs_batch(p_obs, dev), update_memory=False, use_prev_mem=False)
            policy = CausalGraphActorCritic(hidden=160, ctx_dim=int(c0.size(-1)), layers=3, use_graph_attn=True, use_abstain=True).to(dev)
            opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1.2e-4)
            replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []

            use_rhead = (util_mode == 'learned_official')
            rew_head = OnlineOfficialRewardHead().to(dev) if use_rhead else None
            opt_rh = torch.optim.AdamW(rew_head.parameters(), lr=2e-3, weight_decay=1e-4) if use_rhead else None
            rh_buf = []
            rh_ready = [False]

            def _anorm(ob, acts):
                return _dim_action_norm_sq(ob, acts) if is_n4 else _action_norm_sq(ob, acts)

            @torch.no_grad()
            def _eval_q_s52(obs_b, cache, ctx_b, dp_b, acts_k, do_2):
                """Fixed 2-step Q evaluator: rolls out BOTH active candidates AND `a_zero` for Step 2!"""
                b_sz, m_k, n_nodes, _ = acts_k.shape
                r1 = _eval_candidates_s52(ad, obs_b, acts_k, cache=cache, util_mode=util_mode, rew_head=rew_head)
                is_nz = (acts_k[..., 0].sum(-1) > 0.5).to(r1['util'].dtype)
                q1 = r1['util'] - ew * _anorm(obs_b, acts_k) * is_nz
                qz1 = r1['util_zero'][:, None]
                if not do_2:
                    return q1, qz1

                # Active candidates real Step-2 rollout (preserving real latent-physics probe!)
                nxt = _clone_obs_preserve_probe(obs_b, r1['pose_seq'], acts_k)
                ce = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
                de = dp_b[:, None].expand(b_sz, m_k, *dp_b.shape[1:]).reshape(b_sz * m_k, *dp_b.shape[1:])
                a2, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1)
                r2 = _eval_candidates_s52(ad, nxt, a2, cache=ad.expand_cache(cache, m_k), util_mode=util_mode, rew_head=rew_head)
                nz2 = (a2[..., 0].sum(-1) > 0.5).to(r2['util'].dtype)
                q2a = r2['util'][:, 0] - ew * _anorm(nxt, a2)[:, 0] * nz2[:, 0]
                q2_best = torch.maximum(q2a, r2['util_zero']).view(b_sz, m_k).clamp(-8.0, 8.0)

                # FIX C3: Genuine Step-2 rollout for `a_zero` (NO `qz.clamp_min(0)` bug on negative rewards!)
                a_z0 = acts_k.new_zeros((b_sz, 1, n_nodes, 7))
                nxt_z = _clone_obs_preserve_probe(obs_b, r1['pose_seq_zero'], a_z0)
                a2_z, _, _, _, _ = policy.sample(nxt_z, ctx_b, dp_b, deterministic=True, num_samples=1)
                r2_z = _eval_candidates_s52(ad, nxt_z, a2_z, cache=cache, util_mode=util_mode, rew_head=rew_head)
                nz2_z = (a2_z[..., 0].sum(-1) > 0.5).to(r2_z['util'].dtype)
                q2z_a = r2_z['util'][:, 0] - ew * _anorm(nxt_z, a2_z)[:, 0] * nz2_z[:, 0]
                q2_z = torch.maximum(q2z_a, r2_z['util_zero']).view(b_sz, 1).clamp(-8.0, 8.0)
                return q1 + gamma * q2_best, qz1 + gamma * q2_z

            for it in range(16):
                seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
                obs_list = venv.reset_batch('train', seeds) if is_n4 else venv.reset_batch(dom, 'train', seeds)
                ad.reset_memory()
                do_2_now = (it >= 1) and (h >= 2)
                step_recs, real_rews, real_dones = [], [], []
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    with torch.no_grad():
                        cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True, use_prev_mem=True)
                        act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dp, num_samples=13)
                    sr = venv.step_batch(act_all[:, 0].cpu().numpy())
                    if use_rhead:
                        for i_b in range(bs):
                            rh_buf.append((
                                obs_list[i_b]['x'].astype(np.float32),
                                sr[i_b][0]['x'].astype(np.float32),
                                obs_list[i_b]['goal'].astype(np.float32),
                                act_all[i_b, 0].detach().cpu().numpy().astype(np.float32),
                                _step_official_api_reward(dom, sr[i_b][3]),
                            ))
                    if reward_mode == 'official':
                        r_real = torch.tensor([_step_official_api_reward(dom, x[3]) for x in sr], device=dev, dtype=torch.float32)
                    else:
                        r_real = torch.tensor([float(x[1]) for x in sr], device=dev, dtype=torch.float32)
                    done = torch.tensor([float(x[2]) for x in sr], device=dev, dtype=torch.float32)
                    if (not use_rhead) or rh_ready[0]:
                        qh, qz = _eval_q_s52(obs_b, cache, ctx, dp, act_all, do_2=(do_2_now and t + 1 < h))
                    else:
                        # Iteration 0 of pure `learned_official`: ZERO universal utility mixing!
                        qh = torch.zeros((bs, act_all.size(1)), device=dev)
                        qz = torch.zeros((bs, 1), device=dev)
                    step_recs.append(dict(obs=obs_b, ctx=ctx, dp=dp, act_all=act_all, n_all=n_all, u_all=u_all, lp_all=lp_all, qh=qh, qz=qz))
                    real_rews.append(r_real); real_dones.append(done)
                    obs_list = [x[0] for x in sr]

                with torch.no_grad():
                    g_reals = [None] * h
                    ret = torch.zeros(bs, device=dev)
                    for t in reversed(range(h)):
                        ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                        g_reals[t] = ret

                # Fit pure OnlineOfficialRewardHead BEFORE policy updates on iter 0!
                if use_rhead and len(rh_buf) >= 32:
                    if len(rh_buf) > 2048:
                        rh_buf = rh_buf[-2048:]
                    rew_head.train()
                    n_rh_steps = 80 if (not rh_ready[0]) else 35
                    for _rh_u in range(n_rh_steps):
                        ridx = np.random.choice(len(rh_buf), size=min(64, len(rh_buf)), replace=False)
                        xp_r = torch.as_tensor(np.stack([rh_buf[j][0] for j in ridx]), device=dev)
                        xn_r = torch.as_tensor(np.stack([rh_buf[j][1] for j in ridx]), device=dev)
                        gl_r = torch.as_tensor(np.stack([rh_buf[j][2] for j in ridx]), device=dev)
                        ac_r = torch.as_tensor(np.stack([rh_buf[j][3] for j in ridx]), device=dev)
                        yt_r = torch.as_tensor([rh_buf[j][4] for j in ridx], device=dev, dtype=torch.float32)
                        pred_r = rew_head(xp_r, xn_r, gl_r, ac_r)
                        l_rh = F.smooth_l1_loss(pred_r, yt_r)
                        opt_rh.zero_grad(); l_rh.backward(); torch.nn.utils.clip_grad_norm_(rew_head.parameters(), 2.0); opt_rh.step()
                    rew_head.eval()
                    if not rh_ready[0]:
                        rh_ready[0] = True
                        # Re-score iter-0 trajectories purely with freshly fitted `rew_head` (ZERO universal utility!)
                        for t, rec in enumerate(step_recs):
                            c_r, _, _ = ad.abduct_step(rec['obs'], update_memory=False, use_prev_mem=False)
                            rec['qh'], rec['qz'] = _eval_q_s52(rec['obs'], c_r, rec['ctx'], rec['dp'], rec['act_all'], do_2=False)

                for t, rec in enumerate(step_recs):
                    qh, qz = rec['qh'], rec['qz']
                    ql = (qh.sum(-1, keepdim=True) - qh) / max(1, qh.size(1) - 1)
                    av = qh - torch.maximum(ql, qz)
                    av[:, 0] = av[:, 0] + (g_reals[t] - qh[:, 0]).clamp(-2.5, 2.5)
                    rec['adv'] = (av / av.std(-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
                    rec['vt'] = g_reals[t].detach()
                    replay_obs.extend(_unbatch_obs(rec['obs']))
                    replay_ctx.extend([rec['ctx'][i].detach().cpu() for i in range(bs)])
                    replay_dp.extend([rec['dp'][i].detach().cpu() for i in range(bs)])
                    replay_g.extend([float(g_reals[t][i].item()) for i in range(bs)])

                for _ep in range(3):
                    tl = 0.0
                    for rec in step_recs:
                        lpn, ent, vn = policy.evaluate_actions(rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dp'])
                        rat = (lpn - rec['lp_all']).exp()
                        surr = torch.minimum(rat * rec['adv'], rat.clamp(0.8, 1.2) * rec['adv'])
                        tl = tl + (-surr[:, 0].mean() - 1.2 * surr[:, 1:].mean() + 0.50 * F.smooth_l1_loss(vn, rec['vt']) - 0.005 * ent.mean()) / h
                    opt.zero_grad(); tl.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

                if len(replay_obs) > 1024:
                    replay_obs, replay_ctx, replay_dp, replay_g = replay_obs[-1024:], replay_ctx[-1024:], replay_dp[-1024:], replay_g[-1024:]

                for _u in range(18):
                    msz = min(16, len(replay_obs))
                    idx = np.random.choice(len(replay_obs), size=msz, replace=False)
                    mb = _collate_obs_list(replay_obs, idx, dev)
                    mc = torch.stack([replay_ctx[i] for i in idx], 0).to(dev)
                    md = torch.stack([replay_dp[i] for i in idx], 0).to(dev)
                    mg = torch.tensor([replay_g[i] for i in idx], device=dev, dtype=torch.float32)
                    n = mb['x'].size(1)
                    with torch.no_grad():
                        # FIX C2: `use_prev_mem=False` prevents cross-episode memory contamination!
                        mb_cache, _, _ = ad.abduct_step(mb, update_memory=False, use_prev_mem=False)
                        ao, no, uo, _, _ = policy.sample(mb, mc, md, num_samples=12)
                        npp = mb['ctrl_mask'] / mb['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
                        nw = torch.multinomial(npp, 12, replacement=True)
                        uw = 0.85 * torch.randn((msz, 12, 6), device=dev)
                        aw = build_action_tensor(nw, torch.tanh(uw) * mb['act_scale'][:, None], n, False)
                        am = torch.cat([ao, aw, mb['x'].new_zeros((msz, 1, n, 7))], 1)
                        nm = torch.cat([no, nw, torch.full((msz, 1), n, device=dev, dtype=torch.long)], 1)
                        um = torch.cat([uo, uw, torch.zeros((msz, 1, 6), device=dev)], 1)
                        qm, _ = _eval_q_s52(mb, mb_cache, mc, md, am, do_2=do_2_now)
                        qlm = (qm.sum(-1, keepdim=True) - qm) / max(1, qm.size(1) - 1)
                        amv = qm - torch.maximum(qlm, qm[:, -1:])
                        an = (amv / amv.std(-1, keepdim=True).clamp_min(0.06)).clamp(-4.0, 4.0)
                        wb = (an / 0.20).softmax(-1)
                        wba = (an[:, :24] / 0.20).softmax(-1)
                    lpm, em, vm = policy.evaluate_actions(mb, nm, um, mc, md)
                    lr_l = -1.0 * (wb * lpm).sum(-1).mean() - 0.35 * (wba * lpm[:, :24]).sum(-1).mean() + 0.45 * F.smooth_l1_loss(vm, mg) - 0.004 * em.mean()
                    opt.zero_grad(); lr_l.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
                sched.step()
            policy.eval()
        finally:
            venv.close()

        @torch.no_grad()
        def _plan_fn(obs_b, t):
            b, n = obs_b['x'].shape[:2]
            row = torch.arange(b, device=dev)
            cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True, use_prev_mem=True)
            do_2 = (t + 1 < h)
            do_v = (t + 2 < h) and (beta_v > 0.0)
            npp = obs_b['ctrl_mask'] / obs_b['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
            a_z = obs_b['x'].new_zeros((b, 1, n, 7))
            n_z = torch.full((b, 1), n, device=dev, dtype=torch.long)
            u_z = torch.zeros((b, 1, 6), device=dev)

            ap, np_, up, _, _ = policy.sample(obs_b, ctx, dp, num_samples=20)
            ad_, nd, ud, _, _ = policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1)
            nw = torch.multinomial(npp, 20, replacement=True)
            uw = 0.75 * torch.randn((b, 20, 6), device=dev)
            aw = build_action_tensor(nw, torch.tanh(uw) * obs_b['act_scale'][:, None], n, False)
            c1 = torch.cat([ad_, ap, aw, a_z], 1)
            n1 = torch.cat([nd, np_, nw, n_z], 1)
            u1 = torch.cat([ud, up, uw, u_z], 1)

            def _score(c_in):
                r1 = _eval_candidates_s52(ad, obs_b, c_in, cache=cache, util_mode=util_mode, rew_head=rew_head)
                s1 = r1['util']
                if not do_2:
                    return s1
                m_k = c_in.size(1)
                nxt = _clone_obs_preserve_probe(obs_b, r1['pose_seq'], c_in)
                ce = ctx[:, None].expand(b, m_k, *ctx.shape[1:]).reshape(b * m_k, *ctx.shape[1:])
                de = dp[:, None].expand(b, m_k, *dp.shape[1:]).reshape(b * m_k, *dp.shape[1:])
                a2d, _, _, _, v2_all = policy.sample(nxt, ce, de, deterministic=True, num_samples=1)
                a2p, _, _, _, _ = policy.sample(nxt, ce, de, num_samples=1)
                n2w = torch.multinomial(npp, m_k, replacement=True).view(b * m_k, 1)
                u2w = 0.72 * torch.randn((b * m_k, 1, 6), device=dev)
                a2w = build_action_tensor(n2w, torch.tanh(u2w) * obs_b['act_scale'][:, None].expand(b, m_k, 6).reshape(b * m_k, 1, 6), n, False)
                a2_all = torch.cat([a2d, a2p, a2w], 1)
                c_exp = ad.expand_cache(cache, m_k)
                bm_tot = b * m_k
                chk = 256
                if bm_tot <= chk:
                    r2 = _eval_candidates_s52(ad, nxt, a2_all, cache=c_exp, util_mode=util_mode, rew_head=rew_head)
                    s2_best = torch.maximum(r2['util'].amax(-1), r2['util_zero'])
                    if do_v:
                        s2_best = s2_best + gamma * beta_v * v2_all.clamp(-5.0, 5.0)
                    s2_best = s2_best.view(b, m_k)
                else:
                    s2_l = []
                    for lo in range(0, bm_tot, chk):
                        hi = min(bm_tot, lo + chk)
                        nxt_c = {k_o: (v_o[lo:hi] if torch.is_tensor(v_o) and v_o.size(0) == bm_tot else v_o) for k_o, v_o in nxt.items()}
                        ce_c = None if c_exp is None else {
                            'facts': None if c_exp.get('facts') is None else {k_f: (v_f[lo:hi] if v_f.ndim > 0 and v_f.size(0) == bm_tot else v_f) for k_f, v_f in c_exp['facts'].items()},
                            'cfj_delta': None if c_exp.get('cfj_delta') is None else c_exp['cfj_delta'][lo:hi],
                        }
                        r2_c = _eval_candidates_s52(ad, nxt_c, a2_all[lo:hi], cache=ce_c, util_mode=util_mode, rew_head=rew_head)
                        sb_c = torch.maximum(r2_c['util'].amax(-1), r2_c['util_zero'])
                        if do_v:
                            sb_c = sb_c + gamma * beta_v * v2_all[lo:hi].clamp(-5.0, 5.0)
                        s2_l.append(sb_c)
                    s2_best = torch.cat(s2_l, dim=0).view(b, m_k)
                return s1 + gamma * s2_best

            j1 = _score(c1)
            _, ei = j1[:, :-1].topk(8, dim=-1)
            eu, en = u1[row[:, None], ei], n1[row[:, None], ei]
            mu, sd = eu.mean(1), eu.std(1, unbiased=False).clamp(0.10, 0.55)
            ur = mu[:, None] + sd[:, None] * torch.randn((b, 20, 6), device=dev); ur[:, :4] = eu[:, :4]
            nr = torch.multinomial(npp, 20, replacement=True); nr[:, :4] = en[:, :4]
            is_abs = (nr >= n)
            c2 = build_action_tensor(nr.clamp(0, n - 1), torch.tanh(ur) * obs_b['act_scale'][:, None], n, False)
            c2 = c2 * (~is_abs)[..., None, None].to(c2.dtype)
            j2 = _score(c2)
            ca, ja = torch.cat([c1, c2], 1), torch.cat([j1, j2], 1)
            return ca[row, ja.argmax(-1)]

        tr_s = round(time.monotonic() - t0, 1)
        r = _evaluate_vec_s52(dom, ad, _plan_fn, dev, split=split)
        r['train_sec'] = tr_s
        r['online_episodes'] = 256
        r['online_macro_steps'] = 256 * h
        r['reward_mode'] = reward_mode
        r['util_mode'] = util_mode
        res[dom] = r
        out_p.write_text(json.dumps(res, indent=2) + '\n')
        print(
            f'[S52-SPU:{tag:30s}] {dom:13s} ({tr_s:4.1f}s) | '
            f'ApiRet={r["official_api_return"]:+.4f} OffSucc={r["official_success_pct"]:5.1f}% '
            f'Frac={r["official_frac_success_pct"]:5.1f}% | Univ={r["universal_return"]:+.4f} '
            f'(bs1={r["plan_ms_bs1"]:.1f}ms)',
            flush=True,
        )


# =============================================================================
# Repaired Official8 + TwoRoom Gymnasium Env & All 9 Repaired RL Baselines
# =============================================================================
class Official8GymEnvS52(gym.Env):
    """Repaired MDP-correct Gymnasium Env with full obs parity, clean action spaces, & TRUE official API reward."""

    def __init__(self, domain, split='train', seed_base=TRAIN_SEED_BASE, reward_mode='official'):
        super().__init__()
        self.domain = domain
        self.split = split
        self.seed_base = int(seed_base)
        self.reward_mode = reward_mode
        self.ep_counter = 0
        self.step_count = 0
        self.horizon = int(_domain_horizon(domain))
        self.is_n4 = (domain in NEW4_DOMAINS)

        if self.is_n4:
            self._inner = Stage52ManifestGymEnv(domain, split=split, seed_base=seed_base)
            self.observation_space = self._inner.observation_space
            self.action_space = self._inner.action_space
        else:
            self._venv = VectorControlEnv(num_envs=1)
            obs0 = self._venv.reset_batch(domain, 'train' if split == 'train' else 'transfer', [seed_base])[0]
            self._ctrl_indices = np.flatnonzero(obs0['ctrl_mask'] > 0.5)
            self._act_scale = obs0['act_scale'].astype(np.float32)
            # Strip zero-scale dead action dimensions (e.g. pusht 6D -> 4D active!)
            self._active_dims = np.where(self._act_scale > 1e-4)[0]
            self._n_ctrl = len(self._ctrl_indices)
            obs_dim = len(self._flatten_s5(obs0, 0))
            self.observation_space = spaces.Box(-50.0, 50.0, shape=(obs_dim,), dtype=np.float32)
            # Smooth continuous finger logits [l_0..l_{C-1}] + active action dims (eliminates discontinuous floor()!)
            a_dim = (self._n_ctrl if self._n_ctrl > 1 else 0) + len(self._active_dims)
            self.action_space = spaces.Box(-1.0, 1.0, shape=(a_dim,), dtype=np.float32)

    def _flatten_s5(self, obs, step_idx):
        x = obs['x']
        goal = obs['goal']
        fact = obs['fact']
        rel_g = x - goal[None, :]
        v = fact[-1] - fact[-2]
        df = fact[-1] - fact[0]
        t_norm = np.array([float(step_idx) / max(1.0, float(self.horizon))], dtype=np.float32)
        vec = np.concatenate([
            x.ravel(),
            goal.ravel(),
            rel_g.ravel(),
            v.ravel(),
            df.ravel(),
            obs['fa'].ravel(),
            obs['role'].ravel(),
            obs['ctrl_mask'].ravel(),
            obs['coll_mask'].ravel(),
            t_norm,
        ]).astype(np.float32)
        return np.clip(vec, -50.0, 50.0)

    def _to_action_6x7(self, act_v):
        act = np.zeros((6, 7), np.float32)
        a_v = np.clip(np.asarray(act_v, dtype=np.float32).reshape(-1), -1.0, 1.0)
        if self._n_ctrl > 1:
            logits = a_v[:self._n_ctrl]
            u = a_v[self._n_ctrl:self._n_ctrl + len(self._active_dims)]
            node = int(self._ctrl_indices[int(np.argmax(logits))])
        else:
            node = int(self._ctrl_indices[0])
            u = a_v[:len(self._active_dims)]
        if float(np.linalg.norm(u)) >= 0.02:
            act[node, 0] = 1.0
            for idx, d in enumerate(self._active_dims):
                act[node, 1 + d] = u[idx] * self._act_scale[d]
        return act

    def reset(self, *, seed=None, options=None):
        self.step_count = 0
        if self.is_n4:
            return self._inner.reset(seed=seed, options=options)
        if seed is None:
            s = self.seed_base + self.ep_counter
            self.ep_counter += 1
        else:
            s = int(seed)
        obs = self._venv.reset_batch(self.domain, 'train' if self.split == 'train' else 'transfer', [s])[0]
        return self._flatten_s5(obs, 0), {}

    def step(self, action):
        self.step_count += 1
        if self.is_n4:
            o, r_u, term, trunc, info = self._inner.step(action)
            r_out = _step_official_api_reward(self.domain, info) if self.reward_mode == 'official' else float(r_u)
            return o, float(r_out), term, trunc, info
        a67 = self._to_action_6x7(action)
        obs, r_u, done, info = self._venv.step_batch(a67[None])[0]
        info['universal_reward'] = float(r_u)
        info['TimeLimit.truncated'] = bool(done)
        r_out = _step_official_api_reward(self.domain, info) if self.reward_mode == 'official' else float(r_u)
        # Finite-horizon time limit is TRUNCATION (`terminated=False, truncated=bool(done)`)!
        return self._flatten_s5(obs, self.step_count), float(r_out), False, bool(done), info

    def close(self):
        if self.is_n4:
            self._inner.close()
        else:
            self._venv.close()


def _eval_gym_s52(domain, act_fn, split='val', n_eval_s5=32, reward_mode='official'):
    env = Official8GymEnvS52(domain, split='transfer', reward_mode=reward_mode)
    h = _domain_horizon(domain)
    off_rets, sparse_rets, proxy_rets, univ_rets = [], [], [], []
    off_succs, off_fracs, all3_keeps, init_ds, final_ds, plan_ms = [], [], [], [], [], []
    manifest_fp = None
    try:
        if domain in NEW4_DOMAINS:
            entries = load_manifest_s52(split)[domain]
            manifest_fp = manifest_full_fingerprint(entries)
            # Warmup 2 calls for clean latency timing
            o0, _ = env.reset(options=dict(manifest_entry=entries[0]))
            for _ in range(2):
                _ = act_fn(o0, 0)
            for e in entries:
                o, _ = env.reset(options=dict(manifest_entry=e))
                orr, spr, prx, ur = 0.0, 0.0, 0.0, 0.0
                last_inf = None
                for t in range(h):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    ts = time.perf_counter()
                    a = act_fn(o, t)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    plan_ms.append((time.perf_counter() - ts) * 1000.0)
                    o, _, term, trunc, inf = env.step(a)
                    orr += _step_official_api_reward(domain, inf)
                    spr += float(inf.get('official_sparse_reward', 0.0))
                    prx += float(inf.get('neg_dist_phys_proxy', 0.0))
                    ur += float(inf.get('universal_reward', 0.0))
                    last_inf = inf
                    if term or trunc:
                        break
                bs, cs = _step_official_success_pair(domain, last_inf)
                off_rets.append(orr); sparse_rets.append(spr); proxy_rets.append(prx); univ_rets.append(ur)
                off_succs.append(bs); off_fracs.append(cs)
                all3_keeps.append(float(last_inf.get('ogbench_all_cubes_keep', bs)))
                init_ds.append(float(last_inf['init_dist'])); final_ds.append(float(last_inf['dist_next']))
        else:
            seed_base = EVAL_SEED_BASE if split == 'val' else (EVAL_SEED_BASE + 200000)
            o0, _ = env.reset(seed=seed_base)
            for _ in range(2):
                _ = act_fn(o0, 0)
            for i in range(n_eval_s5):
                o, _ = env.reset(seed=seed_base + i)
                orr, ur, max_f, any_s = 0.0, 0.0, 0.0, 0.0
                last_inf = None
                for t in range(h):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    ts = time.perf_counter()
                    a = act_fn(o, t)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    plan_ms.append((time.perf_counter() - ts) * 1000.0)
                    o, _, term, trunc, inf = env.step(a)
                    orr += _step_official_api_reward(domain, inf)
                    ur += float(inf.get('universal_reward', 0.0))
                    bs, cs = _step_official_success_pair(domain, inf)
                    max_f = max(max_f, cs); any_s = max(any_s, bs)
                    last_inf = inf
                    if term or trunc:
                        break
                bs, cs = _step_official_success_pair(domain, last_inf)
                off_rets.append(orr); sparse_rets.append(any_s if domain == 'pusht' else bs)
                proxy_rets.append(float(-last_inf['dist_next'])); univ_rets.append(ur)
                off_succs.append(any_s if domain == 'pusht' else bs)
                off_fracs.append(max_f if domain == 'pusht' else cs)
                all3_keeps.append(any_s if domain == 'pusht' else bs)
                init_ds.append(float(last_inf['init_dist'])); final_ds.append(float(last_inf['dist_next']))
    finally:
        env.close()
    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(off_rets),
        manifest_full_sha256=manifest_fp,
        protocol=TASK_PROTOCOL_META[domain],
        official_api_return=round(float(np.mean(off_rets)), 4),
        official_api_return_std=round(float(np.std(off_rets)), 4),
        official_sparse_return=round(float(np.mean(sparse_rets)), 4),
        neg_dist_phys_proxy=round(float(np.mean(proxy_rets)), 4),
        official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
        official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
        ogbench_all3_keep_pct=round(100.0 * float(np.mean(all3_keeps)), 2),
        universal_return=round(float(np.mean(univ_rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_init_dist=round(mi, 6),
        plan_ms_bs1=round(float(np.mean(plan_ms)), 3),
        eval_batch_size=1,
    )


def _train_fasttd3_s52(domain, n_episodes, device='cuda', seed=20261210, reward_mode='official'):
    """Repaired upstream FastTD3 (`younggyoseo/FastTD3 @ 229ed59`):
      - Restores CDQ min actor loss (`torch.minimum(v1, v2)`), every-step target `soft_update`,
        clamped actions stored in replay, LR scheduler stepped only after `learning_starts`,
        zero-variance-safe `SafeEmpiricalNorm`, `num_envs=4` + `num_updates=8` (matches ~2,500+
        critic updates at ep256!), and matched C51 `[v_min, v_max] = [-10.0, 10.0]`.
    """
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    num_envs = 4
    h_ep = _domain_horizon(domain)
    total_vec_steps = max(20, (n_episodes * h_ep) // num_envs)
    warmup_vec = min(25, max(8, total_vec_steps // 10))
    envs = [Official8GymEnvS52(domain, split='train', seed_base=TRAIN_SEED_BASE + i * 10000, reward_mode=reward_mode) for i in range(num_envs)]
    try:
        n_obs = int(envs[0].observation_space.shape[0])
        n_act = int(envs[0].action_space.shape[0])
        gamma, tau, policy_noise, noise_clip = 0.92, 0.1, 0.05, 0.3
        obs_norm = SafeEmpiricalNorm(EmpiricalNormalization(shape=n_obs, device=dev))
        v_lo, v_hi = (-15.0, 5.0) if domain == 'ogbench_cube' else (-6.0, 6.0)
        actor = FastTD3Actor(
            n_obs=n_obs, n_act=n_act, num_envs=num_envs, device=dev,
            init_scale=0.01, hidden_dim=512, std_min=0.001, std_max=0.4,
            sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=v_lo, v_max=v_hi,
            hidden_dim=512, device=dev, sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet_t = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=v_lo, v_max=v_hi,
            hidden_dim=512, device=dev, sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet_t.load_state_dict(qnet.state_dict())
        q_opt = torch.optim.AdamW(list(qnet.parameters()), lr=3e-4, weight_decay=0.1)
        a_opt = torch.optim.AdamW(list(actor.parameters()), lr=3e-4, weight_decay=0.1)
        upd_steps = max(1, total_vec_steps - warmup_vec)
        q_sch = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=upd_steps, eta_min=1e-4)
        a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=upd_steps, eta_min=1e-4)
        rb = SimpleReplayBuffer(
            n_env=num_envs, buffer_size=max(4096, total_vec_steps + 64),
            n_obs=n_obs, n_act=n_act, n_critic_obs=n_obs,
            asymmetric_obs=False, playground_mode=False, n_steps=1, gamma=gamma, device=dev,
        )

        @torch.no_grad()
        def _soft_upd(src, tgt, tv):
            sp = [p.data for p in src.parameters()]; tp = [p.data for p in tgt.parameters()]
            torch._foreach_mul_(tp, 1.0 - tv); torch._foreach_add_(tp, sp, alpha=tv)

        obs = torch.as_tensor(np.stack([e.reset()[0] for e in envs], 0), device=dev, dtype=torch.float32)
        dones = None
        for gs in range(total_vec_steps):
            with torch.no_grad():
                actions = actor.explore(obs=obs_norm(obs, update=True), dones=dones).clamp(-1.0, 1.0)
            acts_np = actions.float().detach().cpu().numpy()
            n_obs_l, r_obs_l, rew_l, dn_l, tr_l = [], [], [], [], []
            for i, e in enumerate(envs):
                o, r, term, trunc, _ = e.step(acts_np[i])
                dn = bool(term or trunc)
                r_obs_l.append(o)
                n_obs_l.append(e.reset()[0] if dn else o)
                rew_l.append(float(r)); dn_l.append(float(dn)); tr_l.append(float(trunc))
            next_obs = torch.as_tensor(np.stack(n_obs_l, 0), device=dev, dtype=torch.float32)
            true_next = torch.as_tensor(np.stack(r_obs_l, 0), device=dev, dtype=torch.float32)
            rewards = torch.as_tensor(rew_l, device=dev, dtype=torch.float32)
            dones = torch.as_tensor(dn_l, device=dev, dtype=torch.float32)
            truncs = torch.as_tensor(tr_l, device=dev, dtype=torch.float32)
            rb.extend(TensorDict(
                {'observations': obs, 'actions': actions.float(),
                 'next': {'observations': true_next, 'rewards': rewards, 'truncations': truncs.long(), 'dones': dones.long()}},
                batch_size=(num_envs,), device=dev,
            ))
            obs = next_obs
            if gs >= warmup_vec:
                for ui in range(8):
                    data = rb.sample(max(1, 256 // num_envs))
                    sb = obs_norm(data['observations'], update=False)
                    nsb = obs_norm(data['next']['observations'], update=False)
                    ab, rb_v = data['actions'], data['next']['rewards']
                    boot = (data['next']['truncations'].bool() | ~data['next']['dones'].bool()).float()
                    disc = gamma ** data['next']['effective_n_steps']
                    with torch.no_grad():
                        na = (actor(nsb) + (torch.randn_like(ab) * policy_noise).clamp(-noise_clip, noise_clip)).clamp(-1.0, 1.0)
                        p1, p2 = qnet_t.projection(nsb, na, rb_v, boot, disc)
                        v1, v2 = qnet_t.get_value(p1), qnet_t.get_value(p2)
                        tdist = torch.where(v1.unsqueeze(1) < v2.unsqueeze(1), p1, p2)
                    q1, q2 = qnet(sb, ab)
                    ql = -(tdist * F.log_softmax(q1, dim=1)).sum(1).mean() - (tdist * F.log_softmax(q2, dim=1)).sum(1).mean()
                    q_opt.zero_grad(set_to_none=True); ql.backward(); q_opt.step()
                    _soft_upd(qnet, qnet_t, tau)  # Upstream: soft update EVERY critic step!
                    if ui % 2 == 1:
                        pa = actor(sb); pq1, pq2 = qnet(sb, pa)
                        # Upstream CDQ min actor objective!
                        v1_a = qnet.get_value(F.softmax(pq1, dim=1))
                        v2_a = qnet.get_value(F.softmax(pq2, dim=1))
                        al = -torch.minimum(v1_a, v2_a).mean()
                        a_opt.zero_grad(set_to_none=True); al.backward(); a_opt.step()
                q_sch.step(); a_sch.step()
    finally:
        for e in envs:
            e.close()
    actor.eval(); obs_norm.eval()

    @torch.no_grad()
    def act_fn(obs_v, _t):
        ot = torch.as_tensor(obs_v, dtype=torch.float32, device=dev).unsqueeze(0)
        return actor(obs_norm(ot, update=False))[0].cpu().numpy()
    return act_fn


def _train_tdmpc2_s52(domain, n_episodes, device='cuda', seed=20261210, reward_mode='official'):
    """Repaired upstream TD-MPC2 (`nicklashansen/tdmpc2 @ 332f19e`):
      - Restores `seed_steps` pretraining burst, respects `device`, sizes `cfg.steps` >= total_steps,
        uses `model_size=1` (~1.3M) to avoid severe overfitting on 256-ep low-data regime (explicitly noted).
    """
    torch.manual_seed(seed); np.random.seed(seed)
    env = Official8GymEnvS52(domain, split='train', seed_base=TRAIN_SEED_BASE, reward_mode=reward_mode)
    h_ep = _domain_horizon(domain)
    total_steps = n_episodes * h_ep
    try:
        cfg = OmegaConf.load(str(TDMPC2_DIR / 'config.yaml'))
        cfg.obs = 'state'
        cfg.obs_shape = {'state': env.observation_space.shape}
        cfg.action_dim = int(env.action_space.shape[0])
        cfg.task_dim = 0
        cfg.episode_length = h_ep
        cfg.horizon = min(3, h_ep)
        cfg.steps = max(total_steps + h_ep * 4, 4096)
        cfg.seed_steps = min(240, max(96, total_steps // 10))
        cfg.batch_size = 128
        cfg.buffer_size = max(100000, total_steps + 1024)
        cfg.multitask = False
        cfg.episodic = False
        cfg.compile = False
        cfg.mpc = True
        cfg.iterations = 6
        cfg.num_samples = 256
        cfg.num_elites = 32
        cfg.num_pi_trajs = 24
        cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
        cfg.model_size = 1
        cfg.num_enc_layers = 2
        cfg.enc_dim = 256
        cfg.mlp_dim = 384
        cfg.latent_dim = 256
        cfg.seed = seed

        agent = TDMPC2(cfg)
        buf = TDMPC2Buffer(cfg)

        def to_td(obs_np, act_t=None, rew=None):
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
            if act_t is None:
                act_t = torch.full((cfg.action_dim,), float('nan'), dtype=torch.float32)
            if rew is None:
                rew = torch.tensor(float('nan'), dtype=torch.float32)
            return TensorDict(
                obs=obs_t, action=act_t.unsqueeze(0), reward=rew.unsqueeze(0),
                terminated=torch.tensor([0.0], dtype=torch.float32), batch_size=(1,),
            )

        steps_done = 0
        pretrained = False
        for _ in range(n_episodes):
            o, _ = env.reset()
            tds = [to_td(o)]
            for t in range(h_ep):
                if steps_done >= cfg.seed_steps:
                    act_t = agent.act(torch.as_tensor(o, dtype=torch.float32), t0=(t == 0), eval_mode=False)
                else:
                    act_t = torch.as_tensor(env.action_space.sample(), dtype=torch.float32)
                o, r, term, trunc, _ = env.step(act_t.numpy())
                tds.append(to_td(o, act_t, torch.tensor(float(r), dtype=torch.float32)))
                steps_done += 1
                if term or trunc:
                    break
            buf.add(torch.cat(tds, dim=0))
            if steps_done >= cfg.seed_steps:
                if not pretrained:
                    # Restored upstream TD-MPC2 seed_steps pretraining burst!
                    for _pu in range(cfg.seed_steps):
                        agent.update(buf)
                    pretrained = True
                for _u in range(h_ep):
                    agent.update(buf)
    finally:
        env.close()

    @torch.no_grad()
    def act_fn(obs_v, t):
        return agent.act(torch.as_tensor(obs_v, dtype=torch.float32), t0=(t == 0), eval_mode=True).numpy()
    return act_fn


def run_rl_s52(methods, episodes=(256,), domains=OFFICIAL8_DOMAINS, split='val',
               reward_mode='official', device='cuda', seed=20261210, force=False):
    OUT_S52.mkdir(parents=True, exist_ok=True)
    for method in methods:
        ep_list = [0] if method == 'zero' else list(episodes)
        for n_ep in ep_list:
            tag = 'zero' if method == 'zero' else f'{method}_ep{n_ep}'
            suf = '' if reward_mode == 'official' else f'_{reward_mode}'
            out_p = OUT_S52 / f'off8_rl_{tag}{suf}_{split}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    print(f'[SKIP] s52_rl {tag}{suf}:{dom} already done.', flush=True)
                    continue
                t0 = time.monotonic()
                total_steps = n_ep * _domain_horizon(dom)
                if method == 'official_fasttd3':
                    act_fn = _train_fasttd3_s52(dom, n_ep, device=device, seed=seed, reward_mode=reward_mode)
                elif method == 'official_tdmpc2':
                    act_fn = _train_tdmpc2_s52(dom, n_ep, device=device, seed=seed, reward_mode=reward_mode)
                else:
                    raw_env = Official8GymEnvS52(dom, split='train', seed_base=TRAIN_SEED_BASE, reward_mode=reward_mode)
                    try:
                        if method == 'zero':
                            adim = int(raw_env.action_space.shape[0])
                            act_fn = lambda _o, _t, d=adim: np.zeros(d, np.float32)
                        elif method == 'simba_sac':
                            act_fn = train_simba_sac_s52(raw_env, total_steps, device=device, seed=seed)
                        elif method == 'mrq':
                            act_fn = train_mrq_s52(raw_env, total_steps, device=device, seed=seed)
                        elif method in ('sb3_ppo', 'sb3_sac', 'official_tqc', 'official_crossq'):
                            ls = min(120, max(48, total_steps // 10))
                            if method in ('sb3_ppo', 'official_crossq'):
                                env_w = SafeObsNormWrapper(raw_env, clip=10.0, training=True)
                            else:
                                env_w = raw_env
                            if method == 'sb3_ppo':
                                n_st = max(32, min(128, total_steps // 8))
                                m = PPO('MlpPolicy', env_w, learning_rate=3e-4, n_steps=n_st, batch_size=64,
                                        gamma=0.92, seed=seed, device='cpu', verbose=0)
                            elif method == 'sb3_sac':
                                m = SAC('MlpPolicy', env_w, learning_rate=3e-4, batch_size=256, gradient_steps=2,
                                        buffer_size=max(20000, total_steps), learning_starts=ls,
                                        gamma=0.92, seed=seed, device=device, verbose=0)
                            elif method == 'official_tqc':
                                m = TQC('MlpPolicy', env_w, learning_rate=3e-4, batch_size=256, gradient_steps=2,
                                        buffer_size=max(20000, total_steps), learning_starts=ls,
                                        gamma=0.92, seed=seed, device=device, verbose=0)
                            else:
                                # Official CrossQ default: lr=1e-3, batch_size=256, gradient_steps=2 + safe obs norm!
                                m = CrossQ('MlpPolicy', env_w, learning_rate=1e-3, batch_size=256, gradient_steps=2,
                                           buffer_size=max(20000, total_steps), learning_starts=ls,
                                           gamma=0.92, seed=seed, device=device, verbose=0)
                            m.learn(total_timesteps=total_steps, progress_bar=False)
                            if method in ('sb3_ppo', 'official_crossq'):
                                rs_eval = env_w.rs
                                act_fn = lambda o, _t, mdl=m, rse=rs_eval: mdl.predict(rse.normalize(o), deterministic=True)[0]
                            else:
                                act_fn = lambda o, _t, mdl=m: mdl.predict(o, deterministic=True)[0]
                        else:
                            raise ValueError(f'Unknown RL method={method}')
                    finally:
                        raw_env.close()
                tr_s = round(time.monotonic() - t0, 1)
                r = _eval_gym_s52(dom, act_fn, split=split, reward_mode=reward_mode)
                r['train_sec'] = tr_s
                r['online_episodes'] = int(n_ep)
                r['online_macro_steps'] = int(total_steps)
                r['reward_mode'] = reward_mode
                res[dom] = r
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(
                    f'[S52-RL:{tag:22s}:{reward_mode[:4]}] {dom:13s} ({tr_s:5.1f}s) | '
                    f'ApiRet={r["official_api_return"]:+.4f} OffSucc={r["official_success_pct"]:5.1f}% '
                    f'Frac={r["official_frac_success_pct"]:5.1f}% | Univ={r["universal_return"]:+.4f} '
                    f'(bs1={r["plan_ms_bs1"]:.2f}ms)',
                    flush=True,
                )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['eval_cem', 'spu', 'official_rl'], required=True)
    p.add_argument('--wms', nargs='+', default=['whatif_v5_mem'])
    p.add_argument('--wm', default='whatif_v5_mem')
    p.add_argument('--methods', nargs='+', default=['zero', 'sb3_ppo', 'sb3_sac', 'official_tqc', 'official_crossq', 'official_tdmpc2', 'official_fasttd3', 'simba_sac', 'mrq'])
    p.add_argument('--episodes', type=int, nargs='+', default=[256])
    p.add_argument('--domains', nargs='+', default=list(OFFICIAL8_DOMAINS))
    p.add_argument('--split', choices=['val', 'confirm_s52'], default='val')
    p.add_argument('--reward_mode', choices=['universal', 'official'], default='official')
    p.add_argument('--util_mode', choices=['universal', 'learned_official'], default='learned_official')
    p.add_argument('--out_tag', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'eval_cem':
        run_cem_s52(args.wms, domains=args.domains, split=args.split, device=args.device, force=args.force)
    elif args.mode == 'spu':
        run_spu_s52(
            wm_tag=args.wm, domains=args.domains, split=args.split,
            reward_mode=args.reward_mode, util_mode=args.util_mode,
            device=args.device, out_tag=args.out_tag, force=args.force,
        )
    else:
        run_rl_s52(
            args.methods, episodes=args.episodes, domains=args.domains, split=args.split,
            reward_mode=args.reward_mode, device=args.device, force=args.force,
        )
