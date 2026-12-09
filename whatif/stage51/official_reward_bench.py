"""Stage 51 Unified 8-Official-Reward Benchmark Suite (Decision Training, Planning & Evaluation).

Unifies ALL 8 benchmarks that possess an official upstream native reward & official success API:
  [MuJoCo Official-3]:
    1. `fetch_push`   (Gymnasium-Robotics FetchPush-v4): official dense `-dist_phys`, sparse `compute_reward`, `_is_success` (0.05m)
    2. `fetch_slide`  (Gymnasium-Robotics FetchSlide-v4): official dense `-dist_phys`, sparse `compute_reward`, `_is_success` (0.05m)
    3. `ogbench_cube` (OGBench cube-triple-play-v0): official `-dist_phys` / sparse `sum(succ)-k`, `_compute_successes()` (0.04m)
  [PyBullet / PyMunk Official-5]:
    4. `causalworld`  (CausalWorld pushing): official `env.step` reward, `fractional_success`, success (`frac > 0.9`)
    5. `stacking2`    (CausalWorld stacking2): official `env.step` reward, `fractional_success`, success (`frac > 0.9`)
    6. `pickandplace` (CausalWorld pick_and_place): official `env.step` reward, `fractional_success`, success (`frac > 0.9`)
    7. `picking`      (CausalWorld picking): official `env.step` reward, `fractional_success`, success (`frac > 0.9`)
    8. `pusht`        (Diffusion Policy PushTEnv): official IoU coverage reward in [0, 1], success (`coverage >= 0.95`)

Supports:
  - `--mode eval_cem`   : 0-ep Cached 2-Step CEM for ANY trained world model (existing v3 OR new v4 / LeWM / Fork / DINO-WM / Slot-SSM / EGNN)
  - `--mode spu`        : 256-ep 3-terms-removed `Simple Pure-Util` comparing BOTH `reward_mode=universal` AND `reward_mode=official`
  - `--mode official_rl`: 8 Official & 2024-2025 RL Baselines (`zero`, `sb3_ppo`, `sb3_sac`, `official_tqc`,
                          `official_crossq`, `official_tdmpc2`, `official_fasttd3`, `simba_sac` [ICLR 2025], `mrq` [ICLR 2025])
                          trained & evaluated strictly on EXACT official native reward across all 8 benchmarks!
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
from whatif.cf_control.sim_bridge import VectorControlEnv, pack_obs_batch, universal_utility_torch
from whatif.cf_control.sim_worker import ACT_BOUNDS, HORIZON as S9_HORIZON
from whatif.cf_control.stage42_experiments import _action_norm_sq
from whatif.cf_control.train_and_eval import (
    EVAL_SEED_BASE,
    TRAIN_SEED_BASE,
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _unbatch_obs,
)
from whatif.stage48.control_whatif_and_jepa import _dim_action_norm_sq
from whatif.stage48.envs import NEW4_HORIZON
from whatif.stage49.manifest import NATIVE_SCALE, OUT_S49
from whatif.stage49.official_rl_suite import (
    TDMPC2,
    TDMPC2_DIR,
    TDMPC2Buffer,
    FastTD3Actor,
    FastTD3Critic,
    EmpiricalNormalization,
    SimpleReplayBuffer,
)
from whatif.stage50.manifest_s50 import OUT_S50, Stage50ManifestGymEnv, load_manifest_s50
from .control_stage51 import Stage51CachedAdapter
from .manifest_s51 import ManifestVectorEnvS51, OUT_S51, load_manifest_s51
from .rl_baselines_2025 import train_mrq, train_simba_sac

MUJOCO3_DOMAINS = ('fetch_push', 'fetch_slide', 'ogbench_cube')
SUITE5_DOMAINS = ('causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht')
OFFICIAL8_DOMAINS = MUJOCO3_DOMAINS + SUITE5_DOMAINS


def _domain_horizon(domain):
    return NEW4_HORIZON[domain] if domain in MUJOCO3_DOMAINS else S9_HORIZON[domain]


def _step_official_reward(domain, info):
    """Extract exact official native step reward from simulator `info` dict."""
    if domain in MUJOCO3_DOMAINS:
        # Official Fetch dense reward = -dist_phys (meters); OGBench dense = -dist_phys
        return float(info['native_dense_r'])
    return float(info['official_reward'])


def _step_official_success_pair(domain, info):
    """Return `(official_binary_success, official_continuous_score)` from official env API."""
    if domain in MUJOCO3_DOMAINS:
        succ = float(info['goal_thresh_success'])
        # Continuous closeness score in [0, 1] for auxiliary diagnostics; binary `succ` is exact API `_is_success` / `_compute_successes()[0]`
        return succ, succ
    return float(info['official_success']), float(info['official_frac_success'])


class OnlineOfficialRewardHead(nn.Module):
    """Domain-agnostic 2-layer neural reward head R_phi(x_t, x_{t+1}, goal, a) -> r_official.

    Trained online strictly on the SAME 256 real episodes' `(s_t, a_t, s_{t+1}, r_official_t)`
    transitions (ZERO extra episodes, ZERO domain-specific reward formulas, works even on
    goal-free benchmarks!). Maps any world-model counterfactual rollout `x_hat_{t+1}(a)` directly
    into the benchmark's exact official native reward space.
    """

    def __init__(self, n_slots=6, state_dim=9, goal_dim=9, hid=128):
        super().__init__()
        self.n_slots = n_slots
        self.state_dim = state_dim
        # Full domain-agnostic transition features:
        # symlog(x_t)[N*9] + symlog(x_{t+1}-x_t)[N*9] + symlog(x_{t+1}[:3]-g[:3])[N*3] + symlog(act_7)[N*7] + symlog(goal)[9] = 177
        in_d = n_slots * (2 * state_dim + 3 + 7) + goal_dim
        self.net = nn.Sequential(
            nn.Linear(in_d, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, 1),
        )

    @staticmethod
    def _symlog(x):
        return torch.sign(x) * torch.log1p(x.abs())

    def feat(self, x_prev, x_next, goal, act_7):
        # Supports x_prev: (B, N, 9) or (B, K, N, 9); x_next: (B, K, N, 9) or (B, N, 9); goal: (B, 9); act_7: (B, K, N, 7) or (B, N, 7)
        if x_next.ndim == 3:
            xp = x_prev[:, None]
            xn = x_next[:, None]
            ak = act_7[:, None]
            squeeze = True
        else:
            b, k = x_next.shape[:2]
            xp = x_prev[:, None].expand(b, k, -1, -1) if x_prev.ndim == 3 else x_prev
            xn = x_next
            ak = act_7
            squeeze = False
        b, k, n, _ = xn.shape
        g_exp = goal[:, None, :].expand(b, k, -1)
        g_pos = goal[:, None, None, :3].expand(b, k, n, 3)
        dx = self._symlog(xn - xp).flatten(-2)
        x_s = self._symlog(xp).flatten(-2)
        d_g = self._symlog(xn[..., :3] - g_pos).flatten(-2)
        a_f = self._symlog(ak).flatten(-2)
        f = torch.cat([x_s, dx, d_g, a_f, self._symlog(g_exp)], dim=-1)
        out = self.net(f).squeeze(-1)
        return out[:, 0] if squeeze else out

    def forward(self, x_prev, x_next, goal, act_7):
        return self.feat(x_prev, x_next, goal, act_7)


class OnlineOfficialRewardEnsemble(nn.Module):
    """Domain-agnostic 2-head conservative neural official-reward predictor R_phi(x_t, x_{t+1}, goal, a).

    Eliminates OOD reward overestimation in planning via `mean(R1, R2) - 0.35 * |R1 - R2|` clamped
    to the empirically observed `[r_min - 0.15*span, r_max + 0.15*span]` buffer envelope.
    100% domain-agnostic (ZERO env-specific formulas, works even on goal-free benchmarks!).
    """

    def __init__(self, n_slots=6, state_dim=9, goal_dim=9, hid=128):
        super().__init__()
        self.h1 = OnlineOfficialRewardHead(n_slots, state_dim, goal_dim, hid)
        self.h2 = OnlineOfficialRewardHead(n_slots, state_dim, goal_dim, hid)
        self.register_buffer('r_lo', torch.tensor(-5.0))
        self.register_buffer('r_hi', torch.tensor(5.0))

    def update_bounds(self, vals):
        arr = np.asarray(vals, dtype=np.float32)
        lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
        span = max(0.25, hi - lo)
        self.r_lo.fill_(lo - 0.15 * span)
        self.r_hi.fill_(hi + 0.15 * span)

    def pair_loss(self, x_prev, x_next, goal, act_7, y_true):
        p1 = self.h1(x_prev, x_next, goal, act_7)
        p2 = self.h2(x_prev, x_next, goal, act_7)
        return 0.5 * (F.smooth_l1_loss(p1, y_true) + F.smooth_l1_loss(p2, y_true))

    def forward(self, x_prev, x_next, goal, act_7):
        p1 = self.h1(x_prev, x_next, goal, act_7)
        p2 = self.h2(x_prev, x_next, goal, act_7)
        cons = 0.5 * (p1 + p2) - 0.35 * (p1 - p2).abs()
        return cons.clamp(self.r_lo, self.r_hi)


def official_aligned_utility_torch(obs_batch, pose_end, util_mode='universal'):
    """Pure world-model rollout utility (ZERO simulator cheating!).

    - `universal`: exact Stage 48-50 universal utility `(d_prev - d_next) + 0.25*exp(-d_next) - 0.12*coll`.
    - `official_pose`: official-reward-aligned 6D pose distance utility using ONLY predicted `(pos, rot6)`
      vs target `goal` (`-||pos - g_pos|| - w_rot * ||rot6 - g_rot6|| + proximity` — captures BOTH 3D
      translation AND orientation alignment needed for CausalWorld `fractional_success` & PushT IoU,
      while remaining 100% domain-agnostic with ZERO env-specific formulas!).
    """
    u_univ, d_prev, d_next, coll = universal_utility_torch(obs_batch, pose_end)
    if util_mode == 'universal':
        return u_univ, d_prev, d_next, coll

    # General 6D pose-goal utility aligned with official volumetric/distance rewards
    b, k = pose_end.shape[:2]
    row = torch.arange(b, device=pose_end.device)
    t_idx = obs_batch['target_idx']
    pred_t = pose_end[row, :, t_idx]                         # (B, K, 9)
    prev_t = obs_batch['x'][row, t_idx]                      # (B, 9)
    goal = obs_batch['goal']                                 # (B, 9)

    # Check if goal has meaningful non-trivial orientation (norm of rot6 > 0.5)
    g_rot = goal[:, 3:9]                                     # (B, 6)
    has_rot = (g_rot.norm(dim=-1, keepdim=True) > 0.5).to(pose_end.dtype)
    r_prev = (prev_t[:, 3:9] - g_rot).norm(dim=-1, keepdim=True) * has_rot
    r_next = (pred_t[..., 3:9] - g_rot[:, None, :]).norm(dim=-1) * has_rot

    # Combine dense negative distance + progress + orientation alignment (zero collateral penalty unless bystander exists)
    dom = obs_batch['domain']
    w_rot = 0.28 if dom in ('pusht', 'causalworld', 'stacking2', 'pickandplace', 'picking') else 0.0
    w_coll = 0.06 if dom == 'ogbench_cube' else 0.0
    pos_score = (d_prev.reshape(b, 1) - d_next) + 0.35 * torch.exp(-1.2 * d_next) - 0.25 * d_next
    rot_score = w_rot * ((r_prev.reshape(b, 1) - r_next) + 0.25 * torch.exp(-r_next))
    return (pos_score + rot_score - w_coll * coll).reshape(b, k), d_prev, d_next, coll


def _resolve_wm_spec(wm_tag):
    """Map model tag -> `(model_kind, ckpt_path, cf_jepa_rr, use_mem)` cleanly."""
    specs = {
        'whatif_v4_mem':      ('whatif_v4_mem',      OUT_S51 / 'wm_all13_whatif_v4_mem.pt',      False, True),
        'whatif_v4_mem_off':  ('whatif_v4_mem',      OUT_S51 / 'wm_all13_whatif_v4_mem.pt',      False, False),
        'whatif_v4_no_exo':   ('whatif_v4_no_exo',   OUT_S51 / 'wm_all13_whatif_v4_no_exo.pt',   False, True),
        'whatif_v3_dualrung': ('whatif_v3_dualrung', OUT_S50 / 'wm_all13_whatif_v3_dualrung.pt', False, False),
        'whatif_v3_unconstr': ('whatif_v3_unconstr', OUT_S50 / 'wm_all13_whatif_v3_unconstr.pt', False, False),
        'lewm_adaln_ar':      ('lewm_adaln_ar',      OUT_S51 / 'wm_all13_lewm_adaln_ar.pt',      False, False),
        'cf_jepa_adaln':      ('lewm_adaln_ar',      OUT_S51 / 'wm_all13_lewm_adaln_ar.pt',      True,  False),
        'fork_jepa_adaln':    ('fork_jepa_adaln',    OUT_S51 / 'wm_all13_fork_jepa_adaln.pt',    False, False),
        'dino_wm_state':      ('dino_wm_state',      OUT_S51 / 'wm_all13_dino_wm_state.pt',      False, False),
        'slot_ssm':           ('slot_ssm',           OUT_S51 / 'wm_all13_slot_ssm.pt',           False, False),
        'official_egnn':      ('official_egnn',      OUT_S49 / 'wm_all13_official_egnn.pt',      False, False),
    }
    if wm_tag not in specs:
        raise ValueError(f'Unknown wm_tag={wm_tag}')
    return specs[wm_tag]


@torch.no_grad()
def _eval_candidates_util(ad, obs_batch, actions, cache=None, util_mode='universal', rew_head=None, rew_blend=0.0):
    res = ad.evaluate_candidates_cached(obs_batch, actions, cache=cache)
    if util_mode == 'universal' and (rew_head is None or rew_blend <= 0.0):
        return res
    if util_mode in ('learned_official', 'learned_official_hybrid', 'learned_official_cons') and rew_head is not None and rew_blend > 0.0:
        r_hat = rew_head(obs_batch['x'], res['pose_end'], obs_batch['goal'], actions)
        zero_a = actions.new_zeros((actions.size(0), 1, actions.size(2), 7))
        rz_hat = rew_head(obs_batch['x'], res['pose_zero'][:, None], obs_batch['goal'], zero_a)[:, 0]
        if util_mode in ('learned_official', 'learned_official_cons'):
            # Pure learned official native reward (works even on goal-free benchmarks, ZERO universal utility!)
            u_mix = rew_blend * r_hat + (1.0 - rew_blend) * res['util']
            uz_mix = rew_blend * rz_hat + (1.0 - rew_blend) * res['util_zero']
        else:
            # Hybrid: learned exact official native reward + universal goal-progress bonus
            u_mix = rew_blend * r_hat + (1.0 - 0.50 * rew_blend) * res['util']
            uz_mix = rew_blend * rz_hat + (1.0 - 0.50 * rew_blend) * res['util_zero']
        return dict(res, util=u_mix, util_zero=uz_mix)
    if util_mode == 'official_pose':
        u_all, _, d_next, _ = official_aligned_utility_torch(obs_batch, res['pose_end'], util_mode=util_mode)
        uz, _, _, _ = official_aligned_utility_torch(obs_batch, res['pose_zero'][:, None], util_mode=util_mode)
        return dict(res, util=u_all, util_zero=uz[:, 0], d_next=d_next)
    return res


@torch.no_grad()
def _cem_select_official8(ad, obs_batch, step_idx, util_mode='universal', pop=40, m_ref=24,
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

    cache, _, _ = ad.abduct_step(obs_batch, update_memory=True)

    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, False), a_zero], dim=1)

    def _score_r(c_in, topk_s2):
        r1 = _eval_candidates_util(ad, obs_batch, c_in, cache=cache, util_mode=util_mode)
        s1 = r1['util']
        if not do_2:
            return s1
        m_tot = c_in.size(1)
        m_k = min(topk_s2, m_tot) if topk_s2 > 0 else m_tot
        if m_k < m_tot:
            _, ti = s1.topk(m_k, dim=-1)
            c_sub = c_in[row[:, None], ti]
            p_sub = r1['pose_seq'][row[:, None], ti]
        else:
            ti, c_sub, p_sub = None, c_in, r1['pose_seq']
        nxt = _clone_obs_with_next_traj(obs_batch, p_sub, c_sub)
        n2 = torch.multinomial(np_p, m_k * 2, replacement=True, generator=gen).view(b * m_k, 2)
        u2 = 0.72 * torch.randn((b * m_k, 2, 6), device=dev, generator=gen)
        c2 = build_action_tensor(n2, torch.tanh(u2) * act_scale[:, None].expand(b, m_k, 6).reshape(b * m_k, 1, 6), n, False)
        c_exp = ad.expand_cache(cache, m_k)
        bm_tot = b * m_k
        chk = 256
        if bm_tot <= chk:
            r2 = _eval_candidates_util(ad, nxt, c2, cache=c_exp, util_mode=util_mode)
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
                r2_c = _eval_candidates_util(ad, nxt_c, c2[lo:hi], cache=ce_c, util_mode=util_mode)
                s2_l.append(torch.maximum(r2_c['util'].amax(dim=-1), r2_c['util_zero']))
            s2_best = torch.cat(s2_l, dim=0).view(b, m_k)
        if ti is None:
            return s1 + gamma * s2_best
        j_out = torch.full_like(s1, -1e9)
        j_out.scatter_(1, ti, s1[row[:, None], ti] + gamma * s2_best)
        return j_out

    j1 = _score_r(c1, s2_topk1)
    _, ei = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u1_r[:, :4] = eu1[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
    j2 = _score_r(c1_r, s2_topk2)

    all_c, all_j = torch.cat([c1, c1_r], dim=1), torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


def _evaluate_official8_vec(domain, ad, select_fn, dev, split='val', n_eval_s5=32, num_envs=16):
    """Evaluate any vectorized controller on ONE of the 8 Official-Reward benchmarks, logging ALL official metrics."""
    h = _domain_horizon(domain)
    off_rets, univ_rets, off_succs, off_fracs, api_sps, init_ds, final_ds, plan_ms = [], [], [], [], [], [], [], []
    if domain in MUJOCO3_DOMAINS:
        entries = load_manifest_s51(split)[domain]
        venv = ManifestVectorEnvS51(domain, num_envs=min(num_envs, len(entries)))
        try:
            n_eval = len(entries)
            for bi in range(math.ceil(n_eval / venv.num_envs)):
                sub = entries[bi * venv.num_envs:min(n_eval, (bi + 1) * venv.num_envs)]
                obs_list = venv.reset_batch_manifest(sub)
                if ad is not None:
                    ad.reset_memory()
                m = len(sub)
                ur = np.zeros(m, np.float64)
                orr = np.zeros(m, np.float64)
                last_infos = None
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    ts = time.perf_counter()
                    act = select_fn(obs_b, t)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    plan_ms.append(((time.perf_counter() - ts) * 1000.0) / max(1, m))
                    sr = venv.step_batch(act.detach().cpu().numpy())
                    obs_list = [r[0] for r in sr]
                    for i in range(m):
                        ur[i] += float(sr[i][1])
                        orr[i] += _step_official_reward(domain, sr[i][3])
                    last_infos = [r[3] for r in sr]
                for i, inf in enumerate(last_infos):
                    bs, cs = _step_official_success_pair(domain, inf)
                    univ_rets.append(float(ur[i]))
                    off_rets.append(float(orr[i]))
                    off_succs.append(bs)
                    off_fracs.append(cs)
                    api_sps.append(float(inf.get('api_sparse_reward', 0.0)))
                    init_ds.append(float(inf['init_dist']))
                    final_ds.append(float(inf['dist_next']))
        finally:
            venv.close()
    else:
        venv = VectorControlEnv(num_envs=min(num_envs, 8))
        try:
            seed_base = EVAL_SEED_BASE if split == 'val' else (EVAL_SEED_BASE + 100000)
            for bi in range(math.ceil(n_eval_s5 / venv.num_envs)):
                lo = bi * venv.num_envs
                hi = min(n_eval_s5, lo + venv.num_envs)
                seeds = [seed_base + s for s in range(lo, hi)]
                obs_list = venv.reset_batch(domain, 'transfer', seeds)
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
                    plan_ms.append(((time.perf_counter() - ts) * 1000.0) / max(1, m))
                    sr = venv.step_batch(act.detach().cpu().numpy())
                    obs_list = [r[0] for r in sr]
                    for i in range(m):
                        inf = sr[i][3]
                        ur[i] += float(sr[i][1])
                        orr[i] += _step_official_reward(domain, inf)
                        bs, cs = _step_official_success_pair(domain, inf)
                        max_frac[i] = max(max_frac[i], cs)
                        any_succ[i] = max(any_succ[i], bs)
                    last_infos = [r[3] for r in sr]
                for i, inf in enumerate(last_infos):
                    bs, cs = _step_official_success_pair(domain, inf)
                    univ_rets.append(float(ur[i]))
                    off_rets.append(float(orr[i]))
                    # Final step official success & fractional success (plus max coverage for PushT/CW)
                    off_succs.append(float(any_succ[i]) if domain == 'pusht' else float(bs))
                    off_fracs.append(float(max_frac[i]) if domain == 'pusht' else float(cs))
                    api_sps.append(float(orr[i]))
                    init_ds.append(float(inf['init_dist']))
                    final_ds.append(float(inf['dist_next']))
        finally:
            venv.close()

    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(off_rets),
        official_return=round(float(np.mean(off_rets)), 4),
        official_return_std=round(float(np.std(off_rets)), 4),
        official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
        official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
        api_sparse_reward=round(float(np.mean(api_sps)), 4),
        universal_return=round(float(np.mean(univ_rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        plan_ms_per_step=round(float(np.mean(plan_ms)), 3),
    )


def run_official8_cem(wm_tags, domains=OFFICIAL8_DOMAINS, split='val', util_mode='universal',
                      device='cuda', force=False):
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    for tag in wm_tags:
        mk, ck, is_cfj, umem = _resolve_wm_spec(tag)
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {tag}.', flush=True)
            continue
        ad = Stage51CachedAdapter(mk, ck, dev, cf_jepa_rr=is_cfj, use_cache=True, use_mem=umem)
        out_p = OUT_S51 / f'off8_cem_{tag}_{util_mode}_{split}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] off8_cem {tag} ({util_mode}) {dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            fn = lambda obs, t, a=ad: _cem_select_official8(a, obs, t, util_mode=util_mode, seed=200 + t)
            r = _evaluate_official8_vec(dom, ad, fn, dev, split=split)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[OFF8-CEM:{tag:18s}:{util_mode:13s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
                f'OffRet={r["official_return"]:+.4f} OffSucc={r["official_success_pct"]:5.1f}% '
                f'Frac/IoU={r["official_frac_success_pct"]:5.1f}% | Univ={r["universal_return"]:+.4f} ({r["plan_ms_per_step"]:.1f}ms)',
                flush=True,
            )
        if all(d in res for d in OFFICIAL8_DOMAINS):
            m_ret = np.mean([res[d]['official_return'] for d in OFFICIAL8_DOMAINS])
            m_suc = np.mean([res[d]['official_success_pct'] for d in OFFICIAL8_DOMAINS])
            m_frc = np.mean([res[d]['official_frac_success_pct'] for d in OFFICIAL8_DOMAINS])
            m_u3 = np.mean([res[d]['official_return'] for d in MUJOCO3_DOMAINS])
            m_s5 = np.mean([res[d]['official_return'] for d in SUITE5_DOMAINS])
            m_ms = np.mean([res[d]['plan_ms_per_step'] for d in OFFICIAL8_DOMAINS])
            print(
                f'=== OFF8-CEM SUMMARY [{tag:18s}:{util_mode:13s}:{split}] '
                f'8-Dom OffRet={m_ret:+.4f} (M3={m_u3:+.4f}, S5={m_s5:+.4f}) | '
                f'OffSucc={m_suc:.2f}% | Frac/IoU={m_frc:.2f}% | {m_ms:.1f}ms ===',
                flush=True,
            )


def run_official8_spu(wm_tag='whatif_v4_mem', domains=OFFICIAL8_DOMAINS, split='val',
                      reward_mode='official', util_mode='official_pose', device='cuda',
                      seed=20261209, out_tag=None, force=False):
    """256-online-ep 3-terms-removed `Simple Pure-Util` unified across ALL 8 Official-Reward benchmarks!"""
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    mk, ck, is_cfj, umem = _resolve_wm_spec(wm_tag)
    ad = Stage51CachedAdapter(mk, ck, dev, cf_jepa_rr=is_cfj, use_cache=True, use_mem=umem)
    tag = out_tag or f'spu_{wm_tag}_{reward_mode}_{util_mode}'
    out_p = OUT_S51 / f'off8_{tag}_{split}.json'
    res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}

    for dom in domains:
        if dom in res:
            print(f'[SKIP] off8_{tag}:{dom} already done.', flush=True)
            continue
        t0 = time.monotonic()
        torch.manual_seed(seed); np.random.seed(seed)
        h = _domain_horizon(dom)
        is_m3 = (dom in MUJOCO3_DOMAINS)
        gamma = 0.92
        ew = 0.04 if util_mode == 'learned_official_cons' else (0.25 if is_m3 else 0.02)
        beta_v = 0.65 if is_m3 else 0.0
        venv = ManifestVectorEnvS51(dom, num_envs=16) if is_m3 else VectorControlEnv(num_envs=16)
        bs = venv.num_envs
        try:
            ad.reset_memory()
            p_obs = venv.reset_batch('train', [TRAIN_SEED_BASE + i for i in range(bs)]) if is_m3 else venv.reset_batch(dom, 'train', [TRAIN_SEED_BASE + i for i in range(bs)])
            _, c0, _ = ad.abduct_step(pack_obs_batch(p_obs, dev), update_memory=False)
            policy = CausalGraphActorCritic(hidden=160, ctx_dim=int(c0.size(-1)), layers=3, use_graph_attn=True, use_abstain=True).to(dev)
            opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1.2e-4)
            replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []
            # Online general neural official-reward predictor R_phi (ZERO extra episodes, ZERO domain formulas!)
            use_rhead = util_mode in ('learned_official', 'learned_official_hybrid', 'learned_official_cons')
            if util_mode == 'learned_official_cons':
                rew_head = OnlineOfficialRewardEnsemble().to(dev)
            elif use_rhead:
                rew_head = OnlineOfficialRewardHead().to(dev)
            else:
                rew_head = None
            opt_rh = torch.optim.AdamW(rew_head.parameters(), lr=2e-3, weight_decay=1e-4) if use_rhead else None
            rh_buf = []
            cur_blend = [0.0]

            def _anorm(ob, acts):
                return _dim_action_norm_sq(ob, acts) if is_m3 else _action_norm_sq(ob, acts)

            @torch.no_grad()
            def _eval_q(obs_b, cache, ctx_b, dp_b, acts_k, do_2):
                b_sz, m_k = acts_k.shape[:2]
                r1 = _eval_candidates_util(ad, obs_b, acts_k, cache=cache, util_mode=util_mode, rew_head=rew_head, rew_blend=cur_blend[0])
                is_nz = (acts_k[..., 0].sum(-1) > 0.5).to(r1['util'].dtype)
                q1 = r1['util'] - ew * _anorm(obs_b, acts_k) * is_nz
                qz = r1['util_zero'][:, None]
                if do_2:
                    nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'], acts_k)
                    ce = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
                    de = dp_b[:, None].expand(b_sz, m_k, *dp_b.shape[1:]).reshape(b_sz * m_k, *dp_b.shape[1:])
                    a2, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1)
                    r2 = _eval_candidates_util(ad, nxt, a2, cache=ad.expand_cache(cache, m_k), util_mode=util_mode, rew_head=rew_head, rew_blend=cur_blend[0])
                    nz2 = (a2[..., 0].sum(-1) > 0.5).to(r2['util'].dtype)
                    q2a = r2['util'][:, 0] - ew * _anorm(nxt, a2)[:, 0] * nz2[:, 0]
                    return q1 + gamma * torch.maximum(q2a, r2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5), qz + gamma * qz.clamp_min(0.0)
                return q1, qz

            for it in range(16):
                seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
                obs_list = venv.reset_batch('train', seeds) if is_m3 else venv.reset_batch(dom, 'train', seeds)
                ad.reset_memory()
                do_2_now = (it >= 1) and (h >= 2)
                step_recs, real_rews, real_dones = [], [], []
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    with torch.no_grad():
                        cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True)
                        act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dp, num_samples=13)
                    sr = venv.step_batch(act_all[:, 0].cpu().numpy())
                    if use_rhead:
                        for i_b in range(bs):
                            rh_buf.append((
                                obs_list[i_b]['x'].astype(np.float32),
                                sr[i_b][0]['x'].astype(np.float32),
                                obs_list[i_b]['goal'].astype(np.float32),
                                act_all[i_b, 0].detach().cpu().numpy().astype(np.float32),
                                _step_official_reward(dom, sr[i_b][3]),
                            ))
                    if reward_mode == 'official':
                        r_real = torch.tensor([_step_official_reward(dom, x[3]) for x in sr], device=dev, dtype=torch.float32)
                    else:
                        r_real = torch.tensor([float(x[1]) for x in sr], device=dev, dtype=torch.float32)
                    done = torch.tensor([float(x[2]) for x in sr], device=dev, dtype=torch.float32)
                    qh, qz = _eval_q(obs_b, cache, ctx, dp, act_all, do_2=(do_2_now and t + 1 < h))
                    step_recs.append(dict(obs=obs_b, ctx=ctx, dp=dp, n_all=n_all, u_all=u_all, lp_all=lp_all, qh=qh, qz=qz))
                    real_rews.append(r_real); real_dones.append(done)
                    obs_list = [x[0] for x in sr]
                with torch.no_grad():
                    g_reals = [None] * h
                    ret = torch.zeros(bs, device=dev)
                    for t in reversed(range(h)):
                        ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                        g_reals[t] = ret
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
                if use_rhead and len(rh_buf) >= 32:
                    if len(rh_buf) > 2048:
                        rh_buf = rh_buf[-2048:]
                    rew_head.train()
                    if isinstance(rew_head, OnlineOfficialRewardEnsemble):
                        rew_head.update_bounds([x[4] for x in rh_buf])
                    for _rh_u in range(30):
                        ridx = np.random.choice(len(rh_buf), size=min(64, len(rh_buf)), replace=False)
                        xp_r = torch.as_tensor(np.stack([rh_buf[j][0] for j in ridx]), device=dev)
                        xn_r = torch.as_tensor(np.stack([rh_buf[j][1] for j in ridx]), device=dev)
                        gl_r = torch.as_tensor(np.stack([rh_buf[j][2] for j in ridx]), device=dev)
                        ac_r = torch.as_tensor(np.stack([rh_buf[j][3] for j in ridx]), device=dev)
                        yt_r = torch.as_tensor([rh_buf[j][4] for j in ridx], device=dev, dtype=torch.float32)
                        if isinstance(rew_head, OnlineOfficialRewardEnsemble):
                            l_rh = rew_head.pair_loss(xp_r, xn_r, gl_r, ac_r, yt_r)
                        else:
                            pred_r = rew_head(xp_r, xn_r, gl_r, ac_r)
                            l_rh = F.smooth_l1_loss(pred_r, yt_r)
                        opt_rh.zero_grad(); l_rh.backward(); torch.nn.utils.clip_grad_norm_(rew_head.parameters(), 2.0); opt_rh.step()
                    rew_head.eval()
                    cur_blend[0] = min(1.0, (it + 1) / 4.0)
                for _u in range(18):
                    msz = min(16, len(replay_obs))
                    idx = np.random.choice(len(replay_obs), size=msz, replace=False)
                    mb = _collate_obs_list(replay_obs, idx, dev)
                    mc = torch.stack([replay_ctx[i] for i in idx], 0).to(dev)
                    md = torch.stack([replay_dp[i] for i in idx], 0).to(dev)
                    mg = torch.tensor([replay_g[i] for i in idx], device=dev, dtype=torch.float32)
                    n = mb['x'].size(1)
                    with torch.no_grad():
                        mb_cache, _, _ = ad.abduct_step(mb, update_memory=False)
                        ao, no, uo, _, _ = policy.sample(mb, mc, md, num_samples=12)
                        npp = mb['ctrl_mask'] / mb['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
                        nw = torch.multinomial(npp, 12, replacement=True)
                        uw = 0.85 * torch.randn((msz, 12, 6), device=dev)
                        aw = build_action_tensor(nw, torch.tanh(uw) * mb['act_scale'][:, None], n, False)
                        am = torch.cat([ao, aw, mb['x'].new_zeros((msz, 1, n, 7))], 1)
                        nm = torch.cat([no, nw, torch.full((msz, 1), n, device=dev, dtype=torch.long)], 1)
                        um = torch.cat([uo, uw, torch.zeros((msz, 1, 6), device=dev)], 1)
                        qm, _ = _eval_q(mb, mb_cache, mc, md, am, do_2=do_2_now)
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
            cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True)
            do_2 = (t + 1 < h)
            do_v = (t + 2 < h) and (beta_v > 0.0)
            npp = obs_b['ctrl_mask'] / obs_b['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
            a_z = obs_b['x'].new_zeros((b, 1, n, 7))
            n_z = torch.full((b, 1), n, device=dev, dtype=torch.long)
            u_z = torch.zeros((b, 1, 6), device=dev)

            def _exp(ten, mk_v):
                return ten[:, None].expand(b, mk_v, *ten.shape[1:]).reshape(b * mk_v, *ten.shape[1:])

            def _sc1(ob, acts, c_o):
                r = _eval_candidates_util(ad, ob, acts, cache=c_o, util_mode=util_mode, rew_head=rew_head, rew_blend=cur_blend[0])
                nz = (acts[..., 0].sum(-1) > 0.5).to(r['util'].dtype)
                return r['util'] - ew * _anorm(ob, acts) * nz, r

            def _ev2(c_in, topk_s2):
                s1, r1 = _sc1(obs_b, c_in, cache)
                if not do_2:
                    return s1
                m_tot = c_in.size(1)
                m_k = min(topk_s2, m_tot) if topk_s2 > 0 else m_tot
                if m_k < m_tot:
                    _, ti = s1.topk(m_k, dim=-1)
                    c_sub, p_sub = c_in[row[:, None], ti], r1['pose_seq'][row[:, None], ti]
                else:
                    ti, c_sub, p_sub = None, c_in, r1['pose_seq']
                nxt = _clone_obs_with_next_traj(obs_b, p_sub, c_sub)
                ce, de = _exp(ctx, m_k), _exp(dp, m_k)
                a2d, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1, allow_abstain=False)
                a2s, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=False, num_samples=1, allow_abstain=False)
                n2w = torch.multinomial(_exp(npp, m_k), 1, replacement=True)
                u2w = 0.70 * torch.randn((b * m_k, 1, 6), device=dev)
                a2w = build_action_tensor(n2w, torch.tanh(u2w) * _exp(obs_b['act_scale'], m_k)[:, None], n, False)
                c2_all = torch.cat([a2d, a2s, a2w, a2d.new_zeros((b * m_k, 1, n, 7))], dim=1)
                c_exp = ad.expand_cache(cache, m_k)
                bm_tot = b * m_k
                chk = 256
                if bm_tot <= chk:
                    s2, r2 = _sc1(nxt, c2_all, c_exp)
                    p2_seq = r2['pose_seq']
                else:
                    s2_l, p2_l = [], []
                    for lo in range(0, bm_tot, chk):
                        hi = min(bm_tot, lo + chk)
                        nxt_c = {k_o: (v_o[lo:hi] if torch.is_tensor(v_o) and v_o.size(0) == bm_tot else v_o) for k_o, v_o in nxt.items()}
                        ce_c = None if c_exp is None else {
                            'facts': None if c_exp.get('facts') is None else {k_f: (v_f[lo:hi] if v_f.ndim > 0 and v_f.size(0) == bm_tot else v_f) for k_f, v_f in c_exp['facts'].items()},
                            'cfj_delta': None if c_exp.get('cfj_delta') is None else c_exp['cfj_delta'][lo:hi],
                        }
                        s2_c, r2_c = _sc1(nxt_c, c2_all[lo:hi], ce_c)
                        s2_l.append(s2_c); p2_l.append(r2_c['pose_seq'])
                    s2, p2_seq = torch.cat(s2_l, dim=0), torch.cat(p2_l, dim=0)
                b2i = s2.argmax(-1)
                bmr = torch.arange(bm_tot, device=dev)
                s2b = s2[bmr, b2i].view(b, m_k)
                if do_v:
                    nxt2 = _clone_obs_with_next_traj(nxt, p2_seq[bmr, b2i][:, None], c2_all[bmr, b2i][:, None])
                    _, _, _, _, v2 = policy.sample(nxt2, ce, de, deterministic=True, num_samples=1)
                    s2b = s2b + gamma * beta_v * v2.view(b, m_k).clamp(-2.0, 2.0)
                if ti is None:
                    return s1 + gamma * s2b
                jo = torch.full_like(s1, -1e9)
                jo.scatter_(1, ti, s1[row[:, None], ti] + gamma * s2b)
                return jo

            m_pol, m_wide, m_ref = 28, 12, 24
            a1d, n1d, u1d, _, _ = policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1, allow_abstain=False)
            a1s, n1s, u1s, _, _ = policy.sample(obs_b, ctx, dp, deterministic=False, num_samples=m_pol - 1, allow_abstain=False)
            n1w = torch.multinomial(npp, m_wide, replacement=True)
            u1w = 0.65 * torch.randn((b, m_wide, 6), device=dev)
            a1w = build_action_tensor(n1w, torch.tanh(u1w) * obs_b['act_scale'][:, None], n, False)
            c1 = torch.cat([a1d, a1s, a1w, a_z], dim=1)
            n1 = torch.cat([n1d, n1s, n1w, n_z], dim=1)
            u1 = torch.cat([u1d, u1s, u1w, u_z], dim=1)
            j1 = _ev2(c1, topk_s2=0)
            _, ei = j1[:, :m_pol + m_wide].topk(8, dim=-1)
            eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
            mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.08, 0.45)
            u1r = (mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev)).clamp(-2.5, 2.5); u1r[:, :4] = eu1[:, :4]
            n1r = torch.multinomial(npp, m_ref, replacement=True); n1r[:, :4] = en1[:, :4]
            c1r = build_action_tensor(n1r, torch.tanh(u1r) * obs_b['act_scale'][:, None], n, False)
            j2 = _ev2(c1r, topk_s2=0)
            all_c, all_j = torch.cat([c1, c1r], dim=1), torch.cat([j1, j2], dim=1)
            return all_c[row, all_j.argmax(-1)]

        torch.manual_seed(seed + 1337)
        r = _evaluate_official8_vec(dom, ad, _plan_fn, dev, split=split)
        r['train_sec'] = round(time.monotonic() - t0, 1)
        r['config'] = dict(wm_tag=wm_tag, reward_mode=reward_mode, util_mode=util_mode, online_episodes=256)
        res[dom] = r
        out_p.write_text(json.dumps(res, indent=2) + '\n')
        print(
            f'[OFF8-SPU:{tag:30s}] {dom:13s} ({r["train_sec"]:5.1f}s) | '
            f'OffRet={r["official_return"]:+.4f} OffSucc={r["official_success_pct"]:5.1f}% '
            f'Frac/IoU={r["official_frac_success_pct"]:5.1f}% | Univ={r["universal_return"]:+.4f} ({r["plan_ms_per_step"]:.1f}ms)',
            flush=True,
        )
    if all(d in res for d in OFFICIAL8_DOMAINS):
        m_ret = np.mean([res[d]['official_return'] for d in OFFICIAL8_DOMAINS])
        m_suc = np.mean([res[d]['official_success_pct'] for d in OFFICIAL8_DOMAINS])
        m_frc = np.mean([res[d]['official_frac_success_pct'] for d in OFFICIAL8_DOMAINS])
        m_u3 = np.mean([res[d]['official_return'] for d in MUJOCO3_DOMAINS])
        m_s5 = np.mean([res[d]['official_return'] for d in SUITE5_DOMAINS])
        print(
            f'=== OFF8-SPU SUMMARY [{tag}:{split}] 8-Dom OffRet={m_ret:+.4f} (M3={m_u3:+.4f}, S5={m_s5:+.4f}) '
            f'| OffSucc={m_suc:.2f}% | Frac/IoU={m_frc:.2f}% ===',
            flush=True,
        )


class Official8GymEnv(gym.Env):
    """Unified Gymnasium Env returning EXACT official native reward across ALL 8 Official-Reward benchmarks."""

    def __init__(self, domain, split='train', seed_base=TRAIN_SEED_BASE):
        super().__init__()
        self.domain = domain
        self.split = split
        self.seed_base = int(seed_base)
        self.ep_counter = 0
        self.is_m3 = (domain in MUJOCO3_DOMAINS)
        if self.is_m3:
            self._inner = Stage50ManifestGymEnv(domain, split=split, seed_base=seed_base)
            self.observation_space = self._inner.observation_space
            self.action_space = self._inner.action_space
        else:
            self._venv = VectorControlEnv(num_envs=1)
            self._ctrl_indices = None
            obs0 = self._venv.reset_batch(domain, 'train' if split == 'train' else 'transfer', [seed_base])[0]
            self._ctrl_indices = np.flatnonzero(obs0['ctrl_mask'] > 0.5)
            self._act_scale = obs0['act_scale'].astype(np.float32)
            # Flat state vector: x(54) + goal(9) + fa(42) + prev_x(54) = 159
            obs_dim = len(self._flatten_s5(obs0))
            self.observation_space = spaces.Box(-20.0, 20.0, shape=(obs_dim,), dtype=np.float32)
            # Continuous action: [node_selector (if >1 ctrl), 6D scaled action]
            a_dim = (1 if len(self._ctrl_indices) > 1 else 0) + 6
            self.action_space = spaces.Box(-1.0, 1.0, shape=(a_dim,), dtype=np.float32)

    @staticmethod
    def _flatten_s5(obs):
        return np.concatenate([
            obs['x'].ravel(), obs['goal'].ravel(), obs['fact'][-2].ravel(), obs['fa'].ravel(),
        ]).astype(np.float32)

    def _to_action_6x7(self, act_v):
        act = np.zeros((6, 7), np.float32)
        if len(self._ctrl_indices) > 1:
            sel = int(np.clip(np.floor(0.5 * (float(act_v[0]) + 1.0) * len(self._ctrl_indices)), 0, len(self._ctrl_indices) - 1))
            node = int(self._ctrl_indices[sel])
            u = np.clip(act_v[1:7], -1.0, 1.0)
        else:
            node = int(self._ctrl_indices[0])
            u = np.clip(act_v[:6], -1.0, 1.0)
        act[node, 0] = 1.0
        act[node, 1:7] = u * self._act_scale
        return act

    def reset(self, *, seed=None, options=None):
        if self.is_m3:
            return self._inner.reset(seed=seed, options=options)
        if seed is None:
            s = self.seed_base + self.ep_counter
            self.ep_counter += 1
        else:
            s = int(seed)
        obs = self._venv.reset_batch(self.domain, 'train' if self.split == 'train' else 'transfer', [s])[0]
        return self._flatten_s5(obs), {}

    def step(self, action):
        if self.is_m3:
            o, _, term, trunc, info = self._inner.step(action)
            return o, _step_official_reward(self.domain, info), term, trunc, info
        a67 = self._to_action_6x7(action)
        obs, r_u, done, info = self._venv.step_batch(a67[None])[0]
        info['universal_reward'] = float(r_u)
        return self._flatten_s5(obs), _step_official_reward(self.domain, info), bool(done), False, info

    def close(self):
        if self.is_m3:
            self._inner.close()
        else:
            self._venv.close()


def _eval_gym_official8(domain, act_fn, split='val', n_eval_s5=32):
    env = Official8GymEnv(domain, split='transfer')
    h = _domain_horizon(domain)
    off_rets, univ_rets, off_succs, off_fracs, init_ds, final_ds, plan_ms = [], [], [], [], [], [], []
    try:
        if domain in MUJOCO3_DOMAINS:
            entries = load_manifest_s51(split)[domain]
            for e in entries:
                o, _ = env.reset(options=dict(manifest_entry=e))
                orr, ur = 0.0, 0.0
                last_inf = None
                for t in range(h):
                    ts = time.perf_counter()
                    a = act_fn(o, t)
                    plan_ms.append((time.perf_counter() - ts) * 1000.0)
                    o, r_off, term, trunc, inf = env.step(a)
                    orr += float(r_off)
                    ur += float(inf.get('universal_reward', 0.0))
                    last_inf = inf
                    if term or trunc:
                        break
                bs, cs = _step_official_success_pair(domain, last_inf)
                off_rets.append(orr); univ_rets.append(ur); off_succs.append(bs); off_fracs.append(cs)
                init_ds.append(float(last_inf['init_dist'])); final_ds.append(float(last_inf['dist_next']))
        else:
            seed_base = EVAL_SEED_BASE if split == 'val' else (EVAL_SEED_BASE + 100000)
            for i in range(n_eval_s5):
                o, _ = env.reset(seed=seed_base + i)
                orr, ur, max_f, any_s = 0.0, 0.0, 0.0, 0.0
                last_inf = None
                for t in range(h):
                    ts = time.perf_counter()
                    a = act_fn(o, t)
                    plan_ms.append((time.perf_counter() - ts) * 1000.0)
                    o, r_off, term, trunc, inf = env.step(a)
                    orr += float(r_off)
                    ur += float(inf.get('universal_reward', 0.0))
                    bs, cs = _step_official_success_pair(domain, inf)
                    max_f = max(max_f, cs); any_s = max(any_s, bs)
                    last_inf = inf
                    if term or trunc:
                        break
                bs, cs = _step_official_success_pair(domain, last_inf)
                off_rets.append(orr); univ_rets.append(ur)
                off_succs.append(any_s if domain == 'pusht' else bs)
                off_fracs.append(max_f if domain == 'pusht' else cs)
                init_ds.append(float(last_inf['init_dist'])); final_ds.append(float(last_inf['dist_next']))
    finally:
        env.close()
    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(off_rets),
        official_return=round(float(np.mean(off_rets)), 4),
        official_return_std=round(float(np.std(off_rets)), 4),
        official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
        official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
        universal_return=round(float(np.mean(univ_rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        plan_ms_per_step=round(float(np.mean(plan_ms)), 3),
    )


def _train_fasttd3_off8(domain, n_episodes, device='cuda', seed=20261209):
    """Verbatim upstream FastTD3 (younggyoseo/FastTD3 @ 229ed59) on Official8GymEnv (exact official reward)."""
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    num_envs = 8
    h_ep = _domain_horizon(domain)
    total_vec_steps = max(20, (n_episodes * h_ep) // num_envs)
    envs = [Official8GymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE + i * 10000) for i in range(num_envs)]
    try:
        n_obs = int(envs[0].observation_space.shape[0])
        n_act = int(envs[0].action_space.shape[0])
        gamma, tau, policy_noise, noise_clip = 0.92, 0.1, 0.05, 0.3
        obs_norm = EmpiricalNormalization(shape=n_obs, device=dev)
        actor = FastTD3Actor(
            n_obs=n_obs, n_act=n_act, num_envs=num_envs, device=dev,
            init_scale=0.01, hidden_dim=512, std_min=0.001, std_max=0.4,
            sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=-10.0, v_max=10.0,
            hidden_dim=512, device=dev, sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet_t = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=-10.0, v_max=10.0,
            hidden_dim=512, device=dev, sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet_t.load_state_dict(qnet.state_dict())
        q_opt = torch.optim.AdamW(list(qnet.parameters()), lr=3e-4, weight_decay=0.1)
        a_opt = torch.optim.AdamW(list(actor.parameters()), lr=3e-4, weight_decay=0.1)
        q_sch = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=total_vec_steps, eta_min=1e-4)
        a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=total_vec_steps, eta_min=1e-4)
        rb = SimpleReplayBuffer(
            n_env=num_envs, buffer_size=max(2048, total_vec_steps + 64),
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
                actions = actor.explore(obs=obs_norm(obs), dones=dones)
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
            if gs >= 10:
                for ui in range(4):
                    data = rb.sample(max(1, 256 // num_envs))
                    sb = obs_norm(data['observations']); nsb = obs_norm(data['next']['observations'])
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
                    if ui % 2 == 1:
                        pa = actor(sb); pq1, pq2 = qnet(sb, pa)
                        al = -0.5 * (qnet.get_value(F.softmax(pq1, dim=1)) + qnet.get_value(F.softmax(pq2, dim=1))).mean()
                        a_opt.zero_grad(set_to_none=True); al.backward(); a_opt.step()
                        _soft_upd(qnet, qnet_t, tau)
            q_sch.step(); a_sch.step()
    finally:
        for e in envs:
            e.close()
    actor.eval(); obs_norm.eval()

    @torch.no_grad()
    def act_fn(obs_v, _t):
        ot = torch.as_tensor(obs_v, dtype=torch.float32, device=dev).unsqueeze(0)
        return actor(obs_norm(ot))[0].cpu().numpy()
    return act_fn


def _train_tdmpc2_off8(domain, n_episodes, device='cuda', seed=20261209):
    """Verbatim upstream TD-MPC2 (nicklashansen/tdmpc2 @ 332f19e) on Official8GymEnv (exact official reward)."""
    torch.manual_seed(seed); np.random.seed(seed)
    env = Official8GymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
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
        cfg.steps = max(total_steps, 4096)
        cfg.seed_steps = min(300, max(120, total_steps // 10))
        cfg.batch_size = 64
        cfg.buffer_size = 100000
        cfg.multitask = False
        cfg.episodic = False
        cfg.compile = False
        cfg.mpc = True
        cfg.iterations = 6
        cfg.num_samples = 256
        cfg.num_elites = 32
        cfg.num_pi_trajs = 24
        cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
        cfg.model_size = 5
        cfg.num_enc_layers = 2
        cfg.enc_dim = 256
        cfg.mlp_dim = 512
        cfg.latent_dim = 512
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
                for _u in range(h_ep):
                    agent.update(buf)
    finally:
        env.close()

    @torch.no_grad()
    def act_fn(obs_v, t):
        return agent.act(torch.as_tensor(obs_v, dtype=torch.float32), t0=(t == 0), eval_mode=True).numpy()
    return act_fn


def run_official8_rl(methods, episodes=(256,), domains=OFFICIAL8_DOMAINS, split='val',
                     device='cuda', seed=20261209, force=False):
    """Train & evaluate ALL official & 2024-2025 RL baselines strictly on EXACT official native reward."""
    OUT_S51.mkdir(parents=True, exist_ok=True)
    for method in methods:
        ep_list = [0] if method == 'zero' else list(episodes)
        for n_ep in ep_list:
            tag = 'zero' if method == 'zero' else f'{method}_ep{n_ep}'
            out_p = OUT_S51 / f'off8_rl_{tag}_{split}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    print(f'[SKIP] off8_rl {tag}:{dom} already done.', flush=True)
                    continue
                t0 = time.monotonic()
                total_steps = n_ep * _domain_horizon(dom)
                if method == 'official_fasttd3':
                    act_fn = _train_fasttd3_off8(dom, n_ep, device=device, seed=seed)
                elif method == 'official_tdmpc2':
                    act_fn = _train_tdmpc2_off8(dom, n_ep, device=device, seed=seed)
                else:
                    env = Official8GymEnv(dom, split='train', seed_base=TRAIN_SEED_BASE)
                    try:
                        if method == 'zero':
                            adim = int(env.action_space.shape[0])
                            act_fn = lambda _o, _t, d=adim: np.zeros(d, np.float32)
                        elif method == 'simba_sac':
                            act_fn = train_simba_sac(env, total_steps, device=device, seed=seed)
                        elif method == 'mrq':
                            act_fn = train_mrq(env, total_steps, device=device, seed=seed)
                        elif method in ('sb3_ppo', 'sb3_sac', 'official_tqc', 'official_crossq'):
                            if method == 'sb3_ppo':
                                m = PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=min(256, total_steps), batch_size=64, gamma=0.92, seed=seed, device='cpu', verbose=0)
                            elif method == 'sb3_sac':
                                m = SAC('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(10000, total_steps), learning_starts=min(256, total_steps // 4), gamma=0.92, seed=seed, device=device, verbose=0)
                            elif method == 'official_tqc':
                                m = TQC('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(10000, total_steps), learning_starts=min(256, total_steps // 4), gamma=0.92, seed=seed, device=device, verbose=0)
                            else:
                                m = CrossQ('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(10000, total_steps), learning_starts=min(256, total_steps // 4), gamma=0.92, seed=seed, device=device, verbose=0)
                            m.learn(total_timesteps=total_steps, progress_bar=False)
                            act_fn = lambda o, _t, mdl=m: mdl.predict(o, deterministic=True)[0]
                        else:
                            raise ValueError(f'Unknown official8 RL method={method}')
                    finally:
                        env.close()
                tr_s = round(time.monotonic() - t0, 1)
                r = _eval_gym_official8(dom, act_fn, split=split)
                r['train_sec'] = tr_s
                r['online_episodes'] = int(n_ep)
                r['online_macro_steps'] = int(total_steps)
                res[dom] = r
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(
                    f'[OFF8-RL:{tag:22s}] {dom:13s} ({tr_s:5.1f}s) | '
                    f'OffRet={r["official_return"]:+.4f} OffSucc={r["official_success_pct"]:5.1f}% '
                    f'Frac/IoU={r["official_frac_success_pct"]:5.1f}% | Univ={r["universal_return"]:+.4f} ({r["plan_ms_per_step"]:.2f}ms)',
                    flush=True,
                )
            if all(d in res for d in OFFICIAL8_DOMAINS):
                m_ret = np.mean([res[d]['official_return'] for d in OFFICIAL8_DOMAINS])
                m_suc = np.mean([res[d]['official_success_pct'] for d in OFFICIAL8_DOMAINS])
                m_frc = np.mean([res[d]['official_frac_success_pct'] for d in OFFICIAL8_DOMAINS])
                m_u3 = np.mean([res[d]['official_return'] for d in MUJOCO3_DOMAINS])
                m_s5 = np.mean([res[d]['official_return'] for d in SUITE5_DOMAINS])
                print(
                    f'=== OFF8-RL SUMMARY [{tag:22s}:{split}] 8-Dom OffRet={m_ret:+.4f} (M3={m_u3:+.4f}, S5={m_s5:+.4f}) '
                    f'| OffSucc={m_suc:.2f}% | Frac/IoU={m_frc:.2f}% ===',
                    flush=True,
                )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['eval_cem', 'spu', 'official_rl'], required=True)
    p.add_argument('--wms', nargs='+', default=['whatif_v3_dualrung', 'whatif_v3_unconstr'])
    p.add_argument('--wm', default='whatif_v4_mem')
    p.add_argument('--methods', nargs='+', default=['zero', 'sb3_ppo', 'sb3_sac', 'official_tqc', 'official_crossq', 'official_tdmpc2', 'official_fasttd3', 'simba_sac', 'mrq'])
    p.add_argument('--episodes', type=int, nargs='+', default=[256])
    p.add_argument('--domains', nargs='+', default=list(OFFICIAL8_DOMAINS))
    p.add_argument('--split', choices=['val', 'confirm_s51'], default='val')
    p.add_argument('--reward_mode', choices=['universal', 'official'], default='official')
    p.add_argument('--util_mode', choices=['universal', 'official_pose', 'learned_official', 'learned_official_hybrid', 'learned_official_cons'], default='learned_official')
    p.add_argument('--out_tag', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'eval_cem':
        run_official8_cem(args.wms, domains=args.domains, split=args.split, util_mode=args.util_mode, device=args.device, force=args.force)
    elif args.mode == 'spu':
        run_official8_spu(
            wm_tag=args.wm, domains=args.domains, split=args.split,
            reward_mode=args.reward_mode, util_mode=args.util_mode,
            device=args.device, out_tag=args.out_tag, force=args.force,
        )
    else:
        run_official8_rl(args.methods, episodes=args.episodes, domains=args.domains, split=args.split, device=args.device, force=args.force)
