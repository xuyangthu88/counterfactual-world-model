"""Stage 65n Controller Suite (`ctrl_s65n.py`):
Items 3 & 4 using Latest 6-Step Real Causal History Checkpoint (`wm_s65m_t4_hist6_actor_abd_20k_s6501.pt`)
with Real 6-Step Rolling History Buffer & Genuine `torch.cuda.CUDAGraph` Rollout Acceleration.

Strictly isolated under `whatif/stage65n_hist6_pwsb_ctrl/` and `results/stage65n_hist6_pwsb_ctrl/`:
  - NEVER defaults to legacy 5k `b1_canon`! Strictly loads and verifies `t4_hist6_actor_abd_20k`
    (`hist_steps=6`, `steps=20000`, `best_step=18000`, SHA-256 verified at load time).
  - Maintains a GENUINE 6-step rolling real history buffer (`RollingHist6BufferS65N`, 7 frames / 6 real consecutive
    transitions + exact `hist_valid` mask, ZERO duplicate frames!) during live closed-loop P1 / P2 / P3 execution.
  - Enables genuine `torch.cuda.CUDAGraph` batched rollout acceleration (`CUDAGraphRolloutEngineS65N`) with
    verified numerical parity vs eager, shape guard, explicit graceful eager fallback (never fakes enablement!),
    and full capture/speedup telemetry in every output JSON.
  - Enforces authoritative P3 user directive across ALL P3 arms:
      * Solver: `whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l.solve_clean_ac_mpc_v2` (GMM-CEM v2, K=3,
        `sampling_center='warm'`, `reg_center='brake'`, `reg_lambda=0.02`, `n_prior_rollouts=16`,
        unified symmetric `J = S - R`, hard training-coverage cap `H_eff + L_eff <= 5`).
      * E4 REMOVED (`kappa_gate == 0.0` strictly asserted; E4 = fixed uncalibrated predicted-gain safety threshold
        `kappa_gate > 0` from Stage 65i, while retaining E2 symmetric anchors `use_anchors=True` and E3 `reg_lambda=0.02`).
      * 6B Dual-Buffer De-Dilution (`DualEpisodeBufferS65M`, `online_ratio=0.85`, `offline_prefill_roots=1024`,
        `diluted_legacy_single_buf=False`).
      * Default `L` (`use_hold_tail=True`, `P3_HORIZON_TAIL_S65F` capped by `H_eff + L_eff <= 5`, NEVER silently changed to `L=0`!).
      * Per-domain independent online critic/prior training (NEVER claiming 8-domain joint training!).

Five Authoritative Control Arms (all global paper protocols, NOT Task 5 local aliases):
  1. `p1_hist6_gmmv2`: Global Protocol 1 (8 domains x 50 eps, `P=300, E=30, I=6/pusht=8`, `H+L<=5`).
  2. `p2_hist6_gmmv2`: Global Protocol 2 (8 domains x 48 events, `P=256, E=32, I=4`, `H=1, L=0`, fresh `t4_hist6`
     val residual calibration + `F1'` cache-surgery retry re-abduction via `abduct_posthoc_factual_cache_s65m`).
  3. `p3_hist6_noE4_6B_Ldef_on20k`: Global Protocol 3 (8 domains x `n_eval=32`, `20,000` native steps/dom, `4,000`
     updates/dom, `P=128, E=16, I=4`, GMMv2 no-E4 + 6B + default `L`).
  4. `p3_hist6_p1budget_noE4_6B_Ldef_on20k`: Item 4a — Global Protocol 3 with comparable per-block planner search
     budget aligned to P1 (`P=300, E=30, I=6/pusht=8`, keeping `20,000` native steps/dom, `4,000` updates/dom,
     GMMv2 no-E4 + 6B + default `L`).
  5. `p3_hist6_noE4_6B_Ldef_on50k`: Item 4b — Global Protocol 3 with `50,000` native steps/dom (`10,000` updates/dom,
     keeping `P=128, E=16, I=4`, GMMv2 no-E4 + 6B + default `L`, with per-domain checkpoint/resume).
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots, extract_achieved_goal_blocks_torch
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage64.eval_3protocols_s64 import _subgoal_reached
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OFFICIAL_NATIVE_MAX_STEPS_S65D,
    ONLINE_TRAIN_SEED_BASE_S65D,
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
)
from whatif.stage65d.eval_control_aligned_s65d import (
    _active_pos_dims_s65d,
    _compute_cohort_factual_std_s65d,
    _rms_std_dist_s65d,
    _safe_mean_complete_and_all as _agg_comp,
    restore_env_s65d,
)
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    DistilledPriorPolicyS65F,
    P3_HORIZON_TAIL_S65F,
    ResidualTerminalValueS65F,
    native_score_s65f,
    p1_subgoal_potential_s65f,
    task_potential_s65f,
)
from whatif.stage65f.ac_mpc_eval_s65f import (
    _load_stage65_offline_episodes_s65f,
    _shared_p3_ckpt_path_s65f,
    train_shared_p3_components_s65f,
)
from whatif.stage65f.b1_ablations_s65f import _state_dict_sha256
from whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l import (
    CleanACMPCConfigV2,
    TRAIN_HORIZON_CAP_S65L,
    compute_effective_horizon_s65l,
    solve_clean_ac_mpc_v2,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import resolve_and_assert_cuda_gpu_s65l
from whatif.stage65m_seven.ctrl_p3_online_s65m import (
    DualEpisodeBufferS65M,
    REQUIRED_SOLVER_QUALNAME_S65M,
    _callable_qualname,
    _check_step_unified_symmetry,
    _run_exact_tail_substeps_s65m,
    update_critic_and_prior_any_s65m,
)
from whatif.stage65m_seven.eval_seven_s65m import align_split_hist_for_model_s65m
from whatif.stage65m_seven.model_abduct_pwsb_s65m import WhatIfS65M
from whatif.stage65n_hist6_pwsb_ctrl import (
    CTRL_SHARD_DIR_S65N,
    HIST_FRAMES_6_S65N,
    HIST_STEPS_6_S65N,
    RES_S65N,
    T4_HIST6_CKPT_S65M,
)

DATA_S65E = ROOT / 'data/stage65e'

E4_REMOVAL_DISCLOSURE_S65N = dict(
    removed_component='E4 (fixed uncalibrated predicted-gain safety filter threshold kappa_gate > 0)',
    kappa_gate_enforced=0.0,
    retained_components=[
        'GMM-CEM v2 (solve_clean_ac_mpc_v2, K=3, sampling_center=warm, reg_center=brake, reg_lambda=0.02, n_prior_rollouts=16)',
        'E2 symmetric out-of-pool physical anchors (use_anchors=True with unified J = S - R)',
        'E3 unified action-space quadratic trust-region regularization (reg_lambda=0.02)',
        '6B dual-buffer de-dilution (DualEpisodeBufferS65M, online_ratio=0.85, offline_prefill_roots=1024)',
        'E6 default hold tail L (use_hold_tail=True, P3_HORIZON_TAIL_S65F capped by H_eff + L_eff <= 5)',
    ],
    source_evidence=[
        'whatif/stage65i_audit_ctrl/clean_ac_mpc.py:10,64,442',
        'whatif/stage65l_abduct_ctrl/clean_ac_mpc_v2_s65l.py:51,483',
        'reports/stage65i_ctrl_ablations/stage65i_ctrl_ablations_report_s6501.md',
    ],
)

P3_P1_BUDGET_DECOMPOSITION_S65N = dict(
    aligned_comparable_quantities=dict(
        action_execution_chunk='1 macro-block = 5 native env substeps (identical in P1 and P3)',
        num_samples_P='300 (aligned from P3 default 128 -> exact P1 value 300)',
        num_elites_E='30 (aligned from P3 default 16 -> exact P1 value 30)',
        n_iters_I='6 (PushT: 8; aligned from P3 default 4 -> exact P1 values 6 / PushT 8)',
        rollouts_per_decision_step_PxI='1800 (PushT: 2400; exact P1 planner search budget vs P3 default 512)',
    ),
    structurally_non_equivalent_quantities=dict(
        task_and_episode_length='P1 is a 10-block (50-step) short-horizon subgoal task; P3 is the official full-horizon task (50-500 native steps/ep depending on domain).',
        eval_episodes='P1 uses manifest_fork25_50ep_s65e.pt (50 eps/dom); P3 uses manifest_official_task_s65.pt (32 eps/dom).',
        online_interaction_and_updates='P1 has 0 online env interactions and 0 critic/prior updates; P3 has 20,000 online native steps/dom (4,000 critic/prior updates/dom) in Item 4a — held fixed to isolate planner search budget cleanly from Item 4b (50,000 native steps/dom).',
        horizon_and_hold_tail='P1 uses receding horizon toward a 25-step subgoal; P3 uses P3_HORIZON_TAIL_S65F default L hard-capped by H_eff + L_eff <= 5 (default L strictly preserved, NOT changed to L=0).',
        prior_proposals='P1 has no learned prior policy (n_prior=0); P3 retains GMM-CEM v2 weak prior candidates on iter 0 (n_prior=16 out of 300 = 5.3%).',
    ),
)


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


# =============================================================================
# 1. Real 6-Step Rolling History Buffer (Zero Frame Duplication!)
# =============================================================================

class RollingHist6BufferS65N:
    """Maintains up to 6 real consecutive episode transitions (7 frames) + exact `hist_valid` mask.

    Leading unavailable frames/actions are strictly zeroed (`hist_valid=0.0`); NEVER duplicates frames!
    """

    def __init__(self, domain: str, hist_steps: int = HIST_STEPS_6_S65N):
        self.domain = str(domain)
        self.hist_steps = int(hist_steps)
        self.hist_frames = self.hist_steps + 1
        self.adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        self.ent_hist = np.zeros((self.hist_frames, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        self.pro_hist = np.zeros((self.hist_frames, PROPRIO_DIM_S57), dtype=np.float32)
        self.act_hist_node = np.zeros((self.hist_steps, BLOCK_STEPS_S59, N_SLOTS_S57, ACT_DIM_NODE_S57), dtype=np.float32)
        self.act_hist_raw = np.zeros((self.hist_steps, BLOCK_STEPS_S59, self.adim), dtype=np.float32)
        self.hist_valid = np.zeros((self.hist_frames,), dtype=np.float32)

    def reset_from_obs(self, obs: dict):
        self.ent_hist.fill(0.0)
        self.pro_hist.fill(0.0)
        self.act_hist_node.fill(0.0)
        self.act_hist_raw.fill(0.0)
        self.hist_valid.fill(0.0)
        self.ent_hist[-1] = np.asarray(obs['x'], dtype=np.float32)
        self.pro_hist[-1] = np.asarray(obs['proprio'], dtype=np.float32)
        self.hist_valid[-1] = 1.0

    def init_from_3frame_obs(self, obs: dict):
        """Right-align a 3-frame (2-transition) restored obs cleanly into 7-frame slots with zero leading padding."""
        self.ent_hist.fill(0.0)
        self.pro_hist.fill(0.0)
        self.act_hist_node.fill(0.0)
        self.act_hist_raw.fill(0.0)
        self.hist_valid.fill(0.0)
        eh3 = np.asarray(obs['ent_hist'], dtype=np.float32)
        ph3 = np.asarray(obs['pro_hist'], dtype=np.float32)
        an2 = np.asarray(obs['act_hist_node'], dtype=np.float32)
        ar2 = np.asarray(obs['act_hist_raw'], dtype=np.float32)[:, :, :self.adim]
        hv3 = np.asarray(obs['hist_valid'], dtype=np.float32)
        assert eh3.shape[0] == 3 and an2.shape[0] == 2
        self.ent_hist[-3:] = eh3
        self.pro_hist[-3:] = ph3
        self.act_hist_node[-2:] = an2
        self.act_hist_raw[-2:] = ar2
        self.hist_valid[-3:] = hv3
        # Ensure invalid leading slots inside the 3-frame window are strictly zeroed
        for fi in range(self.hist_frames):
            if self.hist_valid[fi] < 0.5:
                self.ent_hist[fi].fill(0.0)
                self.pro_hist[fi].fill(0.0)
        for ti in range(self.hist_steps):
            if self.hist_valid[ti] < 0.5 or self.hist_valid[ti + 1] < 0.5:
                self.act_hist_node[ti].fill(0.0)
                self.act_hist_raw[ti].fill(0.0)

    def push(self, obs_next: dict, a_blk_raw: np.ndarray):
        a_np = np.asarray(a_blk_raw, dtype=np.float32)
        assert a_np.shape == (BLOCK_STEPS_S59, self.adim), f'Expected {(BLOCK_STEPS_S59, self.adim)}, got {a_np.shape}'
        a_node = block_raw_to_pure_graph_node_action(self.domain, a_np)
        self.ent_hist[:-1] = self.ent_hist[1:]
        self.ent_hist[-1] = np.asarray(obs_next['x'], dtype=np.float32)
        self.pro_hist[:-1] = self.pro_hist[1:]
        self.pro_hist[-1] = np.asarray(obs_next['proprio'], dtype=np.float32)
        self.act_hist_node[:-1] = self.act_hist_node[1:]
        self.act_hist_node[-1] = a_node
        self.act_hist_raw[:-1] = self.act_hist_raw[1:]
        self.act_hist_raw[-1] = a_np
        self.hist_valid[:-1] = self.hist_valid[1:]
        self.hist_valid[-1] = 1.0

    def n_valid_transitions(self) -> int:
        hv = self.hist_valid
        return int(((hv[:-1] > 0.5) & (hv[1:] > 0.5)).sum())

    def last_raw_action_block(self) -> Optional[np.ndarray]:
        if self.hist_valid[-2] > 0.5 and self.hist_valid[-1] > 0.5:
            return self.act_hist_raw[-1].copy()
        return None

    def inject_into_obs(self, obs: dict) -> dict:
        out = dict(obs)
        out['ent_hist'] = self.ent_hist.copy()
        out['pro_hist'] = self.pro_hist.copy()
        out['act_hist_node'] = self.act_hist_node.copy()
        out['act_hist_raw_h6'] = self.act_hist_raw.copy()
        out['hist_valid'] = self.hist_valid.copy()
        return out


def restore_env_with_hist6_s65n(env: OfficialEnvS65D, dom: str, restore_spec: dict) -> Tuple[dict, RollingHist6BufferS65N]:
    """Restore manifest root state identically to `restore_env_s65d` while capturing up to 6 real pre-root transitions!"""
    kind = restore_spec.get('kind')
    hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65N)

    if kind == 'sim_seed_prefix':
        obs = env.reset(seed=int(restore_spec['seed']))
        hbuf.reset_from_obs(obs)
        for bi, a_blk in enumerate(restore_spec['warmup_blocks']):
            a_arr = np.asarray(a_blk, dtype=np.float32)
            obs, _, tm_w, tr_w, inf_w = env.step(a_arr)
            ex_w = int(inf_w.get('exec_len', 5))
            if tm_w or tr_w or ex_w != 5:
                raise RuntimeError(
                    f'sim_seed_prefix warmup failed on {dom} seed={restore_spec["seed"]} blk={bi}: '
                    f'term={tm_w} trunc={tr_w} exec_len={ex_w}'
                )
            hbuf.push(obs, a_arr)
        cur = getattr(env, '_env', None)
        while cur is not None:
            if hasattr(cur, '_elapsed_steps'):
                cur._elapsed_steps = 0
            cur = getattr(cur, 'env', None)
        env.step_count = 0
        return hbuf.inject_into_obs(obs), hbuf

    if kind == 'pusht_official':
        from whatif.stage64.collect_eval_manifests_s64 import _pack_obs_dict_from_hist
        env.reset(seed=0)
        st0 = np.asarray(restore_spec['start_state_5d'], dtype=np.float32)
        acts_pre = np.asarray(restore_spec['prefix_native_actions'], dtype=np.float32)
        n_pre = int(len(acts_pre))
        max_native = int(env.max_steps) * BLOCK_STEPS_S59
        if n_pre < 2 * BLOCK_STEPS_S59 or n_pre >= max_native:
            raise RuntimeError(f'PushT prefix length out of bounds: {n_pre}')
        o0, e0 = env.pusht_set_state(st0)
        obs_b, ent_b = [o0], [e0]
        for t in range(n_pre):
            o_n, e_n, done_n = env.pusht_step_native1(acts_pre[t])
            if done_n or (t + 1) >= max_native:
                raise RuntimeError(f'PushT prefix ended prematurely at {t}/{n_pre}')
            obs_b.append(o_n)
            ent_b.append(e_n)
        t_cur = n_pre
        a_h0 = np.clip(acts_pre[t_cur - 10:t_cur - 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        a_h1 = np.clip(acts_pre[t_cur - 5:t_cur] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
        obs_d = _pack_obs_dict_from_hist(
            dom,
            [obs_b[t_cur - 10], obs_b[t_cur - 5], obs_b[t_cur]],
            [ent_b[t_cur - 10], ent_b[t_cur - 5], ent_b[t_cur]],
            np.stack([a_h0, a_h1], axis=0),
            ent_b[t_cur],
        )
        env._last_obs = obs_b[t_cur]
        env._last_ent = ent_b[t_cur]
        env._obs_hist = obs_d['obs_hist'].copy()
        env._ent_hist = obs_d['ent_hist'].copy()
        env._pro_hist = obs_d['pro_hist'].copy()
        env._act_hist_raw = obs_d['act_hist_raw'].copy()
        env._act_hist_node = obs_d['act_hist_node'].copy()
        env._hist_valid = obs_d['hist_valid'].copy()
        env.step_count = 0

        # Populate up to 6 REAL consecutive macro-block transitions from `[t_cur - 5*k, ..., t_cur]`!
        k_avail = min(HIST_STEPS_6_S65N, t_cur // BLOCK_STEPS_S59)
        t_start = t_cur - k_avail * BLOCK_STEPS_S59
        hbuf.reset_from_obs(dict(x=ent_b[t_start]['x'], proprio=ent_b[t_start]['proprio']))
        for ki in range(k_avail):
            ts = t_start + ki * BLOCK_STEPS_S59
            te = ts + BLOCK_STEPS_S59
            a_blk = np.clip(acts_pre[ts:te] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
            hbuf.push(dict(x=ent_b[te]['x'], proprio=ent_b[te]['proprio']), a_blk)
        return hbuf.inject_into_obs(obs_d), hbuf

    if kind == 'ogbench_official':
        # `restore_spec` stores only 2 pre-root blocks; honestly initialize 2 valid transitions + 4 zero-masked slots
        obs_d = restore_env_s65d(env, dom, restore_spec)
        hbuf.init_from_3frame_obs(obs_d)
        return hbuf.inject_into_obs(obs_d), hbuf

    raise ValueError(f'Unknown restore_spec kind={kind!r}')


# =============================================================================
# 2. Genuine `torch.cuda.CUDAGraph` Rollout Engine + Verified Hist6 Adapter
# =============================================================================

_CACHE_TENSOR_KEYS_S65N = (
    'h_kin0', 'h_con0', 'z_kin', 'z_con', 'v_carry0',
    'dom_emb_bn', 'a_hist_last', 'm_kin', 'm_contact', 'prior_g',
)


class CUDAGraphRolloutEngineS65N:
    """Static-shape `torch.cuda.CUDAGraph` inference engine for `WhatIfS65M.rollout_from_cache`.

    - Lazily captures one CUDA Graph per `(P, H_tot, gate_soft_key)` up to `max_cached_graphs`.
    - Strictly validates shapes on replay; gracefully falls back to eager if disabled, non-CUDA,
      over capacity, or if capture raises any exception — recording exact capture/replay/fallback telemetry!
    """

    def __init__(self, model: WhatIfS65M, device: torch.device, enabled: bool = True, max_cached_graphs: int = 64):
        self.model = model
        self.dev = device
        self.requested = bool(enabled)
        self.enabled = bool(enabled and device.type == 'cuda')
        self.max_cached_graphs = int(max_cached_graphs)
        self._entries = {}
        self._failed_keys = set()
        self._graph_pool = torch.cuda.graphs.graph_pool_handle() if self.enabled else None
        self.n_cg_replay_calls = 0
        self.n_eager_fallback_calls = 0
        self.capture_wall_sec = 0.0
        self.fallback_reasons = []

    def _run_eager(self, r_ctx: dict, a_node: torch.Tensor, gate_soft: float) -> dict:
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda'), cache_enabled=False):
                out = self.model.rollout_from_cache(
                    r_ctx['x0'], r_ctx['p0'], a_node, r_ctx['attr'], r_ctx['valid'], r_ctx['dom_t'],
                    r_ctx['cache'], gate_soft=gate_soft, gate_warmup=False, return_inv=False,
                )
        return dict(
            pose=out['pose'][0].float(),
            proprio=out['proprio'][0].float(),
            e_prob_max=(out['e_prob_max'][0].float() if 'e_prob_max' in out else out['e_prob'][0].float()),
        )

    def _capture_key(self, key: tuple, r_ctx: dict, a_node: torch.Tensor, gate_soft: float):
        t_cap0 = time.perf_counter()
        st_x0 = r_ctx['x0'].detach().clone()
        st_p0 = r_ctx['p0'].detach().clone()
        st_a = a_node.detach().clone()
        st_attr = r_ctx['attr'].detach().clone()
        st_valid = r_ctx['valid'].detach().clone()
        st_dom = r_ctx['dom_t'].detach().clone()
        st_cache = {k: r_ctx['cache'][k].detach().clone() for k in _CACHE_TENSOR_KEYS_S65N}
        # `WhatIfS65M.rollout_from_cache` does not compute on `cache['pwsb']` (only forwards it in output dict).
        st_cache['pwsb'] = None
        # Pass `gate_soft` as a GPU tensor so `_step_one_block` never calls `x_init.new_tensor(float)` (CPU->CUDA copy) inside capture!
        st_gate_soft = torch.tensor(float(gate_soft), device=self.dev, dtype=torch.float32)

        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.no_grad():
            with torch.cuda.stream(stream):
                for _ in range(3):
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                        _ = self.model.rollout_from_cache(
                            st_x0, st_p0, st_a, st_attr, st_valid, st_dom, st_cache,
                            gate_soft=st_gate_soft, gate_warmup=False, return_inv=False,
                        )
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        torch.cuda.synchronize(self.dev)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(g, pool=self._graph_pool):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                    out_st = self.model.rollout_from_cache(
                        st_x0, st_p0, st_a, st_attr, st_valid, st_dom, st_cache,
                        gate_soft=st_gate_soft, gate_warmup=False, return_inv=False,
                    )
                st_pose_f = out_st['pose'][0].float()
                st_pro_f = out_st['proprio'][0].float()
                st_epm_f = (out_st['e_prob_max'][0] if 'e_prob_max' in out_st else out_st['e_prob'][0]).float()
        torch.cuda.synchronize(self.dev)
        self.capture_wall_sec += float(time.perf_counter() - t_cap0)

        self._entries[key] = dict(
            graph=g,
            st_x0=st_x0, st_p0=st_p0, st_a=st_a, st_attr=st_attr, st_valid=st_valid, st_dom=st_dom,
            st_cache=st_cache, st_gate_soft=st_gate_soft,
            st_pose=st_pose_f, st_pro=st_pro_f, st_epm=st_epm_f,
            expected_a_shape=tuple(st_a.shape),
        )

    @torch.no_grad()
    def rollout(self, r_ctx: dict, a_node: torch.Tensor, gate_soft: float = 0.25) -> dict:
        if not self.enabled:
            self.n_eager_fallback_calls += 1
            return self._run_eager(r_ctx, a_node, gate_soft)

        p_cnt = int(a_node.shape[1])
        h_tot = int(a_node.shape[2])
        key = (p_cnt, h_tot, round(float(gate_soft), 4))
        if key in self._failed_keys:
            self.n_eager_fallback_calls += 1
            return self._run_eager(r_ctx, a_node, gate_soft)
        if key not in self._entries:
            if len(self._entries) >= self.max_cached_graphs:
                self.n_eager_fallback_calls += 1
                if len(self.fallback_reasons) < 10:
                    self.fallback_reasons.append(f'cache_cap_exceeded:{key}')
                return self._run_eager(r_ctx, a_node, gate_soft)
            try:
                self._capture_key(key, r_ctx, a_node, float(gate_soft))
            except Exception as exc:
                self._failed_keys.add(key)
                self.n_eager_fallback_calls += 1
                if len(self.fallback_reasons) < 10:
                    self.fallback_reasons.append(f'capture_err:{key}:{exc!r}')
                return self._run_eager(r_ctx, a_node, gate_soft)

        ent = self._entries[key]
        if tuple(a_node.shape) != ent['expected_a_shape']:
            self.n_eager_fallback_calls += 1
            if len(self.fallback_reasons) < 10:
                self.fallback_reasons.append(f'shape_mismatch:{tuple(a_node.shape)}!={ent["expected_a_shape"]}')
            return self._run_eager(r_ctx, a_node, gate_soft)

        ent['st_x0'].copy_(r_ctx['x0'])
        ent['st_p0'].copy_(r_ctx['p0'])
        ent['st_a'].copy_(a_node)
        ent['st_attr'].copy_(r_ctx['attr'])
        ent['st_valid'].copy_(r_ctx['valid'])
        ent['st_dom'].copy_(r_ctx['dom_t'])
        for k in _CACHE_TENSOR_KEYS_S65N:
            ent['st_cache'][k].copy_(r_ctx['cache'][k])

        ent['graph'].replay()
        self.n_cg_replay_calls += 1
        return dict(
            pose=ent['st_pose'].clone(),
            proprio=ent['st_pro'].clone(),
            e_prob_max=ent['st_epm'].clone(),
        )

    def stats(self) -> dict:
        return dict(
            requested=self.requested,
            active=bool(self.enabled and len(self._entries) > 0),
            n_graphs_captured=int(len(self._entries)),
            captured_keys=[list(k) for k in sorted(self._entries.keys())],
            capture_wall_sec=float(self.capture_wall_sec),
            n_cg_replay_calls=int(self.n_cg_replay_calls),
            n_eager_fallback_calls=int(self.n_eager_fallback_calls),
            fallback_reasons=list(self.fallback_reasons),
        )


# Approved Stage 65m 6-step real causal history checkpoint identity lock (B01)
APPROVED_T4_HIST6_LOCK_S65N = dict(
    arm_name='t4_hist6_actor_abd_20k',
    file_sha256='ef124856c3d4ae4db1ea72e632a3773a33262cddadcdb69c20c7e0e36c4275a1',
    state_dict_sha256='a91ce306806e89641610f02e22d88a1348225193fd66ccca74383e4f14657ce3',
    n_params=2371724,
    steps=20000,
    actual_optimizer_updates=20000,
    best_step=18000,
    seed=6501,
    hist_steps=HIST_STEPS_6_S65N,
    required_model_cfg=dict(
        use_dom_emb=False,
        use_graph_hist_abd=True,
        use_actor_graph_hist=True,
        use_substep_act_seq=True,
        use_pwsb=False,
        hist_steps=6,
        z_con_dim=24,
    ),
)


class Hist6WMAdapterS65N:
    """Verified 6-step real causal history WM adapter for P1 / P2 / P3 (`solve_clean_ac_mpc_v2`).
    Strictly enforces approved checkpoint identity lock (`APPROVED_T4_HIST6_LOCK_S65N`) at EVERY load!"""

    def __init__(
        self,
        ckpt_path: Path = T4_HIST6_CKPT_S65M,
        device: str = 'cuda:0',
        use_cudagraph: bool = True,
        expected_lock: Optional[dict] = APPROVED_T4_HIST6_LOCK_S65N,
    ):
        self.ckpt_path = Path(ckpt_path).resolve()
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f'Missing approved hist6 checkpoint: {self.ckpt_path}')
        self.dev = torch.device(device)
        self.is_hold = False
        self.is_prior_only = False
        self.is_whatif = True
        self._meta_cache = {}

        file_sha = _file_sha256(self.ckpt_path)
        ck = torch.load(self.ckpt_path, map_location='cpu', weights_only=False)
        for req_ck_k in ('arm_name', 'model_cfg', 'state_dict', 'trained_sha256', 'steps', 'best_step', 'seed'):
            if req_ck_k not in ck or ck[req_ck_k] is None:
                raise ValueError(f'Checkpoint {self.ckpt_path} missing required identity key {req_ck_k!r}')

        cfg = dict(ck['model_cfg'])
        if int(cfg.get('hist_steps', -1)) != HIST_STEPS_6_S65N:
            raise ValueError(f'Expected hist_steps==6 in {self.ckpt_path}, got {cfg.get("hist_steps")}')
        m = WhatIfS65M(**cfg).to(self.dev)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.raw = m
        self.hist_steps = int(m.hist_steps)
        assert self.hist_steps == HIST_STEPS_6_S65N and self.raw.dom_emb is None

        live_sd_sha = _state_dict_sha256(self.raw.state_dict())
        saved_sd_sha = str(ck['trained_sha256'])
        if live_sd_sha != saved_sd_sha:
            raise ValueError(f'Loaded state_dict hash mismatch: live={live_sd_sha} != saved={saved_sd_sha}')

        n_params = int(sum(p.numel() for p in self.raw.parameters()))
        arm_name = str(ck['arm_name'])
        steps = int(ck['steps'])
        actual_upd = int(ck.get('actual_optimizer_updates', -1))
        best_step = int(ck['best_step'])
        ck_seed = int(ck['seed'])

        if expected_lock is not None:
            if arm_name != expected_lock['arm_name']:
                raise ValueError(f'Checkpoint arm mismatch: {arm_name!r} != {expected_lock["arm_name"]!r}')
            if file_sha != expected_lock['file_sha256']:
                raise ValueError(f'Checkpoint file SHA-256 mismatch: {file_sha} != {expected_lock["file_sha256"]}')
            if live_sd_sha != expected_lock['state_dict_sha256']:
                raise ValueError(f'Checkpoint state_dict SHA-256 mismatch: {live_sd_sha} != {expected_lock["state_dict_sha256"]}')
            if n_params != int(expected_lock['n_params']):
                raise ValueError(f'Checkpoint param count mismatch: {n_params} != {expected_lock["n_params"]}')
            if steps != int(expected_lock['steps']) or actual_upd != int(expected_lock['actual_optimizer_updates']):
                raise ValueError(f'Checkpoint step mismatch: steps={steps}, actual_upd={actual_upd}')
            if best_step != int(expected_lock['best_step']) or ck_seed != int(expected_lock['seed']):
                raise ValueError(f'Checkpoint best_step/seed mismatch: best_step={best_step}, seed={ck_seed}')
            for mk, mv in expected_lock['required_model_cfg'].items():
                if cfg.get(mk) != mv:
                    raise ValueError(f'Checkpoint model_cfg[{mk!r}]={cfg.get(mk)!r} != {mv!r}')

        self.ckpt_provenance = dict(
            arm_name=arm_name,
            path=str(self.ckpt_path),
            file_sha256=file_sha,
            state_dict_sha256=live_sd_sha,
            model_class=f'{self.raw.__class__.__module__}.{self.raw.__class__.__qualname__}',
            n_params=n_params,
            steps=steps,
            actual_optimizer_updates=actual_upd,
            best_step=best_step,
            seed=ck_seed,
            best_src=str(ck.get('best_src', 'ema')),
            best_score=float(ck.get('best_score', 0.0)),
            hist_steps=self.hist_steps,
            identity_lock_verified=bool(expected_lock is not None),
            model_cfg=cfg,
        )
        self.cg_engine = CUDAGraphRolloutEngineS65N(self.raw, self.dev, enabled=use_cudagraph)
        self.reset_hist_telemetry()

    def reset_hist_telemetry(self):
        self._valid_trans_counts = []

    def hist_telemetry_summary(self) -> dict:
        if not self._valid_trans_counts:
            return dict(n_prepare_calls=0, full6_frac=0.0, mean_valid_trans=0.0, min_valid_trans=0, max_valid_trans=0)
        arr = np.asarray(self._valid_trans_counts, dtype=np.float32)
        return dict(
            n_prepare_calls=int(len(arr)),
            full6_frac=float((arr >= 6.0).mean()),
            mean_valid_trans=float(arr.mean()),
            min_valid_trans=int(arr.min()),
            max_valid_trans=int(arr.max()),
        )

    def _get_static(self, dom: str, obs_d: dict):
        if dom not in self._meta_cache:
            role = torch.as_tensor(obs_d['role'], device=self.dev, dtype=torch.float32)[None]
            parts = torch.as_tensor(obs_d['parts'], device=self.dev, dtype=torch.float32)[None]
            pmask = torch.as_tensor(obs_d['part_mask'], device=self.dev, dtype=torch.float32)[None]
            attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
            dom_t = torch.tensor([DOMAIN_TO_ID[dom]], device=self.dev, dtype=torch.long)
            self._meta_cache[dom] = (attr, valid, dom_t)
        return self._meta_cache[dom]

    @torch.no_grad()
    def prepare_root(self, dom: str, obs_d: dict) -> dict:
        attr, valid, dom_t = self._get_static(dom, obs_d)
        ent_h = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        pro_h = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        act_hn = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
        hv = torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        assert int(ent_h.shape[1]) == HIST_FRAMES_6_S65N and int(act_hn.shape[1]) == HIST_STEPS_6_S65N, (
            f'Hist6WMAdapterS65N requires genuine 7-frame/6-step rolling history! got ent={tuple(ent_h.shape)}, act={tuple(act_hn.shape)}'
        )
        n_vtr = int(((hv[0, :-1] > 0.5) & (hv[0, 1:] > 0.5)).sum().item())
        self._valid_trans_counts.append(n_vtr)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda'), cache_enabled=False):
            cache = self.raw.abduct_cached(
                ent_h, pro_h, act_hn, attr, valid, dom_t, prev_mem=None, hist_valid=hv,
            )
        return dict(
            dom=dom, attr=attr, valid=valid, dom_t=dom_t,
            x0=ent_h[:, -1], p0=pro_h[:, -1],
            ent_hist=ent_h, pro_hist=pro_h, act_hist_node=act_hn, hist_valid=hv,
            cache=cache,
        )

    @torch.no_grad()
    def apply_f1_prime_retry_reabduction_s65n(
        self, r_ctx: dict, a_attempt_raw: np.ndarray, obs_attempt_next: dict,
    ) -> dict:
        """Exact `F1'` cache-surgery retry re-abduction using `WhatIfS65M.abduct_posthoc_factual_cache_s65m`!

        Preserves ALL 6-step pre-root memory `(mem_k, mem_c)` and root kinematics at `x_root`,
        updating ONLY `(z_kin, z_con, prior_g)` using the attempt's 1-block feedback transition.
        """
        dom = r_ctx['dom']
        x_next = torch.as_tensor(obs_attempt_next['x'], device=self.dev, dtype=torch.float32)[None]
        p_next = torch.as_tensor(obs_attempt_next['proprio'], device=self.dev, dtype=torch.float32)[None]
        a_att_node = torch.from_numpy(
            block_raw_to_pure_graph_node_action(dom, np.asarray(a_attempt_raw, dtype=np.float32))
        ).to(self.dev, dtype=torch.float32)[None]  # (1, 5, 7, 10)
        fv = torch.ones((1,), device=self.dev, dtype=torch.float32)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda'), cache_enabled=False):
            new_cache = self.raw.abduct_posthoc_factual_cache_s65m(
                x_root=r_ctx['x0'], pro_root=r_ctx['p0'],
                x_fact_next=x_next, pro_fact_next=p_next,
                a_fact_blk0=a_att_node, fact_valid=fv,
                attr=r_ctx['attr'], valid=r_ctx['valid'], dom_id=r_ctx['dom_t'],
                cache_pre=r_ctx['cache'],
            )
        out_ctx = dict(r_ctx)
        out_ctx['cache'] = new_cache
        return out_ctx

    @torch.no_grad()
    def rollout_candidates(self, r_ctx: dict, a_cands_ph: torch.Tensor, cf_mode: Optional[str] = None) -> dict:
        dom = r_ctx['dom']
        a_t = a_cands_ph.to(self.dev, dtype=torch.float32)
        a_node = block_raw_to_pure_graph_node_action(dom, a_t)[None]  # (1, P, H, 5, 7, 10)
        return self.cg_engine.rollout(r_ctx, a_node, gate_soft=0.25)

    @torch.no_grad()
    def rollout_closed_loop_prior_knots(
        self,
        r_ctx: dict,
        prior_codec: ActionCodecS65F,
        target_codec: ActionCodecS65F,
        prior_policy: DistilledPriorPolicyS65F,
        goal_blocks_t: torch.Tensor,
        horizon: int,
        tau_blocks: int,
        n_rollouts: int = 16,
        a_anchor_pt: torch.Tensor = None,
    ) -> torch.Tensor:
        dev = self.dev
        x_cur = r_ctx['x0'].expand(n_rollouts, -1, -1).clone()
        p_cur = r_ctx['p0'].expand(n_rollouts, -1).clone()
        gb_exp = goal_blocks_t[None].expand(n_rollouts, -1, -1)

        a_seq_so_far = []
        for hi in range(int(horizon)):
            tau_h = torch.full((n_rollouts,), float(max(1, int(tau_blocks) - hi)), device=dev, dtype=torch.float32)
            mu, log_std = prior_policy(x_cur, p_cur, gb_exp, tau_h)
            std = log_std.exp()
            eps = torch.randn_like(mu)
            eps[0].zero_()
            k_flat = (mu + std * eps).clamp(-1.0, 1.0)
            k_h = k_flat.reshape(n_rollouts, prior_codec.n_knots, prior_codec.knot_dim)

            a_anc_cur = prior_codec.anchor_point_from_state(x_cur)
            a_blk_h = prior_codec.decode_knots(k_h[:, None], x_cur, a_anchor_pt=a_anc_cur, tail_blocks=0)
            a_seq_so_far.append(a_blk_h)
            if hi < int(horizon) - 1:
                a_cat = torch.cat(a_seq_so_far, dim=1)
                out_h = self.rollout_candidates(r_ctx, a_cat)
                x_cur = out_h['pose'][:, -1]
                p_cur = out_h['proprio'][:, -1]

        a_full = torch.cat(a_seq_so_far, dim=1)
        x0_exp = r_ctx['x0'].expand(n_rollouts, -1, -1)
        return target_codec.encode_seq_from_raw(a_full, x0_exp, a_anchor_pt=a_anchor_pt).clamp(-1.0, 1.0)


# =============================================================================
# 3. Fresh Val Residual Calibration for P2 (Using Actual `t4_hist6` Checkpoint!)
# =============================================================================

def _exact_int(val, target: int) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, int) and val == int(target)


def _eq_finite(val, target: float) -> bool:
    """Strictly numeric EXACT finite equality (rejects strings like '2.0', booleans, None, NaN/inf, AND epsilon drift
    like 2.0000005 or 0.0000005 so queue and merger accept 100% identical frozen float parameters — R6-02 / R7-01!)."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    fv = float(val)
    return math.isfinite(fv) and (fv == float(target))


def _is_finite_real(val) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _nonneg_int_ctrl(val) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, int) and val >= 0


def _validate_ctrl_cudagraph_stats_s65n(cg_stats, label: str = 'cudagraph_rollout_stats'):
    """Shared strict CUDA Graph telemetry structure validator used by BOTH merger and queue (R7-02 / R8-02)."""
    if not isinstance(cg_stats, dict):
        raise ValueError(f'{label}: cudagraph_rollout_stats must be a dict, got {type(cg_stats).__name__}')
    for rk in ('domains', 'gpu_ref'):
        if rk in cg_stats:
            raise ValueError(f'{label}: cudagraph_rollout_stats must not contain reserved merger key {rk!r}')
    if not isinstance(cg_stats.get('active'), bool):
        raise ValueError(f'{label}: cudagraph_rollout_stats.active must be bool, got {cg_stats.get("active")!r}')
    for ik in ('n_graphs_captured', 'n_cg_replay_calls', 'n_eager_fallback_calls'):
        if not _nonneg_int_ctrl(cg_stats.get(ik)):
            raise ValueError(f'{label}: cudagraph_rollout_stats.{ik} must be non-neg exact int, got {cg_stats.get(ik)!r}')


def _validate_ctrl_per_domain_metrics_s65n(protocol_kind: str, dm: str, r_dm, proto: dict, label: str = 'per_domain'):
    """Shared strict per-domain metric type, budget count, physical horizon cap (<=5), block feasibility, and
    call-count parity validator used identically by BOTH `merge_ctrl_shards_s65n` AND `pipeline_queue_s65n` (R7-02/R7-03/R8-03)!"""
    if not isinstance(r_dm, dict):
        raise ValueError(f'{label}:{dm}: per_domain entry must be a dict')
    if protocol_kind == 'P1':
        if not _exact_int(r_dm.get('n_episodes'), int(proto['n_episodes'])):
            raise ValueError(f'{label}:{dm}: P1 n_episodes={r_dm.get("n_episodes")!r} != {proto["n_episodes"]}')
        exp_p1_i = int(proto['pusht_n_iters']) if dm == 'pusht' else int(proto['n_iters'])
        if not _exact_int(r_dm.get('n_iters_dom'), exp_p1_i):
            raise ValueError(f'{label}:{dm}: P1 n_iters_dom={r_dm.get("n_iters_dom")!r} != {exp_p1_i}')
        mr_p1 = r_dm.get('max_rollout_blocks_observed')
        if not _nonneg_int_ctrl(mr_p1) or mr_p1 < 1 or mr_p1 > TRAIN_HORIZON_CAP_S65L:
            raise ValueError(f'{label}:{dm}: P1 max_rollout_blocks_observed={mr_p1!r} violates hard horizon cap [1, {TRAIN_HORIZON_CAP_S65L}]')
        for mk in (
            'early_stop_subgoal_success', 'strict_final_subgoal_success', 'best_dist_reduction_pct',
            'final_dist_reduction_pct', 'anchor_exec_rate', 'gmm_entropy_mean', 'plan_ms_per_block',
        ):
            if not _is_finite_real(r_dm.get(mk)):
                raise ValueError(f'{label}:{dm}: P1 metric {mk!r} must be finite numeric, got {r_dm.get(mk)!r}')
    elif protocol_kind == 'P2':
        if not _exact_int(r_dm.get('n_events'), int(proto['n_events'])):
            raise ValueError(f'{label}:{dm}: P2 n_events={r_dm.get("n_events")!r} != {proto["n_events"]}')
        if not _exact_int(r_dm.get('n_iters_dom'), int(proto['n_iters'])):
            raise ValueError(f'{label}:{dm}: P2 n_iters_dom={r_dm.get("n_iters_dom")!r} != {proto["n_iters"]}')
        for mk in ('t16_any3_all', 'oneshot_anchor_rate', 'plan_ms_per_block'):
            if not _is_finite_real(r_dm.get(mk)):
                raise ValueError(f'{label}:{dm}: P2 metric {mk!r} must be finite numeric, got {r_dm.get(mk)!r}')
        for sub_k in ('oneshot', 'oneshot_nontrivial', 't17'):
            sub = r_dm.get(sub_k)
            if not isinstance(sub, dict) or not _is_finite_real(sub.get('complete_only')):
                raise ValueError(f'{label}:{dm}: P2 {sub_k}.complete_only must be finite numeric')
    elif protocol_kind == 'P3':
        exp_native = int(proto['online_native_steps_per_domain'])
        if not _exact_int(r_dm.get('n_episodes'), int(proto['n_eval'])):
            raise ValueError(f'{label}:{dm}: P3 n_episodes={r_dm.get("n_episodes")!r} != {proto["n_eval"]}')
        if not _exact_int(r_dm.get('online_native_steps'), exp_native):
            raise ValueError(f'{label}:{dm}: P3 online_native_steps={r_dm.get("online_native_steps")!r} != {exp_native}')
        exp_upd = exp_native // BLOCK_STEPS_S59
        if not _exact_int(r_dm.get('online_updates'), exp_upd):
            raise ValueError(f'{label}:{dm}: P3 online_updates={r_dm.get("online_updates")!r} != {exp_upd}')
        exp_di = int(proto['pusht_n_iters']) if dm == 'pusht' else int(proto['n_iters'])
        if not _exact_int(r_dm.get('n_iters_dom'), exp_di):
            raise ValueError(f'{label}:{dm}: P3 n_iters_dom={r_dm.get("n_iters_dom")!r} != {exp_di}')
        for mk in (
            'official_substep_any_success_rate', 'official_final_success_rate',
            'official_native_primary_score', 'official_return_mean',
            'anchor_exec_rate', 'gmm_entropy_mean', 'online_gmm_entropy_mean',
            'observed_online_sample_fraction', 'plan_ms_per_block',
        ):
            if not _is_finite_real(r_dm.get(mk)):
                raise ValueError(f'{label}:{dm}: P3 metric {mk!r} must be finite numeric, got {r_dm.get(mk)!r}')
        sym_e = r_dm.get('max_anchor_sym_err_observed')
        if not _is_finite_real(sym_e) or float(sym_e) < 0.0 or float(sym_e) > 1e-4:
            raise ValueError(f'{label}:{dm}: P3 max_anchor_sym_err_observed={sym_e!r} out of [0, 1e-4]')
        mr = r_dm.get('max_rollout_blocks_observed')
        if not _nonneg_int_ctrl(mr) or mr < 1 or mr > TRAIN_HORIZON_CAP_S65L:
            raise ValueError(f'{label}:{dm}: P3 max_rollout_blocks_observed={mr!r} violates hard horizon cap [1, {TRAIN_HORIZON_CAP_S65L}]')
        on_b, on_c = r_dm.get('online_env_blocks'), r_dm.get('online_gmmv2_calls')
        ev_b, ev_c = r_dm.get('eval_env_blocks'), r_dm.get('eval_gmmv2_calls')
        min_on_b = (exp_native + BLOCK_STEPS_S59 - 1) // BLOCK_STEPS_S59
        if not (_nonneg_int_ctrl(on_b) and _nonneg_int_ctrl(on_c) and min_on_b <= on_b <= exp_native and on_c == on_b):
            raise ValueError(
                f'{label}:{dm}: P3 online_env_blocks={on_b!r}/online_gmmv2_calls={on_c!r} violates [{min_on_b}, {exp_native}] or equality'
            )
        n_ev_exp = int(proto['n_eval'])
        max_ev_b = n_ev_exp * (int(OFFICIAL_NATIVE_MAX_STEPS_S65D[dm]) // BLOCK_STEPS_S59)
        if not (_nonneg_int_ctrl(ev_b) and _nonneg_int_ctrl(ev_c) and n_ev_exp <= ev_b <= max_ev_b and ev_c == ev_b):
            raise ValueError(
                f'{label}:{dm}: P3 eval_env_blocks={ev_b!r}/eval_gmmv2_calls={ev_c!r} violates [{n_ev_exp}, {max_ev_b}] or equality'
            )
    else:
        raise ValueError(f'{label}: unknown protocol_kind={protocol_kind!r}')


def compute_ctrl_summary_s65n(protocol_kind: str, per_dom: Dict[str, dict], domains: List[str]) -> dict:
    """Shared pure summary computation for P1/P2/P3 used identically by single-shard runners, `merge_ctrl_shards_s65n`,
    AND `pipeline_queue_s65n._artifact_valid` (closes R9-03 & R10-01 duplicate-domain weighting)."""
    doms = list(domains)
    if len(doms) == 0 or len(doms) != len(set(doms)):
        raise ValueError(f'compute_ctrl_summary_s65n requires non-empty unique domains, got {doms!r}')
    if protocol_kind == 'P1':
        return {
            k: float(np.mean([per_dom[d][k] for d in doms]))
            for k in (
                'early_stop_subgoal_success', 'strict_final_subgoal_success', 'best_dist_reduction_pct',
                'final_dist_reduction_pct', 'anchor_exec_rate', 'gmm_entropy_mean', 'plan_ms_per_block',
            )
        }
    if protocol_kind == 'P2':
        def _mc(k):
            vs = [per_dom[d][k]['complete_only'] for d in doms if per_dom[d].get(k) and per_dom[d][k].get('complete_only') is not None]
            return float(np.mean(vs)) if vs else None
        return dict(
            oneshot_complete=_mc('oneshot'),
            oneshot_nontrivial_complete=_mc('oneshot_nontrivial'),
            t16_any3_all=float(np.mean([per_dom[d]['t16_any3_all'] for d in doms])),
            t17_complete=_mc('t17'),
            oneshot_anchor_rate=float(np.mean([per_dom[d]['oneshot_anchor_rate'] for d in doms])),
            plan_ms_per_block=float(np.mean([per_dom[d]['plan_ms_per_block'] for d in doms])),
        )
    if protocol_kind == 'P3':
        summary = {
            k: float(np.mean([per_dom[d][k] for d in doms]))
            for k in (
                'official_substep_any_success_rate', 'official_final_success_rate',
                'official_native_primary_score', 'official_return_mean',
                'anchor_exec_rate', 'gmm_entropy_mean', 'online_gmm_entropy_mean',
                'observed_online_sample_fraction', 'plan_ms_per_block',
            )
        }
        summary['max_rollout_blocks_observed'] = int(max(per_dom[d]['max_rollout_blocks_observed'] for d in doms))
        summary['max_anchor_sym_err_observed'] = float(max(per_dom[d]['max_anchor_sym_err_observed'] for d in doms))
        summary['total_online_env_blocks'] = int(sum(per_dom[d]['online_env_blocks'] for d in doms))
        summary['total_online_gmmv2_calls'] = int(sum(per_dom[d]['online_gmmv2_calls'] for d in doms))
        summary['total_eval_env_blocks'] = int(sum(per_dom[d]['eval_env_blocks'] for d in doms))
        summary['total_eval_gmmv2_calls'] = int(sum(per_dom[d]['eval_gmmv2_calls'] for d in doms))
        return summary
    raise ValueError(f'Unknown protocol_kind={protocol_kind!r}')


REQUIRED_CTRL_PROTO_KEYS_S65N = {
    'common': (
        'protocol', 'tag', 'seed', 'solver_entrypoint_qualname', 'num_samples', 'num_elites',
        'n_iters', 'reg_lambda', 'kappa_gate', 'sampler_mode', 'gmm_components', 'use_anchors',
    ),
    'P1': ('n_episodes', 'pusht_n_iters', 'use_hold_tail', 'max_rollout_blocks'),
    'P2': ('n_events', 'f1_prime_retry_reabduction'),
    'P3': (
        'n_eval', 'online_native_steps_per_domain', 'online_updates_per_domain', 'pusht_n_iters',
        'beta', 'sampling_center_mode', 'reg_center_mode', 'p3_phi_tiebreak', 'n_prior_rollouts',
        'use_hold_tail', 'max_rollout_blocks', 'any_target_bellman', 'online_ratio', 'offline_prefill_roots',
        'diluted_legacy_single_buf', 'p1_budget_aligned', 'per_domain_independent_training',
    ),
}


def _validate_ctrl_protocol_fields_s65n(protocol_kind: str, proto: dict, label: str = 'protocol'):
    """Shared strict protocol-field completeness check used by BOTH `merge_ctrl_shards_s65n` AND `pipeline_queue_s65n` (R5-02)."""
    if protocol_kind not in ('P1', 'P2', 'P3'):
        raise ValueError(f'{label}: unknown protocol_kind={protocol_kind!r}')
    if not isinstance(proto, dict):
        raise ValueError(f'{label}: missing protocol dict')
    for pk in REQUIRED_CTRL_PROTO_KEYS_S65N['common'] + REQUIRED_CTRL_PROTO_KEYS_S65N[protocol_kind]:
        if pk not in proto or proto[pk] is None:
            raise ValueError(f'Missing/null required protocol field {pk!r} in {label}')
    if isinstance(proto.get('seed'), bool) or not isinstance(proto.get('seed'), int):
        raise ValueError(f'{label}: protocol.seed must be an exact int, got {proto.get("seed")!r}')
    if proto.get('sampler_mode') != 'gmm_cem' or not _exact_int(proto.get('gmm_components'), 3):
        raise ValueError(f'{label}: invalid GMM sampler config {proto.get("sampler_mode")}/{proto.get("gmm_components")}')
    if proto.get('use_anchors') is not True:
        raise ValueError(f'{label}: use_anchors must be True')
    for fk in ('reg_lambda', 'kappa_gate'):
        v_f = proto.get(fk)
        if isinstance(v_f, bool) or not isinstance(v_f, (int, float)) or not math.isfinite(float(v_f)):
            raise ValueError(f'{label}: {fk!r} must be a finite numeric value, got {v_f!r}')
    if protocol_kind == 'P1':
        if proto.get('protocol') != 'P1':
            raise ValueError(f'{label}: protocol must be P1, got {proto.get("protocol")!r}')
        if not _exact_int(proto.get('max_rollout_blocks'), TRAIN_HORIZON_CAP_S65L):
            raise ValueError(f'{label}: P1 max_rollout_blocks must be {TRAIN_HORIZON_CAP_S65L}')
    if protocol_kind == 'P2':
        if proto.get('protocol') != 'P2':
            raise ValueError(f'{label}: protocol must be P2, got {proto.get("protocol")!r}')
        if proto.get('f1_prime_retry_reabduction') is not True:
            raise ValueError(f'{label}: P2 f1_prime_retry_reabduction must be True')
    if protocol_kind == 'P3':
        if proto.get('protocol') != 'P3_online_closed_loop':
            raise ValueError(f'{label}: protocol must be P3_online_closed_loop')
        if proto.get('sampling_center_mode') != 'warm' or proto.get('reg_center_mode') != 'brake':
            raise ValueError(f'{label}: invalid sampling/reg center mode')
        if not _exact_int(proto.get('max_rollout_blocks'), TRAIN_HORIZON_CAP_S65L):
            raise ValueError(f'{label}: max_rollout_blocks must be {TRAIN_HORIZON_CAP_S65L}')
        for fk in ('beta', 'p3_phi_tiebreak', 'online_ratio'):
            v_f = proto.get(fk)
            if isinstance(v_f, bool) or not isinstance(v_f, (int, float)) or not math.isfinite(float(v_f)):
                raise ValueError(f'{label}: {fk!r} must be a finite numeric value, got {v_f!r}')
        if proto.get('any_target_bellman') is not True or proto.get('diluted_legacy_single_buf') is not False or proto.get('per_domain_independent_training') is not True:
            raise ValueError(f'{label}: invalid P3 6B/bellman/per-domain flags')


def _validate_canonical_tag_contract_s65n(
    protocol_kind: str,
    tag: str,
    *,
    n_episodes: Optional[int] = None,
    n_events: Optional[int] = None,
    n_eval: Optional[int] = None,
    online_native_steps: Optional[int] = None,
    online_updates: Optional[int] = None,
    num_samples: Optional[int] = None,
    num_elites: Optional[int] = None,
    n_iters: Optional[int] = None,
    pusht_n_iters: Optional[int] = None,
    beta: Optional[float] = None,
    reg_lambda: Optional[float] = None,
    kappa_gate: Optional[float] = None,
    use_hold_tail: Optional[bool] = None,
    p1_budget_aligned: Optional[bool] = None,
    p3_phi_tiebreak: Optional[float] = None,
    n_prior_rollouts: Optional[int] = None,
    online_ratio: Optional[float] = None,
    offline_prefill_roots: Optional[int] = None,
):
    """Strict bidirectional canonical tag <-> FULL parameter lock (B03 / R3-03 / R5-02; exact ints + finite floats!)."""
    t = str(tag)
    if t == 'p1_hist6_gmmv2':
        if (
            protocol_kind != 'P1' or not _exact_int(n_episodes, 50) or not _exact_int(num_samples, 300)
            or not _exact_int(num_elites, 30) or not _exact_int(n_iters, 6) or not _exact_int(pusht_n_iters, 8)
            or (not _eq_finite(reg_lambda, 0.02)) or (not _eq_finite(kappa_gate, 0.0)) or use_hold_tail is not True
        ):
            raise ValueError(f'Canonical P1 tag {t!r} contract violated: ep={n_episodes} P={num_samples} E={num_elites} I={n_iters}/{pusht_n_iters} reg={reg_lambda} kap={kappa_gate} tail={use_hold_tail}')
    elif t == 'p2_hist6_gmmv2':
        if (
            protocol_kind != 'P2' or not _exact_int(n_events, 48) or not _exact_int(num_samples, 256)
            or not _exact_int(num_elites, 32) or not _exact_int(n_iters, 4)
            or (not _eq_finite(reg_lambda, 0.01)) or (not _eq_finite(kappa_gate, 0.05))
        ):
            raise ValueError(f'Canonical P2 tag {t!r} contract violated: ev={n_events} P={num_samples} E={num_elites} I={n_iters} reg={reg_lambda} kap={kappa_gate}')
    elif t in ('p3_hist6_noE4_6B_Ldef_on20k', 'p3_hist6_p1budget_noE4_6B_Ldef_on20k', 'p3_hist6_noE4_6B_Ldef_on50k'):
        exp = {
            'p3_hist6_noE4_6B_Ldef_on20k': (20000, 128, 16, 4, 4, False),
            'p3_hist6_p1budget_noE4_6B_Ldef_on20k': (20000, 300, 30, 6, 8, True),
            'p3_hist6_noE4_6B_Ldef_on50k': (50000, 128, 16, 4, 4, False),
        }[t]
        e_steps, e_p, e_e, e_i, e_pi, e_p1a = exp
        e_upd = e_steps // BLOCK_STEPS_S59
        if (
            protocol_kind != 'P3' or not _exact_int(online_native_steps, e_steps)
            or not _exact_int(online_updates, e_upd)
            or not _exact_int(n_eval, 32) or not _exact_int(num_samples, e_p) or not _exact_int(num_elites, e_e)
            or not _exact_int(n_iters, e_i) or not _exact_int(pusht_n_iters, e_pi) or p1_budget_aligned is not e_p1a
            or (not _eq_finite(beta, 2.0))
            or (not _eq_finite(reg_lambda, 0.02))
            or (not _eq_finite(kappa_gate, 0.0))
            or use_hold_tail is not True
            or (not _eq_finite(p3_phi_tiebreak, 0.15))
            or not _exact_int(n_prior_rollouts, 16)
            or (not _eq_finite(online_ratio, 0.85))
            or not _exact_int(offline_prefill_roots, 1024)
        ):
            raise ValueError(
                f'Canonical P3 tag {t!r} contract violated: steps={online_native_steps} upd={online_updates} '
                f'n_eval={n_eval} P={num_samples} E={num_elites} I={n_iters}/{pusht_n_iters} p1a={p1_budget_aligned} '
                f'beta={beta} reg={reg_lambda} kap={kappa_gate} phi={p3_phi_tiebreak} npr={n_prior_rollouts} or={online_ratio}/{offline_prefill_roots}'
            )


def _ecc_trace_complete_s65n(
    trace,
    expected_final_uuid: Optional[str] = None,
    require_all_segments_closed: bool = True,
    require_final_uuid: bool = True,
    require_checkpoint: bool = False,
) -> bool:
    """Verify full segment-ordered start..end ECC trace with all 7 non-bool int counters, full UUID,
    non-empty recovery evidence on prior segments, mandatory final UUID lock, & zero faults."""
    if not isinstance(trace, list) or len(trace) < 2:
        return False
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        return False
    if not isinstance(trace[-1], dict) or trace[-1].get('event') != 'end':
        return False
    segments = []
    cur_seg = None
    for e in trace:
        if not isinstance(e, dict):
            return False
        ev = e.get('event')
        if ev not in ('start', 'checkpoint', 'end'):
            return False
        uid = e.get('uuid')
        if not isinstance(uid, str) or not uid.startswith('GPU-') or len(uid) < 12:
            return False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return False
        if int(e['index']) == 8 or int(e['ecc_uncorr_volatile']) != 0:
            return False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            return False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            return False
        if ev == 'checkpoint':
            sv = e.get('step')
            if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0:
                return False
        if ev == 'start':
            cur_seg = [e]
            segments.append(cur_seg)
        else:
            if cur_seg is None or cur_seg[-1].get('event') == 'end':
                return False
            if e['uuid'] != cur_seg[0]['uuid'] or int(e['index']) != int(cur_seg[0]['index']):
                return False
            cur_seg.append(e)
    if not segments:
        return False
    if require_all_segments_closed:
        if any(len(seg) < 2 or seg[-1]['event'] != 'end' for seg in segments):
            return False
    else:
        for seg in segments[:-1]:
            if len(seg) < 2 or seg[-1]['event'] not in ('checkpoint', 'end'):
                return False
        if len(segments[-1]) < 2 or segments[-1][-1]['event'] != 'end':
            return False
    if require_final_uuid:
        if not isinstance(expected_final_uuid, str) or not expected_final_uuid.startswith('GPU-') or len(expected_final_uuid) < 12:
            return False
        if segments[-1][-1]['uuid'] != expected_final_uuid:
            return False
    elif expected_final_uuid is not None and segments[-1][-1]['uuid'] != str(expected_final_uuid):
        return False
    if require_checkpoint and not any(e.get('event') == 'checkpoint' for e in trace):
        return False
    return True


def _validate_ckpt_provenance_lock_s65n(ckp: dict, label: str = 'ckpt_provenance'):
    """Strictly verify a provenance dict matches `APPROVED_T4_HIST6_LOCK_S65N` (used by merger & queue)."""
    lock = APPROVED_T4_HIST6_LOCK_S65N
    if not isinstance(ckp, dict) or ckp.get('identity_lock_verified') is not True:
        raise ValueError(f'{label}: missing identity_lock_verified=True')
    for k in ('arm_name', 'file_sha256', 'state_dict_sha256', 'n_params', 'steps', 'actual_optimizer_updates', 'best_step', 'seed', 'hist_steps'):
        if ckp.get(k) != lock[k]:
            raise ValueError(f'{label}: approved lock mismatch on {k!r}: {ckp.get(k)!r} != {lock[k]!r}')
    mc = ckp.get('model_cfg', {})
    if not isinstance(mc, dict):
        raise ValueError(f'{label}: missing model_cfg dict')
    for mk, mv in lock['required_model_cfg'].items():
        if mc.get(mk) != mv:
            raise ValueError(f'{label}: approved lock mismatch on model_cfg[{mk!r}]: {mc.get(mk)!r} != {mv!r}')


def _validate_p2_calib_payload_s65n(cal: dict, expected_fp: dict) -> bool:
    if not isinstance(cal, dict) or cal.get('calib_fingerprint') != expected_fp:
        return False
    pd = cal.get('per_domain')
    if not isinstance(pd, dict) or set(pd.keys()) != set(OFFICIAL_DOMAINS_S54):
        return False
    for dom in OFFICIAL_DOMAINS_S54:
        entry = pd[dom]
        oi, _ = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))
        for rk in ('eps_contact', 'eps_nocontact'):
            arr = np.asarray(entry.get(rk, []), dtype=np.float32)
            if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] != len(oi) or arr.shape[2] != len(dims):
                return False
            if not bool(np.isfinite(arr).all()):
                return False
    return True


def _atomic_dump_json_s65n(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f'{path.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_p, obj)
    os.replace(tmp_p, path)


@torch.no_grad()
def fit_or_load_p2_calib_hist6_s65n(
    adapter: Hist6WMAdapterS65N,
    domains: List[str],
    seed: int = 6501,
    gpu_uuid: Optional[str] = None,
) -> dict:
    """Fit H=1 contact / non-contact residual calibration directly on `t4_hist6` (NEVER reusing `b1_canon`!).
    Strictly matches Stage 65f canonical sampling (`ac_mpc_eval_s65f.py:133,215-231`):
      - `max_val_roots = 256` per domain, `max_res_per_class = 128`, `min_class_samples = 16` pooled fallback
        (NEVER fabricating synthetic zero-error residuals!), `rng = default_rng(6501 + DOMAIN_TO_ID[dom])`.
      - Protected by `fcntl.flock` + atomic `os.replace` + strict `calib_fingerprint` (8 `val.pt` SHA-256) +
        complete start/end `ecc_trace` recorded strictly for the ACTUAL fitting device and NEVER overwritten on read (R3-02)!
    """
    cal_dir = RES_S65N / 'calib'
    cal_dir.mkdir(parents=True, exist_ok=True)
    sd_short = adapter.ckpt_provenance['state_dict_sha256'][:12]
    cal_p = cal_dir / f'p2_val_calib_hist6_{sd_short}_s{int(seed)}.json'
    lock_p = cal_dir / f'p2_val_calib_hist6_{sd_short}_s{int(seed)}.lock'

    val_files_sha = {
        dom: _file_sha256(DATA_S65 / f'{dom}_val.pt')
        for dom in OFFICIAL_DOMAINS_S54
    }
    expected_fp = dict(
        ckpt_file_sha256=adapter.ckpt_provenance['file_sha256'],
        ckpt_state_dict_sha256=adapter.ckpt_provenance['state_dict_sha256'],
        seed=int(seed),
        protocol='stage65f_canonical_max256_sample128_pool16',
        max_val_roots=256,
        max_res_per_class=128,
        min_class_samples=16,
        val_files_sha256=val_files_sha,
    )

    with lock_p.open('w') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if cal_p.exists():
            cal = json.loads(cal_p.read_text(encoding='utf-8'))
            # Require valid payload, explicit fit_gpu_ref, AND complete healthy original start->end ECC trace matching fit_gpu_ref!
            if (
                _validate_p2_calib_payload_s65n(cal, expected_fp)
                and _ecc_trace_complete_s65n(
                    cal.get('ecc_trace'),
                    expected_final_uuid=cal.get('fit_gpu_ref'),
                    require_all_segments_closed=True,
                    require_final_uuid=True,
                )
            ):
                return cal

        fit_ecc = []
        anom_p = cal_dir / f'ecc_anomaly_p2_calib_s{int(seed)}_pid{os.getpid()}.json'
        ecc_s = resolve_and_assert_cuda_gpu_s65l(
            adapter.dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=fit_ecc,
            anomaly_save_path=anom_p, context='p2_calib_fit_start',
        )
        fit_gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

        val_nom_raw = load_split_all8_s65('val')
        val_nom_al, hist_mode = align_split_hist_for_model_s65m(val_nom_raw, HIST_STEPS_6_S65N)
        per_dom = {}
        for dom in OFFICIAL_DOMAINS_S54:
            d = val_nom_al[dom]
            oi, ei = _domain_obj_ee_slots(dom)
            dims = list(_active_pos_dims_s65d(dom))
            n = min(int(len(d['domain_id'])), 256)
            pose_all, ep_all = [], []
            for lo in range(0, n, 64):
                hi = min(n, lo + 64)
                b = {
                    k: d[k][lo:hi].to(adapter.dev)
                    for k in ('ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq', 'role', 'parts', 'part_mask', 'domain_id')
                    if k in d
                }
                b['a_node_seq'] = b['a_node_seq'][:, :, 0:1]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(adapter.dev.type == 'cuda'), cache_enabled=False):
                    out = adapter.raw.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
                pose_all.append(out['pose'][:, :, 0].float().cpu())
                ep_key = 'e_prob_max' if 'e_prob_max' in out else 'e_prob'
                ep_all.append(out[ep_key][:, :, 0].float().cpu())
            pose_h1 = torch.cat(pose_all, dim=0)
            ep_h1 = torch.cat(ep_all, dim=0)
            p_true_all = d['ent_fut'][:n, :, 0, oi][:, :, :, dims].float()
            vs_all = d['valid_step_fut'][:n, :, 0] > 0.5

            err_contact, err_nocontact = [], []
            for i in range(n):
                p_hat = pose_h1[i, :, oi][:, :, dims]
                p_true = p_true_all[i]
                vs = vs_all[i]
                for k in range(3):
                    if not bool(vs[k]):
                        continue
                    res_k = (p_true[k] - p_hat[k]).numpy()
                    pred_c = float(ep_h1[i, k][oi][:, ei].max().item()) > 0.15
                    (err_contact if pred_c else err_nocontact).append(res_k)

            all_e = err_contact + err_nocontact
            assert len(all_e) >= 16, f'{dom}: insufficient valid validation residuals ({len(all_e)})!'
            pooled_contact = len(err_contact) < 16
            pooled_nocontact = len(err_nocontact) < 16
            if pooled_contact:
                err_contact = all_e
            if pooled_nocontact:
                err_nocontact = all_e

            rng = np.random.default_rng(6501 + DOMAIN_TO_ID[dom])
            idx_c = rng.choice(len(err_contact), size=min(128, len(err_contact)), replace=False)
            idx_n = rng.choice(len(err_nocontact), size=min(128, len(err_nocontact)), replace=False)
            per_dom[dom] = dict(
                n_val_roots=n,
                n_val_contact=int(len(err_contact)),
                n_val_nocontact=int(len(err_nocontact)),
                used_pooled_fallback_contact=pooled_contact,
                used_pooled_fallback_nocontact=pooled_nocontact,
                eps_contact=np.stack([err_contact[j] for j in idx_c], axis=0).tolist(),
                eps_nocontact=np.stack([err_nocontact[j] for j in idx_n], axis=0).tolist(),
            )
        resolve_and_assert_cuda_gpu_s65l(
            adapter.dev, gpu_uuid=fit_gpu_ref, event='end', ecc_trace=fit_ecc,
            anomaly_save_path=anom_p, context='p2_calib_fit_end',
        )
        cal = dict(
            calib_fingerprint=expected_fp,
            ckpt_provenance=adapter.ckpt_provenance,
            val_hist_mode=hist_mode,
            fit_gpu_ref=fit_gpu_ref,
            ecc_trace=fit_ecc,
            per_domain=per_dom,
        )
        assert _validate_p2_calib_payload_s65n(cal, expected_fp) and _ecc_trace_complete_s65n(
            cal['ecc_trace'], expected_final_uuid=cal.get('fit_gpu_ref'), require_all_segments_closed=True, require_final_uuid=True,
        )
        _atomic_dump_json_s65n(cal_p, cal)
        return cal


# =============================================================================
# 4. Global Protocol 1 Runner (`run_p1_hist6_s65n`)
# =============================================================================

def run_p1_hist6_s65n(
    domains: List[str],
    tag: str = 'p1_hist6_gmmv2',
    n_episodes: int = 50,
    num_samples: int = 300,
    num_elites: int = 30,
    n_iters: int = 6,
    pusht_n_iters: int = 8,
    reg_lambda: float = 0.02,
    use_hold_tail: bool = True,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    if len(domains) == 0 or len(domains) != len(set(domains)) or not set(domains).issubset(set(OFFICIAL_DOMAINS_S54)):
        raise ValueError(f'P1 requires non-empty unique official domains, got {domains!r}')
    eff_pusht_iters = int(pusht_n_iters)
    _validate_canonical_tag_contract_s65n(
        'P1', tag, n_episodes=int(n_episodes), num_samples=int(num_samples),
        num_elites=int(num_elites), n_iters=int(n_iters), pusht_n_iters=eff_pusht_iters,
        reg_lambda=float(reg_lambda), kappa_gate=0.0, use_hold_tail=bool(use_hold_tail),
    )
    dev = torch.device(device)
    RES_S65N.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65N / f'ecc_anomaly_{tag}_{len(domains)}d_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p1_s65n_start_{tag}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    manifest = torch.load(DATA_S65E / 'manifest_fork25_50ep_s65e.pt', map_location='cpu', weights_only=False)
    adapter = Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=device, use_cudagraph=use_cudagraph)

    per_dom = {}
    for dom in domains:
        t0 = time.monotonic()
        adapter.reset_hist_telemetry()
        cg_snap_dom_start = adapter.cg_engine.stats()
        seg_uid = f'{os.getpid()}_{int(time.time() * 1000)}_{dom}'
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        iters_dom = eff_pusht_iters if dom == 'pusht' else int(n_iters)
        # Preserve default P1 tail domains (`L=1`) while respecting strict WM training coverage `H_eff + L_eff <= 5`!
        is_tail_dom = bool(use_hold_tail and dom in ('fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2'))
        h_base = 4 if is_tail_dom else 5
        l_base = 1 if is_tail_dom else 0

        early_s, strict_s, best_r, fin_r, anchor_rate, gmm_ent, plan_ms = [], [], [], [], [], [], []
        max_roll_obs = 0
        try:
            for ep in manifest[dom][:int(n_episodes)]:
                obs, hbuf = restore_env_with_hist6_s65n(env, dom, ep['restore_spec'])
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                ever, best_d = False, init_d
                warm_k, prev_a_end = None, None
                ep_anc_cnt, n_blks_run = 0, 0
                ep_ent = []

                for bi in range(10):
                    n_blks_run += 1
                    rem = 10 - bi
                    tp0 = time.perf_counter()
                    h_eff, l_eff = compute_effective_horizon_s65l(h_base, l_base, rem, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L)
                    r_ctx = adapter.prepare_root(dom, obs)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _score_p1(out_r, _ac, _kn):
                        p_end = out_r['pose'][:, -1]
                        s_end = p1_subgoal_potential_s65f(dom, p_end, x_goal_t[None])
                        if out_r['pose'].shape[1] > 1:
                            s_mid = p1_subgoal_potential_s65f(dom, out_r['pose'][:, :-1], x_goal_t[None, None]).mean(dim=1)
                            return 0.85 * s_end + 0.15 * s_mid
                        return s_end

                    cfg = CleanACMPCConfigV2(
                        horizon=h_eff, tail_blocks=l_eff, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=iters_dom, beta=2.0,
                        use_anchors=True, kappa_gate=0.0,
                        sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=float(reg_lambda),
                        n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
                    )
                    res_s = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx, _score_p1, cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        seed=65200 + ep['ep_id'] * 100 + bi,
                    )
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    max_roll_obs = max(max_roll_obs, int(res_s['total_rollout_blocks']))
                    a_exec_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc_cnt += 1
                    ep_ent.append(float(res_s['gmm_entropy']))
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs_raw, _, term, trunc, inf = env.step(a_exec_np)
                    if int(inf.get('exec_len', BLOCK_STEPS_S59)) == BLOCK_STEPS_S59:
                        hbuf.push(obs_raw, a_exec_np)
                    obs = hbuf.inject_into_obs(obs_raw)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                    ok_sub, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    ever = ever or ok_sub
                    if term or trunc:
                        break

                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_s.append(float(ever))
                strict_s.append(float(ok_fin))
                best_r.append(float(100.0 * (1.0 - best_d / max(init_d, 1e-6))))
                fin_r.append(float(100.0 * (1.0 - fin_d / max(init_d, 1e-6))))
                anchor_rate.append(float(ep_anc_cnt / max(1, n_blks_run)))
                gmm_ent.append(float(np.mean(ep_ent)) if ep_ent else 0.0)
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(early_s),
            early_stop_subgoal_success=float(np.mean(early_s)),
            strict_final_subgoal_success=float(np.mean(strict_s)),
            best_dist_reduction_pct=float(np.mean(best_r)),
            final_dist_reduction_pct=float(np.mean(fin_r)),
            anchor_exec_rate=float(np.mean(anchor_rate)),
            gmm_entropy_mean=float(np.mean(gmm_ent)),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            n_iters_dom=int(iters_dom),
            max_rollout_blocks_observed=int(max_roll_obs),
            hist6_telemetry=adapter.hist_telemetry_summary(),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P1-S65N {tag}] {dom:15s}: Early={r["early_stop_subgoal_success"]*100:5.1f}% '
            f'Strict={r["strict_final_subgoal_success"]*100:5.1f}% FinRed={r["final_dist_reduction_pct"]:+6.1f}% '
            f'Anc={r["anchor_exec_rate"]*100:4.1f}% hist6={r["hist6_telemetry"]["mean_valid_trans"]:.2f} '
            f'ms={r["plan_ms_per_block"]:.1f} ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p1_s65n_end_{tag}',
    )
    summary = compute_ctrl_summary_s65n('P1', per_dom, domains)
    out = dict(
        protocol=dict(
            controller='Fixed GMM-CEM v2 (solve_clean_ac_mpc_v2, K=3)',
            solver_entrypoint_qualname=_callable_qualname(solve_clean_ac_mpc_v2),
            protocol='P1', tag=tag, seed=int(seed), domains=list(domains),
            n_episodes=int(n_episodes), num_samples=int(num_samples), num_elites=int(num_elites),
            n_iters=int(n_iters), pusht_n_iters=eff_pusht_iters,
            use_anchors=True, reg_lambda=float(reg_lambda), kappa_gate=0.0,
            use_hold_tail=bool(use_hold_tail), max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
            sampler_mode='gmm_cem', gmm_components=3,
            gpu_ref=gpu_ref,
        ),
        ckpt_provenance=adapter.ckpt_provenance,
        cudagraph_rollout_stats=adapter.cg_engine.stats(),
        ecc_trace=ecc_trace,
        summary=summary,
        per_domain=per_dom,
    )
    out_p = out_path if out_path is not None else (RES_S65N / f'ctrl_{tag}_ep{int(n_episodes)}_d{len(domains)}_s{int(seed)}.json')
    dump_strict_json(out_p, out)
    print(f'[SAVED-P1-S65N] {out_p} -> Early={summary["early_stop_subgoal_success"]*100:.2f}% Strict={summary["strict_final_subgoal_success"]*100:.2f}%', flush=True)
    return out


# =============================================================================
# 5. Global Protocol 2 Runner (`run_p2_hist6_s65n`)
# =============================================================================

def run_p2_hist6_s65n(
    domains: List[str],
    tag: str = 'p2_hist6_gmmv2',
    n_events: int = 48,
    num_samples: int = 256,
    num_elites: int = 32,
    n_iters: int = 4,
    reg_lambda: float = 0.01,
    kappa_gate: float = 0.05,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    if len(domains) == 0 or len(domains) != len(set(domains)) or not set(domains).issubset(set(OFFICIAL_DOMAINS_S54)):
        raise ValueError(f'P2 requires non-empty unique official domains, got {domains!r}')
    _validate_canonical_tag_contract_s65n(
        'P2', tag, n_events=int(n_events), num_samples=int(num_samples),
        num_elites=int(num_elites), n_iters=int(n_iters), reg_lambda=float(reg_lambda), kappa_gate=float(kappa_gate),
    )
    dev = torch.device(device)
    RES_S65N.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65N / f'ecc_anomaly_{tag}_{len(domains)}d_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p2_s65n_start_{tag}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    adapter = Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=device, use_cudagraph=use_cudagraph)
    calib = fit_or_load_p2_calib_hist6_s65n(adapter, domains, seed=seed, gpu_uuid=gpu_ref)

    per_dom = {}
    for dom in domains:
        t0 = time.monotonic()
        adapter.reset_hist_telemetry()
        cg_snap_dom_start = adapter.cg_engine.stats()
        seg_uid = f'{os.getpid()}_{int(time.time() * 1000)}_{dom}'
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        full_cohort = manifest[dom]
        cohort_std_np = _compute_cohort_factual_std_s65d(dom, full_cohort)
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))
        cohort_std_t = torch.as_tensor(cohort_std_np, device=dev, dtype=torch.float32).view(len(oi), len(dims))
        eps_c = torch.as_tensor(calib['per_domain'][dom]['eps_contact'], device=dev, dtype=torch.float32)
        eps_n = torch.as_tensor(calib['per_domain'][dom]['eps_nocontact'], device=dev, dtype=torch.float32)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

        def _make_p2_scorer(x_goal_t: torch.Tensor):
            g_pos = x_goal_t[oi][:, dims]

            def _score_p2(out_r, _ac, _kn):
                p_hat = out_r['pose'][:, -1, oi][:, :, dims]
                diff = (p_hat - g_pos[None]) / cohort_std_t[None]
                rms = diff.pow(2).mean(dim=(-1, -2)).sqrt()
                ep_x = out_r['e_prob_max'][:, -1] if out_r['e_prob_max'] is not None else None
                if ep_x is not None:
                    is_c = (ep_x[:, oi][:, :, ei].amax(dim=(-1, -2)) > 0.15)
                else:
                    d_eo = torch.cdist(out_r['pose'][:, -1, oi, :3], out_r['pose'][:, -1, ei, :3]).amin(dim=(-1, -2))
                    is_c = (d_eo < 0.65)
                d_c = (p_hat[:, None] + eps_c[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_c = (d_c.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                d_n = (p_hat[:, None] + eps_n[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_n = (d_n.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                return torch.where(is_c, p_c, p_n) - 0.02 * rms.clamp_max(5.0)
            return _score_p2

        def _extract_zoh_end(hbuf_cur: RollingHist6BufferS65N):
            if codec.is_abs:
                last_a = hbuf_cur.last_raw_action_block()
                if last_a is not None:
                    return codec.undither_block_end(torch.as_tensor(last_a, device=dev, dtype=torch.float32))
            return None

        init_nontriv, os_std, os_comp, os_anc = [], [], [], []
        t16_any3, t17_std, t17_comp, plan_ms = [], [], [], []
        cfg = CleanACMPCConfigV2(
            horizon=1, tail_blocks=0, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters), beta=2.0,
            use_anchors=True, kappa_gate=float(kappa_gate),
            sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=float(reg_lambda),
            n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
        )
        try:
            for ev in full_cohort[:int(n_events)]:
                x_g1_np = ev['x_goal_h1']
                scorer_g1 = _make_p2_scorer(torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32))

                # 1-Shot
                obs0, hbuf0 = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                init_nontriv.append(bool(_rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np) >= 0.2))
                tp0 = time.perf_counter()
                r_ctx = adapter.prepare_root(dom, obs0)
                res1 = solve_clean_ac_mpc_v2(
                    adapter, codec, r_ctx, scorer_g1, cfg,
                    prev_action_end=_extract_zoh_end(hbuf0),
                    seed=65300 + ev['event_id'] * 13,
                )
                plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                o1, _, _, _, inf1 = env.step(res1['a_exec'].cpu().numpy().astype(np.float32))
                os_std.append(float(_rms_std_dist_s65d(dom, o1['x'], x_g1_np, cohort_std_np) < 0.2))
                os_comp.append(int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)
                os_anc.append(float(res1['executed_anchor']))

                # Table 16 (F1' 3 attempts with exact 6-step post-hoc cache surgery!)
                prev_att_a, prev_att_obs, any_ok = None, None, False
                for att in range(3):
                    obs_r, hbuf_r = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                    r_ctx_r = adapter.prepare_root(dom, obs_r)
                    if att >= 1 and prev_att_a is not None and prev_att_obs is not None:
                        r_ctx_r = adapter.apply_f1_prime_retry_reabduction_s65n(r_ctx_r, prev_att_a, prev_att_obs)
                    res_a = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx_r, scorer_g1, cfg,
                        prev_action_end=_extract_zoh_end(hbuf_r),
                        seed=65400 + ev['event_id'] * 31 + att * 97,
                    )
                    a_att_np = res_a['a_exec'].cpu().numpy().astype(np.float32)
                    o_att, _, _, _, inf_a = env.step(a_att_np)
                    any_ok = any_ok or bool(_rms_std_dist_s65d(dom, o_att['x'], x_g1_np, cohort_std_np) < 0.2)
                    if int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59:
                        prev_att_a, prev_att_obs = a_att_np, o_att
                    else:
                        prev_att_a, prev_att_obs = None, None
                t16_any3.append(float(any_ok))

                # Table 17 (3 consecutive H=1 blocks with rolling 6-step history!)
                obs_t17, hbuf_t17 = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                prev_a_t17 = _extract_zoh_end(hbuf_t17)
                t17_steps, t17_blks = 0, 0
                for st_i in range(3):
                    r_ctx_t = adapter.prepare_root(dom, obs_t17)
                    res_t = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx_t, scorer_g1, cfg,
                        prev_action_end=prev_a_t17,
                        seed=65500 + ev['event_id'] * 43 + st_i * 7,
                    )
                    a_t17_np = res_t['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_t17 = res_t['a_exec_end_undithered'].detach().clone()
                    obs_raw_t, _, tmr, trr, infr = env.step(a_t17_np)
                    ex_t = int(infr.get('exec_len', 5))
                    if ex_t == BLOCK_STEPS_S59:
                        hbuf_t17.push(obs_raw_t, a_t17_np)
                    obs_t17 = hbuf_t17.inject_into_obs(obs_raw_t)
                    t17_steps += ex_t
                    t17_blks += 1
                    if tmr or trr:
                        break
                t17_std.append(float(_rms_std_dist_s65d(dom, obs_t17['x'], x_g1_np, cohort_std_np) < 0.2))
                t17_comp.append(t17_blks == 3 and t17_steps == 15)
        finally:
            env.close()

        nt_idx = [i for i, f in enumerate(init_nontriv) if f]
        per_dom[dom] = dict(
            n_events=len(os_std),
            n_nontrivial_init=len(nt_idx),
            n_iters_dom=int(n_iters),
            oneshot=_agg_comp(os_std, os_comp),
            oneshot_nontrivial=_agg_comp([os_std[i] for i in nt_idx], [os_comp[i] for i in nt_idx]) if nt_idx else None,
            oneshot_anchor_rate=float(np.mean(os_anc)),
            t16_any3_all=float(np.mean(t16_any3)),
            t17=_agg_comp(t17_std, t17_comp),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            hist6_telemetry=adapter.hist_telemetry_summary(),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P2-S65N {tag}] {dom:15s}: 1S={r["oneshot"]["complete_only"]*100:5.1f}% '
            f'NT={r["oneshot_nontrivial"]["complete_only"]*100 if r["oneshot_nontrivial"] else 0:5.1f}% '
            f'Any3={r["t16_any3_all"]*100:5.1f}% T17={r["t17"]["complete_only"]*100:5.1f}% '
            f'hist6={r["hist6_telemetry"]["mean_valid_trans"]:.2f} ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p2_s65n_end_{tag}',
    )

    summary = compute_ctrl_summary_s65n('P2', per_dom, domains)
    out = dict(
        protocol=dict(
            controller='Fixed GMM-CEM v2 (solve_clean_ac_mpc_v2, K=3)',
            solver_entrypoint_qualname=_callable_qualname(solve_clean_ac_mpc_v2),
            protocol='P2', tag=tag, seed=int(seed), domains=list(domains),
            n_events=int(n_events), num_samples=int(num_samples), num_elites=int(num_elites),
            n_iters=int(n_iters), use_anchors=True, reg_lambda=float(reg_lambda),
            kappa_gate=float(kappa_gate), sampler_mode='gmm_cem', gmm_components=3,
            f1_prime_retry_reabduction=True,
            gpu_ref=gpu_ref,
        ),
        ckpt_provenance=adapter.ckpt_provenance,
        cudagraph_rollout_stats=adapter.cg_engine.stats(),
        ecc_trace=ecc_trace,
        summary=summary,
        per_domain=per_dom,
    )
    out_p = out_path if out_path is not None else (RES_S65N / f'ctrl_{tag}_ev{int(n_events)}_d{len(domains)}_s{int(seed)}.json')
    dump_strict_json(out_p, out)
    print(f'[SAVED-P2-S65N] {out_p} -> 1S={summary["oneshot_complete"]*100:.2f}% NT={summary["oneshot_nontrivial_complete"]*100:.2f}% T16={summary["t16_any3_all"]*100:.2f}% T17={summary["t17_complete"]*100:.2f}%', flush=True)
    return out


# =============================================================================
# 6. Global Protocol 3 Runner (`run_p3_hist6_s65n`): Items 3, 4a, 4b
# =============================================================================

def _run_exact_tail_substeps_hist6_s65n(
    env: OfficialEnvS65D, dom: str, ep_s: int, rem_steps: int,
    adapter: Hist6WMAdapterS65N, codec: ActionCodecS65F,
    score_fn_factory, cfg_kwargs: dict, prior, dev: torch.device, seed_step: int,
) -> tuple:
    """Exact 1..4 native-substep final block for hist6 adapter so executed steps == target native steps EXACTLY."""
    from whatif.stage54.official_envs_s54 import _recv_ipc, _send_ipc

    assert 1 <= int(rem_steps) < BLOCK_STEPS_S59
    if env._proc is not None:
        _send_ipc(env._proc, ('reset', dom, int(ep_s), int(rem_steps)))
        res = _recv_ipc(env._proc)
        ent = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        obs_raw = dict(**ent)
    else:
        obs_raw = env.reset(seed=int(ep_s))

    hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65N)
    hbuf.reset_from_obs(obs_raw)
    obs = hbuf.inject_into_obs(obs_raw)
    gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)
    r_ctx = adapter.prepare_root(dom, obs)
    cfg = CleanACMPCConfigV2(**cfg_kwargs)
    res_s = solve_clean_ac_mpc_v2(
        adapter, codec, r_ctx, score_fn_factory(gb_t, 0, 0), cfg,
        warm_knots=None, prev_action_end=None,
        prior_policy=prior, prior_codec=codec,
        goal_blocks_t=gb_t, tau_blocks=1, seed=int(seed_step),
    )
    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
    if env._proc is not None:
        _send_ipc(env._proc, ('step', a_np[:int(rem_steps)]))
        _, _, _, _, info = _recv_ipc(env._proc)
        exec_len = int(info.get('exec_len', int(rem_steps)))
        _send_ipc(env._proc, ('reset', dom, int(ep_s), BLOCK_STEPS_S59))
        _recv_ipc(env._proc)
    else:
        old_fs = env.frameskip
        env.frameskip = int(rem_steps)
        try:
            _, _, _, _, _, _, _, exec_len, _, _, _ = env._step_mujoco_once(a_np[:int(rem_steps)])
        finally:
            env.frameskip = old_fs
    assert 1 <= exec_len <= int(rem_steps)
    return int(exec_len), res_s


def run_p3_hist6_s65n(
    domains: List[str],
    tag: str = 'p3_hist6_noE4_6B_Ldef_on20k',
    online_native_steps: int = 20000,
    n_eval: int = 32,
    num_samples: int = 128,
    num_elites: int = 16,
    n_iters: int = 4,
    pusht_n_iters: Optional[int] = None,
    beta: float = 2.0,
    reg_lambda: float = 0.02,
    n_prior_rollouts: int = 16,
    online_ratio: float = 0.85,
    offline_prefill_roots: int = 1024,
    p3_phi_tiebreak: float = 0.15,
    offline_steps: int = 6000,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    p1_budget_aligned: bool = False,
    out_path: Optional[Path] = None,
) -> dict:
    """Global Protocol 3 Runner on `t4_hist6_actor_abd_20k` enforcing ALL user hard constraints:
      - GMM-CEM v2 (`solve_clean_ac_mpc_v2`, K=3, `warm`, `brake`, symmetric `J=S-R`, `H+L<=5`),
      - E4 STRICTLY REMOVED (`kappa_gate == 0.0`),
      - 6B Dual-Buffer De-Dilution (`online_ratio=0.85`, `offline_prefill_roots=1024`, `diluted=False`),
      - Default `L` (`use_hold_tail=True`, NEVER silently changed to `L=0`!),
      - Per-domain independent critic/prior training + per-domain atomic checkpoint/resume!
    """
    if len(domains) == 0 or len(domains) != len(set(domains)) or not set(domains).issubset(set(OFFICIAL_DOMAINS_S54)):
        raise ValueError(f'P3 requires non-empty unique official domains, got {domains!r}')
    # Hard preflight assertions on mandatory user constraints & B03 budget/tag consistency!
    assert _callable_qualname(solve_clean_ac_mpc_v2) == REQUIRED_SOLVER_QUALNAME_S65M
    assert abs(float(online_ratio) - 0.85) < 1e-6 and int(offline_prefill_roots) == 1024, (
        f'P3 MUST use 6B dual-buffer de-dilution (online_ratio=0.85, offline_prefill_roots=1024), got {online_ratio}/{offline_prefill_roots}'
    )
    assert float(reg_lambda) > 0.0 and int(n_prior_rollouts) == 16
    eff_pusht_iters = int(pusht_n_iters) if pusht_n_iters is not None else int(n_iters)
    if p1_budget_aligned:
        if not (int(num_samples) == 300 and int(num_elites) == 30 and int(n_iters) == 6 and eff_pusht_iters == 8):
            raise ValueError(
                f'p1_budget_aligned=True REQUIRES exact P1 search params (P=300, E=30, I=6, pusht=8), '
                f'got P={num_samples}, E={num_elites}, I={n_iters}, pusht={eff_pusht_iters}'
            )
        if int(online_native_steps) != 20000:
            raise ValueError(
                f'Item 4a (p1_budget_aligned=True) MUST keep online_native_steps=20000 cleanly separated from Item 4b (50k), got {online_native_steps}'
            )
    else:
        if 'p1budget' in str(tag).lower():
            raise ValueError(f'Tag {tag!r} claims p1budget while p1_budget_aligned=False!')
    if 'on50k' in str(tag).lower() and int(online_native_steps) != 50000:
        raise ValueError(f'Tag {tag!r} claims 50k while online_native_steps={online_native_steps}!')
    if 'on20k' in str(tag).lower() and int(online_native_steps) != 20000:
        raise ValueError(f'Tag {tag!r} claims 20k while online_native_steps={online_native_steps}!')
    _validate_canonical_tag_contract_s65n(
        'P3', tag, online_native_steps=int(online_native_steps),
        online_updates=int(online_native_steps) // BLOCK_STEPS_S59,
        n_eval=int(n_eval), num_samples=int(num_samples), num_elites=int(num_elites),
        n_iters=int(n_iters), pusht_n_iters=int(eff_pusht_iters),
        beta=float(beta), reg_lambda=float(reg_lambda), kappa_gate=0.0, use_hold_tail=True,
        p1_budget_aligned=bool(p1_budget_aligned), p3_phi_tiebreak=float(p3_phi_tiebreak),
        n_prior_rollouts=int(n_prior_rollouts), online_ratio=float(online_ratio),
        offline_prefill_roots=int(offline_prefill_roots),
    )
    use_hold_tail = True   # Default L strictly enforced — NEVER silently changed to L=0!
    kappa_gate = 0.0       # E4 strictly removed!

    dev = torch.device(device)
    RES_S65N.mkdir(parents=True, exist_ok=True)
    resume_dir = RES_S65N / 'p3_resume'
    resume_dir.mkdir(parents=True, exist_ok=True)

    ecc_trace = []
    ecc_p = RES_S65N / f'ecc_anomaly_{tag}_{len(domains)}d_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p3_s65n_start_{tag}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    train_shared_p3_components_s65f(
        seed=seed, offline_steps=offline_steps, batch_size=256, domains=list(domains), device=device, cw_centroid_squeeze=True,
    )
    adapter = Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=device, use_cudagraph=use_cudagraph)

    per_dom = {}
    for dom in domains:
        t0 = time.monotonic()
        adapter.reset_hist_telemetry()
        cg_snap_dom_start = adapter.cg_engine.stats()
        seg_uid = f'{os.getpid()}_{int(time.time() * 1000)}_{dom}'
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        ck_p = _shared_p3_ckpt_path_s65f(dom, True, offline_steps, seed)
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        critic = ResidualTerminalValueS65F(dom, int(ck['state_dim']), hid=256).to(dev)
        critic.load_state_dict(ck['critic_state'], strict=True)
        critic_targ = copy.deepcopy(critic).eval()
        for p in critic_targ.parameters():
            p.requires_grad_(False)
        prior = DistilledPriorPolicyS65F(dom, int(ck['state_dim']), int(ck['blk_param_dim']), hid=256).to(dev)
        prior.load_state_dict(ck['prior_state'], strict=True)

        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_p = torch.optim.AdamW(prior.parameters(), lr=3e-4, weight_decay=1e-4)

        dual_buf = DualEpisodeBufferS65M(dom, online_ratio=float(online_ratio), diluted_single_buf=False)
        for ep in _load_stage65_offline_episodes_s65f(dom, max_roots=int(offline_prefill_roots)):
            dual_buf.add_offline_episode(ep)

        eval_seeds = set()
        for _e in eval_manifest[dom][:int(n_eval)]:
            if isinstance(_e, dict):
                if 'seed' in _e:
                    eval_seeds.add(int(_e['seed']))
                if isinstance(_e.get('restore_spec'), dict) and 'seed' in _e['restore_spec']:
                    eval_seeds.add(int(_e['restore_spec']['seed']))
            else:
                eval_seeds.add(int(_e))

        on_seed_base = ONLINE_TRAIN_SEED_BASE_S65D + DOMAIN_TO_ID[dom] * 10000
        rng_pol = np.random.default_rng(int(seed) + 7001 + DOMAIN_TO_ID[dom] * 97)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

        h_base, l_base_def = P3_HORIZON_TAIL_S65F[dom]
        l_base = int(l_base_def)  # Default L strictly preserved!
        iters_dom = int(pusht_n_iters) if (pusht_n_iters is not None and dom == 'pusht') else int(n_iters)
        target_policy_updates = int(online_native_steps) // BLOCK_STEPS_S59

        n_online_steps_exec = 0
        n_online_eps = 0
        n_online_updates = 0
        n_online_env_blocks = 0
        n_online_gmmv2_calls = 0
        online_ep_any_curve = []
        online_gmm_ent = []
        max_roll_obs = 0
        max_tail_obs = 0
        max_sym_err_obs = 0.0
        n_sym_checks_obs = 0
        prior_wall_sec = 0.0
        prior_valid_trans_counts = []
        prior_cg_segments = []

        ctrl_src_sha = _file_sha256(ROOT / 'whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py')
        dom_eval_seeds_sha = _manifest_seeds_sha256_s65d({dom: eval_manifest[dom]}, int(n_eval))
        p3_resume_fp = dict(
            tag=tag, dom=dom, seed=int(seed),
            ckpt_file_sha256=adapter.ckpt_provenance['file_sha256'],
            ckpt_state_dict_sha256=adapter.ckpt_provenance['state_dict_sha256'],
            shared_p3_ckpt_sha256=_file_sha256(ck_p),
            offline_steps=int(offline_steps),
            n_eval=int(n_eval),
            eval_manifest_seeds_sha256=dom_eval_seeds_sha,
            p3_phi_tiebreak=float(p3_phi_tiebreak),
            target_online_native_steps=int(online_native_steps),
            num_samples=int(num_samples), num_elites=int(num_elites),
            n_iters=int(n_iters), pusht_n_iters=int(eff_pusht_iters),
            beta=float(beta), reg_lambda=float(reg_lambda),
            n_prior_rollouts=int(n_prior_rollouts), online_ratio=float(online_ratio),
            offline_prefill_roots=int(offline_prefill_roots), use_hold_tail=True,
            kappa_gate=0.0, p1_budget_aligned=bool(p1_budget_aligned),
            source_sha256=ctrl_src_sha,
        )

        # Resume support for long 50k runs (atomic per-domain resume checkpoint with full identity & telemetry preservation!)
        res_p = resume_dir / f'{tag}_{dom}_s{int(seed)}.resume.pt'
        if res_p.exists():
            rk = torch.load(res_p, map_location='cpu', weights_only=False)
            if rk.get('resume_fingerprint') != p3_resume_fp:
                raise RuntimeError(f'Refusing incompatible P3 resume checkpoint {res_p}: fingerprint mismatch!')
            if int(rk['n_online_steps_exec']) > int(online_native_steps):
                raise RuntimeError(f'Invalid P3 resume steps {rk["n_online_steps_exec"]} > {online_native_steps}')
            critic.load_state_dict(rk['critic_state'], strict=True)
            critic_targ.load_state_dict(rk['critic_targ_state'], strict=True)
            prior.load_state_dict(rk['prior_state'], strict=True)
            opt_c.load_state_dict(rk['opt_c_state'])
            opt_p.load_state_dict(rk['opt_p_state'])
            rng_pol.bit_generator.state = rk['rng_pol_state']
            if 'torch_cpu_rng_state' in rk:
                torch.set_rng_state(rk['torch_cpu_rng_state'])
            if dev.type == 'cuda' and rk.get('torch_cuda_rng_state') is not None:
                torch.cuda.set_rng_state(rk['torch_cuda_rng_state'], device=dev)
            for ep_r in rk['online_episodes_buf']:
                dual_buf.add_online_episode(ep_r)
            dual_buf.total_online_samples_drawn = int(rk['total_online_samples_drawn'])
            dual_buf.total_offline_samples_drawn = int(rk['total_offline_samples_drawn'])
            n_online_steps_exec = int(rk['n_online_steps_exec'])
            n_online_eps = int(rk['n_online_eps'])
            n_online_updates = int(rk['n_online_updates'])
            n_online_env_blocks = int(rk['n_online_env_blocks'])
            n_online_gmmv2_calls = int(rk['n_online_gmmv2_calls'])
            online_ep_any_curve = list(rk['online_ep_any_curve'])
            online_gmm_ent = list(rk['online_gmm_ent'])
            max_roll_obs = int(rk['max_roll_obs'])
            max_tail_obs = int(rk['max_tail_obs'])
            max_sym_err_obs = float(rk['max_sym_err_obs'])
            n_sym_checks_obs = int(rk['n_sym_checks_obs'])
            prior_wall_sec = float(rk.get('cumulative_wall_sec', 0.0))
            prior_valid_trans_counts = list(rk.get('valid_trans_counts', []))
            prior_cg_segments = list(rk.get('cudagraph_segments', []))
            ecc_trace = list(rk.get('ecc_trace', [])) + ecc_trace
            adapter._valid_trans_counts = list(prior_valid_trans_counts)
            print(f'[RESUME-P3-S65N {tag}] {dom}: resumed at steps={n_online_steps_exec}/{online_native_steps} eps={n_online_eps}', flush=True)

        def _make_p3_score_fn(gb_t_cur, tau_end_cur, tau_end_raw_cur):
            def _score(out_r, _ac, _kn):
                poses = out_r['pose']
                x_e = poses[:, -1]
                p_e = out_r['proprio'][:, -1]
                gb_e = gb_t_cur[None].expand(x_e.shape[0], -1, -1)
                tau_e = torch.full((x_e.shape[0],), float(tau_end_cur), device=dev, dtype=torch.float32)
                w_e = critic.value(x_e, p_e, gb_e, tau_e)
                s_all = native_score_s65f(dom, poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                j_val = torch.maximum(w_e, s_all.amax(dim=1))
                if float(p3_phi_tiebreak) > 0.0 and tau_end_raw_cur > 0:
                    phi_all = task_potential_s65f(dom, poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                    j_val = j_val + float(p3_phi_tiebreak) * phi_all.amax(dim=1)
                return j_val
            return _score

        try:
            while n_online_steps_exec + BLOCK_STEPS_S59 <= int(online_native_steps):
                ep_s = on_seed_base + n_online_eps
                assert ep_s not in eval_seeds, f'Seed leakage detected: {ep_s} in eval_seeds!'
                obs_raw = env.reset(seed=ep_s)
                hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65N)
                hbuf.reset_from_obs(obs_raw)
                obs = hbuf.inject_into_obs(obs_raw)
                gb_np = obs['goal_blocks'].copy()
                gb_t = torch.as_tensor(gb_np, device=dev, dtype=torch.float32)

                ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_ach = [], [], [], [], [], []
                warm_k, prev_a_end = None, None
                ep_any_on = False

                for bi in range(env.max_steps):
                    if n_online_steps_exec + BLOCK_STEPS_S59 > int(online_native_steps):
                        break
                    tau_rem = env.max_steps - bi
                    h_eff, l_eff = compute_effective_horizon_s65l(
                        h_base, l_base, tau_rem, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                    )
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    cfg = CleanACMPCConfigV2(
                        horizon=h_eff, tail_blocks=l_eff, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=iters_dom, beta=float(beta),
                        use_anchors=True, kappa_gate=kappa_gate,
                        sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=float(reg_lambda),
                        n_prior_rollouts=int(n_prior_rollouts), sampler_mode='gmm_cem', gmm_components=3,
                    )
                    res_s = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx, _make_p3_score_fn(gb_t, tau_end_raw, tau_end_raw), cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, prior_codec=codec,
                        goal_blocks_t=gb_t, tau_blocks=tau_rem,
                        seed=65900 + n_online_eps * 500 + bi,
                    )
                    n_online_gmmv2_calls += 1
                    max_roll_obs = max(max_roll_obs, int(res_s['total_rollout_blocks']))
                    max_tail_obs = max(max_tail_obs, int(res_s['l_eff']))
                    s_err, s_cnt = _check_step_unified_symmetry(res_s)
                    max_sym_err_obs = max(max_sym_err_obs, s_err)
                    n_sym_checks_obs += s_cnt
                    online_gmm_ent.append(float(res_s['gmm_entropy']))

                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs_n_raw, _, term, trunc, info = env.step(a_np)
                    n_online_env_blocks += 1
                    ex_len = int(info.get('exec_len', BLOCK_STEPS_S59))
                    if ex_len == BLOCK_STEPS_S59:
                        hbuf.push(obs_n_raw, a_np)
                    obs_n = hbuf.inject_into_obs(obs_n_raw)
                    x_next_t = torch.as_tensor(obs_n['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                    n_online_steps_exec += ex_len
                    ep_any_on = ep_any_on or bool(info.get('official_substep_any_success', False))
                    ep_x.append(obs['x'].copy())
                    ep_p.append(obs['proprio'].copy())
                    ep_xn.append(obs_n['x'].copy())
                    ep_pn.append(obs_n['proprio'].copy())
                    ep_a.append(a_np.copy())
                    ach = extract_achieved_goal_blocks_torch(dom, torch.from_numpy(obs_n['x'])[None])[0].numpy()
                    ep_ach.append(ach)
                    obs = obs_n
                    if term or trunc:
                        break

                online_ep_any_curve.append(float(ep_any_on))
                if ep_x:
                    dual_buf.add_online_episode(dict(
                        x=np.stack(ep_x), pro=np.stack(ep_p),
                        x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                        a_blk=np.stack(ep_a), achieved_next=np.stack(ep_ach),
                        goal_blocks=gb_np, T_max=env.max_steps, has_real_goal=True,
                    ))
                    critic.train()
                    prior.train()
                    n_u_ep = min(len(ep_x), max(0, target_policy_updates - n_online_updates))
                    for _ in range(n_u_ep):
                        b_mix = dual_buf.sample_mixed_batch(256, codec, rng_pol, dev, n_step=3, her_ratio=0.60)
                        update_critic_and_prior_any_s65m(
                            dom, critic, critic_targ, prior, opt_c, opt_p, b_mix, any_target=True,
                        )
                        n_online_updates += 1
                    critic.eval()
                    prior.eval()
                n_online_eps += 1

                if n_online_eps % 25 == 0:
                    resolve_and_assert_cuda_gpu_s65l(
                        dev, gpu_uuid=gpu_ref, event='checkpoint', step=int(n_online_steps_exec), ecc_trace=ecc_trace,
                        anomaly_save_path=ecc_p, context=f'p3_s65n_{tag}_{dom}_ep{n_online_eps}',
                    )
                    cur_cg_s = adapter.cg_engine.stats()
                    seg_delta = dict(
                        segment_id=seg_uid, dom=dom, gpu_ref=gpu_ref,
                        active=bool(cur_cg_s['active']),
                        n_graphs_captured=int(cur_cg_s['n_graphs_captured']),
                        delta_cg_replay_calls=int(cur_cg_s['n_cg_replay_calls'] - cg_snap_dom_start['n_cg_replay_calls']),
                        delta_eager_fallback_calls=int(cur_cg_s['n_eager_fallback_calls'] - cg_snap_dom_start['n_eager_fallback_calls']),
                    )
                    tmp_r = res_p.with_name(f'{res_p.name}.pid{os.getpid()}.tmp')
                    torch.save(dict(
                        resume_fingerprint=p3_resume_fp,
                        target_online_native_steps=int(online_native_steps),
                        critic_state={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                        critic_targ_state={k: v.detach().cpu() for k, v in critic_targ.state_dict().items()},
                        prior_state={k: v.detach().cpu() for k, v in prior.state_dict().items()},
                        opt_c_state=opt_c.state_dict(), opt_p_state=opt_p.state_dict(),
                        rng_pol_state=rng_pol.bit_generator.state,
                        torch_cpu_rng_state=torch.get_rng_state(),
                        torch_cuda_rng_state=(torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None),
                        online_episodes_buf=dual_buf.online_buf.episodes,
                        total_online_samples_drawn=int(dual_buf.total_online_samples_drawn),
                        total_offline_samples_drawn=int(dual_buf.total_offline_samples_drawn),
                        n_online_steps_exec=int(n_online_steps_exec),
                        n_online_eps=int(n_online_eps),
                        n_online_updates=int(n_online_updates),
                        n_online_env_blocks=int(n_online_env_blocks),
                        n_online_gmmv2_calls=int(n_online_gmmv2_calls),
                        online_ep_any_curve=online_ep_any_curve,
                        online_gmm_ent=online_gmm_ent,
                        max_roll_obs=int(max_roll_obs), max_tail_obs=int(max_tail_obs),
                        max_sym_err_obs=float(max_sym_err_obs), n_sym_checks_obs=int(n_sym_checks_obs),
                        cumulative_wall_sec=prior_wall_sec + float(time.monotonic() - t0),
                        valid_trans_counts=list(adapter._valid_trans_counts),
                        cudagraph_segments=prior_cg_segments + [seg_delta],
                        ecc_trace=list(ecc_trace),
                    ), tmp_r)
                    os.replace(tmp_r, res_p)
                    print(
                        f'  [P3-S65N {tag}] {dom} ep={n_online_eps} steps={n_online_steps_exec}/{online_native_steps} '
                        f'upd={n_online_updates}/{target_policy_updates} train_any={np.mean(online_ep_any_curve[-25:])*100:.1f}% '
                        f'cg_replays={adapter.cg_engine.n_cg_replay_calls} ({(time.monotonic()-t0)/60:.1f}m)',
                        flush=True,
                    )

            tail_idx = 0
            while n_online_steps_exec < int(online_native_steps):
                rem_sub = int(online_native_steps) - int(n_online_steps_exec)
                assert 1 <= rem_sub < BLOCK_STEPS_S59
                ep_s_tail = on_seed_base + n_online_eps + tail_idx
                assert ep_s_tail not in eval_seeds
                h_t, l_t = compute_effective_horizon_s65l(h_base, l_base, 1, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L)
                cfg_kw = dict(
                    horizon=h_t, tail_blocks=l_t, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                    num_samples=int(num_samples), num_elites=int(num_elites), n_iters=iters_dom, beta=float(beta),
                    use_anchors=True, kappa_gate=kappa_gate,
                    sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=float(reg_lambda),
                    n_prior_rollouts=int(n_prior_rollouts), sampler_mode='gmm_cem', gmm_components=3,
                )
                ex_tail, res_tail = _run_exact_tail_substeps_hist6_s65n(
                    env, dom, ep_s_tail, rem_sub, adapter, codec, _make_p3_score_fn, cfg_kw,
                    prior, dev, seed_step=65900 + (n_online_eps + tail_idx) * 500,
                )
                n_online_gmmv2_calls += 1
                n_online_env_blocks += 1
                n_online_steps_exec += ex_tail
                max_roll_obs = max(max_roll_obs, int(res_tail['total_rollout_blocks']))
                max_tail_obs = max(max_tail_obs, int(res_tail['l_eff']))
                s_err_t, s_cnt_t = _check_step_unified_symmetry(res_tail)
                max_sym_err_obs = max(max_sym_err_obs, s_err_t)
                n_sym_checks_obs += s_cnt_t
                online_gmm_ent.append(float(res_tail['gmm_entropy']))
                tail_idx += 1

            if n_online_updates < target_policy_updates and len(dual_buf.online_buf.episodes) > 0:
                critic.train()
                prior.train()
                while n_online_updates < target_policy_updates:
                    b_mix = dual_buf.sample_mixed_batch(256, codec, rng_pol, dev, n_step=3, her_ratio=0.60)
                    update_critic_and_prior_any_s65m(
                        dom, critic, critic_targ, prior, opt_c, opt_p, b_mix, any_target=True,
                    )
                    n_online_updates += 1
                critic.eval()
                prior.eval()

            assert int(n_online_steps_exec) == int(online_native_steps)
            assert int(n_online_updates) == int(target_policy_updates)
            assert n_online_gmmv2_calls == n_online_env_blocks

            # Held-out official evaluation (`n_eval=32`, ZERO updates during eval, real 6-step rolling history!)
            fin_succ, sub_any, nat_prim, ret_list, anc_rates, gmm_ents, plan_ms = [], [], [], [], [], [], []
            n_eval_env_blocks = 0
            n_eval_gmmv2_calls = 0

            for ei, ep_spec in enumerate(eval_manifest[dom][:int(n_eval)]):
                if isinstance(ep_spec, dict) and 'restore_spec' in ep_spec:
                    obs, hbuf = restore_env_with_hist6_s65n(env, dom, ep_spec['restore_spec'])
                else:
                    obs_raw = env.reset(seed=int(ep_spec))
                    hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65N)
                    hbuf.reset_from_obs(obs_raw)
                    obs = hbuf.inject_into_obs(obs_raw)
                gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)
                warm_k, prev_a_end = None, None
                ep_ret, ep_any, ep_fin, ep_frac, ep_max_r = 0.0, False, False, 0.0, 0.0
                ep_anc, ep_blks = 0, 0
                ep_ent = []

                for bi in range(env.max_steps):
                    ep_blks += 1
                    tau_rem = env.max_steps - bi
                    tp0 = time.perf_counter()
                    h_eff, l_eff = compute_effective_horizon_s65l(
                        h_base, l_base, tau_rem, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                    )
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    cfg = CleanACMPCConfigV2(
                        horizon=h_eff, tail_blocks=l_eff, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=iters_dom, beta=float(beta),
                        use_anchors=True, kappa_gate=kappa_gate,
                        sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=float(reg_lambda),
                        n_prior_rollouts=int(n_prior_rollouts), sampler_mode='gmm_cem', gmm_components=3,
                    )
                    res_s = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx, _make_p3_score_fn(gb_t, tau_end_raw, tau_end_raw), cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, prior_codec=codec,
                        goal_blocks_t=gb_t, tau_blocks=tau_rem,
                        seed=65700 + ei * 1000 + bi,
                    )
                    n_eval_gmmv2_calls += 1
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    max_roll_obs = max(max_roll_obs, int(res_s['total_rollout_blocks']))
                    max_tail_obs = max(max_tail_obs, int(res_s['l_eff']))
                    s_err_e, s_cnt_e = _check_step_unified_symmetry(res_s)
                    max_sym_err_obs = max(max_sym_err_obs, s_err_e)
                    n_sym_checks_obs += s_cnt_e
                    ep_ent.append(float(res_s['gmm_entropy']))
                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc += 1
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs_raw, rew, term, trunc, info = env.step(a_np)
                    n_eval_env_blocks += 1
                    if int(info.get('exec_len', BLOCK_STEPS_S59)) == BLOCK_STEPS_S59:
                        hbuf.push(obs_raw, a_np)
                    obs = hbuf.inject_into_obs(obs_raw)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                    ep_ret += float(rew)
                    ep_any = ep_any or bool(info.get('official_substep_any_success', False))
                    ep_fin = bool(info.get('official_success', False))
                    ep_frac = float(info.get('official_frac_success', float(ep_fin)))
                    ep_max_r = max(ep_max_r, float(info.get('official_substep_max_reward', ep_frac)))
                    if term or trunc:
                        break
                fin_succ.append(float(ep_fin))
                sub_any.append(float(ep_any))
                ret_list.append(float(ep_ret))
                anc_rates.append(float(ep_anc / max(1, ep_blks)))
                gmm_ents.append(float(np.mean(ep_ent)) if ep_ent else 0.0)
                if dom == 'pusht':
                    nat_prim.append(float(ep_max_r))
                elif dom.startswith('cw_'):
                    nat_prim.append(float(ep_frac))
                else:
                    nat_prim.append(float(ep_fin))
        finally:
            env.close()

        gmm_ent_eval_mean = float(np.mean(gmm_ents)) if gmm_ents else 0.0
        gmm_ent_on_mean = float(np.mean(online_gmm_ent)) if online_gmm_ent else 0.0
        assert n_eval_gmmv2_calls == n_eval_env_blocks
        assert gmm_ent_eval_mean > 0.0 and gmm_ent_on_mean > 0.0
        assert max_roll_obs <= TRAIN_HORIZON_CAP_S65L
        expected_sym_checks = 2 * (n_online_gmmv2_calls + n_eval_gmmv2_calls)
        anchor_sym_live = bool(n_sym_checks_obs == expected_sym_checks and max_sym_err_obs < 1e-5)
        assert anchor_sym_live

        cur_cg_dom_end = adapter.cg_engine.stats()
        dom_cg_seg = dict(
            segment_id=seg_uid, dom=dom, gpu_ref=gpu_ref,
            active=bool(cur_cg_dom_end['active']),
            n_graphs_captured=int(cur_cg_dom_end['n_graphs_captured']),
            delta_cg_replay_calls=int(cur_cg_dom_end['n_cg_replay_calls'] - cg_snap_dom_start['n_cg_replay_calls']),
            delta_eager_fallback_calls=int(cur_cg_dom_end['n_eager_fallback_calls'] - cg_snap_dom_start['n_eager_fallback_calls']),
        )
        tot_s = max(1, dual_buf.total_online_samples_drawn + dual_buf.total_offline_samples_drawn)
        per_dom[dom] = dict(
            n_episodes=len(fin_succ),
            official_substep_any_success_rate=float(np.mean(sub_any)),
            official_final_success_rate=float(np.mean(fin_succ)),
            official_native_primary_score=float(np.mean(nat_prim)),
            official_return_mean=float(np.mean(ret_list)),
            anchor_exec_rate=float(np.mean(anc_rates)),
            gmm_entropy_mean=gmm_ent_eval_mean,
            online_gmm_entropy_mean=gmm_ent_on_mean,
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            n_iters_dom=int(iters_dom),
            tail_blocks=int(max_tail_obs),
            max_rollout_blocks_observed=int(max_roll_obs),
            anchor_reg_symmetric=anchor_sym_live,
            max_anchor_sym_err_observed=float(max_sym_err_obs),
            online_native_steps=int(n_online_steps_exec),
            online_episodes=int(n_online_eps),
            online_env_blocks=int(n_online_env_blocks),
            online_gmmv2_calls=int(n_online_gmmv2_calls),
            online_prior_direct_calls=0,
            eval_env_blocks=int(n_eval_env_blocks),
            eval_gmmv2_calls=int(n_eval_gmmv2_calls),
            eval_prior_direct_calls=0,
            online_updates=int(n_online_updates),
            observed_online_sample_fraction=float(dual_buf.total_online_samples_drawn / tot_s),
            online_train_any_rate=float(np.mean(online_ep_any_curve)) if online_ep_any_curve else 0.0,
            hist6_telemetry=adapter.hist_telemetry_summary(),
            cudagraph_segments=prior_cg_segments + [dom_cg_seg],
            wall_sec=prior_wall_sec + float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P3-S65N {tag}] {dom:14s}: Any={r["official_substep_any_success_rate"]*100:5.1f}% '
            f'Fin={r["official_final_success_rate"]*100:5.1f}% Nat={r["official_native_primary_score"]*100:5.1f}% '
            f'Ret={r["official_return_mean"]:+6.2f} Anc={r["anchor_exec_rate"]*100:4.1f}% '
            f'OnFrac={r["observed_online_sample_fraction"]*100:4.1f}% hist6={r["hist6_telemetry"]["mean_valid_trans"]:.2f} '
            f'ms={r["plan_ms_per_block"]:.1f} ({r["wall_sec"]/60:.1f}m)',
            flush=True,
        )

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p3_s65n_end_{tag}',
    )

    summary = compute_ctrl_summary_s65n('P3', per_dom, domains)

    # Aggregate per-domain delta CUDA Graph segments cleanly (deduplicated by segment_id — ZERO double-counting, R3-04)!
    cur_cg = adapter.cg_engine.stats()
    cg_out_stats = _aggregate_p3_cg_segments_s65n(per_dom, domains, cur_cg)

    out = dict(
        protocol=dict(
            controller='Fixed GMM-CEM v2 (solve_clean_ac_mpc_v2, K=3; E4 removed, 6B dual-buffer, default L)',
            solver_entrypoint_qualname=_callable_qualname(solve_clean_ac_mpc_v2),
            protocol='P3_online_closed_loop',
            tag=tag,
            domains=list(domains),
            per_domain_independent_training=True,
            eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({d: eval_manifest[d] for d in domains}, int(n_eval)),
            online_native_steps_per_domain=int(online_native_steps),
            online_updates_per_domain=int(online_native_steps // BLOCK_STEPS_S59),
            n_eval=int(n_eval),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            pusht_n_iters=int(eff_pusht_iters),
            beta=float(beta),
            sampler_mode='gmm_cem',
            gmm_components=3,
            sampling_center_mode='warm',
            reg_center_mode='brake',
            reg_lambda=float(reg_lambda),
            p3_phi_tiebreak=float(p3_phi_tiebreak),
            n_prior_rollouts=int(n_prior_rollouts),
            use_anchors=True,
            kappa_gate=0.0,
            use_hold_tail=True,
            max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
            any_target_bellman=True,
            online_ratio=float(online_ratio),
            offline_prefill_roots=int(offline_prefill_roots),
            diluted_legacy_single_buf=False,
            p1_budget_aligned=bool(p1_budget_aligned),
            seed=int(seed),
            gpu_ref=gpu_ref,
        ),
        e4_removal_disclosure=E4_REMOVAL_DISCLOSURE_S65N,
        p3_p1_budget_decomposition=(P3_P1_BUDGET_DECOMPOSITION_S65N if p1_budget_aligned else None),
        ckpt_provenance=adapter.ckpt_provenance,
        cudagraph_rollout_stats=cg_out_stats,
        ecc_trace=ecc_trace,
        summary=summary,
        per_domain=per_dom,
    )
    out_p = out_path if out_path is not None else (RES_S65N / f'ctrl_{tag}_n{int(n_eval)}_d{len(domains)}_s{int(seed)}.json')
    _atomic_dump_json_s65n(out_p, out)
    print(
        f'[SAVED-P3-S65N] {out_p} -> Any={summary["official_substep_any_success_rate"]*100:.2f}% '
        f'Fin={summary["official_final_success_rate"]*100:.2f}% Nat={summary["official_native_primary_score"]*100:.2f}% '
        f'Ret={summary["official_return_mean"]:+.2f}',
        flush=True,
    )
    return out


def _aggregate_p3_cg_segments_s65n(per_dom: dict, domains: List[str], cur_cg: dict) -> dict:
    """Deduplicate per-domain delta CUDA Graph segments by `segment_id` across multi-domain & resumed runs (R3-04)."""
    seen_segs = {}
    for d in domains:
        for seg in per_dom[d].get('cudagraph_segments', []):
            sid = seg.get('segment_id', f'{d}_{len(seen_segs)}')
            seen_segs[sid] = seg
    dedup_segs = list(seen_segs.values())
    if dedup_segs:
        return dict(
            requested=bool(cur_cg['requested']),
            active=bool(all(s.get('active', False) for s in dedup_segs)),
            n_graphs_captured=int(max(s.get('n_graphs_captured', 0) for s in dedup_segs)),
            n_cg_replay_calls=int(sum(s.get('delta_cg_replay_calls', s.get('n_cg_replay_calls', 0)) for s in dedup_segs)),
            n_eager_fallback_calls=int(sum(s.get('delta_eager_fallback_calls', s.get('n_eager_fallback_calls', 0)) for s in dedup_segs)),
            n_segments=len(dedup_segs),
            segments=dedup_segs,
        )
    return cur_cg


# =============================================================================
# 7. Deterministic Per-Domain Shard Merger (`merge_ctrl_shards_s65n`)
# =============================================================================

def merge_ctrl_shards_s65n(tag: str, protocol_kind: str, shard_paths: List[Path], out_path: Path) -> dict:
    """Deterministically merge 8-domain controller shard JSONs with single-read atomic SHA, shared protocol-field lock,
    domain-set & manifest checks (B05 / R5-02)."""
    assert len(shard_paths) >= 1
    shards = []
    shard_sha_map = {}
    for sp in shard_paths:
        raw_b = Path(sp).read_bytes()
        shard_sha_map[str(Path(sp).resolve())] = hashlib.sha256(raw_b).hexdigest()
        shards.append(json.loads(raw_b.decode('utf-8')))
    ref = shards[0]
    ref_p = ref['protocol']
    ref_ck = ref['ckpt_provenance']
    expected_domains = set(OFFICIAL_DOMAINS_S54)

    if protocol_kind not in ('P1', 'P2', 'P3'):
        raise ValueError(f'Unknown protocol_kind={protocol_kind}')
    common_proto_keys = REQUIRED_CTRL_PROTO_KEYS_S65N['common']
    extra_proto_keys = REQUIRED_CTRL_PROTO_KEYS_S65N[protocol_kind]

    merged_per_dom = {}
    merged_ecc = []
    merged_cg = []
    gpu_refs_by_dom = {}
    for sh, sp in zip(shards, shard_paths):
        sh_ck = sh.get('ckpt_provenance', {})
        # Strictly verify EVERY shard directly against APPROVED_T4_HIST6_LOCK_S65N (not merely shard-0!)
        _validate_ckpt_provenance_lock_s65n(sh_ck, label=f'shard {sp}')
        for ck_k in ('arm_name', 'file_sha256', 'state_dict_sha256', 'n_params', 'steps', 'actual_optimizer_updates', 'best_step', 'seed', 'hist_steps', 'model_cfg'):
            if sh_ck.get(ck_k) != ref_ck.get(ck_k):
                raise ValueError(f'Checkpoint provenance mismatch on {ck_k!r} in shard {sp}')
        sh_p = sh.get('protocol', {})
        if sh_p.get('tag') != tag:
            raise ValueError(f'Tag mismatch in shard {sp}: {sh_p.get("tag")} != {tag}')
        _validate_ctrl_protocol_fields_s65n(protocol_kind, sh_p, label=f'shard {sp}')
        for pk in common_proto_keys + extra_proto_keys:
            if sh_p[pk] != ref_p.get(pk):
                raise ValueError(f'Protocol/budget mismatch on {pk!r} in shard {sp}: {sh_p[pk]} != {ref_p.get(pk)}')
        # Enforce canonical tag <-> FULL parameter contract on every shard!
        _validate_canonical_tag_contract_s65n(
            protocol_kind, tag,
            n_episodes=sh_p.get('n_episodes'), n_events=sh_p.get('n_events'), n_eval=sh_p.get('n_eval'),
            online_native_steps=sh_p.get('online_native_steps_per_domain'),
            online_updates=sh_p.get('online_updates_per_domain'),
            num_samples=sh_p.get('num_samples'), num_elites=sh_p.get('num_elites'),
            n_iters=sh_p.get('n_iters'), pusht_n_iters=sh_p.get('pusht_n_iters'),
            beta=sh_p.get('beta'), reg_lambda=sh_p.get('reg_lambda'), kappa_gate=sh_p.get('kappa_gate'),
            use_hold_tail=sh_p.get('use_hold_tail'), p1_budget_aligned=sh_p.get('p1_budget_aligned'),
            p3_phi_tiebreak=sh_p.get('p3_phi_tiebreak'), n_prior_rollouts=sh_p.get('n_prior_rollouts'),
            online_ratio=sh_p.get('online_ratio'), offline_prefill_roots=sh_p.get('offline_prefill_roots'),
        )
        if protocol_kind == 'P3':
            if int(sh_p['online_updates_per_domain']) != int(sh_p['online_native_steps_per_domain']) // BLOCK_STEPS_S59:
                raise ValueError(f'P3 online_updates_per_domain != online_native_steps // 5 in {sp}')
        sh_doms = set(sh.get('per_domain', {}).keys())
        unknown = sh_doms - expected_domains
        if unknown:
            raise ValueError(f'Unknown/unexpected domains {sorted(unknown)} in shard {sp}')
        raw_sh_doms = sh_p.get('domains')
        if not isinstance(raw_sh_doms, list) or len(raw_sh_doms) != len(set(raw_sh_doms)) or set(raw_sh_doms) != sh_doms:
            raise ValueError(f'Shard protocol.domains {raw_sh_doms!r} invalid/duplicate or != per_domain keys {sorted(sh_doms)} in {sp}')
        for d, v in sh['per_domain'].items():
            if d in merged_per_dom:
                raise ValueError(f'Duplicate domain {d} in shard {sp}')
            _validate_ctrl_per_domain_metrics_s65n(protocol_kind, d, v, ref_p, label=f'shard {sp}')
            merged_per_dom[d] = v
            gpu_refs_by_dom[d] = sh_p.get('gpu_ref')
        _validate_ctrl_cudagraph_stats_s65n(sh.get('cudagraph_rollout_stats'), label=f'shard {sp}')
        if not _ecc_trace_complete_s65n(
            sh.get('ecc_trace'),
            expected_final_uuid=sh_p.get('gpu_ref'),
            require_all_segments_closed=(protocol_kind != 'P3'),
            require_final_uuid=True,
            require_checkpoint=(protocol_kind == 'P3' and int(ref_p['online_native_steps_per_domain']) >= 20000),
        ):
            raise ValueError(f'Incomplete or unhealthy ECC trace in shard {sp}')
        merged_ecc.extend(sh.get('ecc_trace', []))
        merged_cg.append({**sh['cudagraph_rollout_stats'], 'domains': sh_p['domains'], 'gpu_ref': sh_p.get('gpu_ref')})

    missing = [d for d in OFFICIAL_DOMAINS_S54 if d not in merged_per_dom]
    if missing:
        raise ValueError(f'Cannot merge {tag}: missing domains {missing}')

    doms = list(OFFICIAL_DOMAINS_S54)
    summary = compute_ctrl_summary_s65n(protocol_kind, merged_per_dom, doms)

    merged = dict(ref)
    merged_proto = dict(
        ref_p, domains=doms, merged_from_shards=[str(p) for p in shard_paths],
        merged_shard_sha256=shard_sha_map, gpu_refs_by_domain=gpu_refs_by_dom,
    )
    merged_proto.pop('gpu_ref', None)
    if protocol_kind == 'P3':
        eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
        for sh, sp in zip(shards, shard_paths):
            exp_sh_sha = _manifest_seeds_sha256_s65d({d: eval_manifest[d] for d in sh['protocol']['domains']}, int(ref_p['n_eval']))
            if sh['protocol'].get('eval_manifest_seeds_sha256') != exp_sh_sha:
                raise ValueError(f'Manifest seeds SHA mismatch in shard {sp}')
        merged_proto['eval_manifest_seeds_sha256'] = _manifest_seeds_sha256_s65d(
            {d: eval_manifest[d] for d in doms}, int(ref_p['n_eval']),
        )
    merged['protocol'] = merged_proto
    merged['cudagraph_rollout_stats_per_shard'] = merged_cg
    tot_g = int(sum(x.get('n_graphs_captured', 0) for x in merged_cg))
    tot_r = int(sum(x.get('n_cg_replay_calls', 0) for x in merged_cg))
    tot_f = int(sum(x.get('n_eager_fallback_calls', 0) for x in merged_cg))
    merged['cudagraph_rollout_stats'] = dict(
        active=bool(all(x.get('active', False) for x in merged_cg)),
        all_shards_active=bool(all(x.get('active', False) for x in merged_cg)),
        n_graphs_captured=tot_g,
        n_cg_replay_calls=tot_r,
        n_eager_fallback_calls=tot_f,
        total_graphs_captured=tot_g,
        total_cg_replay_calls=tot_r,
        total_eager_fallback_calls=tot_f,
    )
    merged['ecc_trace'] = merged_ecc
    merged['summary'] = summary
    merged['per_domain'] = {d: merged_per_dom[d] for d in doms}
    _atomic_dump_json_s65n(out_path, merged)
    print(f'[MERGED-CTRL-S65N] {tag} ({protocol_kind}) -> {out_path}', flush=True)
    return merged


# =============================================================================
# 8. Comprehensive Pre-Launch Controller Verification (`verify_ctrl_s65n`)
# =============================================================================

def verify_ctrl_s65n(device: str = 'cuda:0', seed: int = 6501, gpu_uuid: Optional[str] = None) -> dict:
    """Comprehensive pre-launch verification of ALL formal control paths (B01-B06):
      1. Identity-locked loader (`APPROVED_T4_HIST6_LOCK_S65N`) + negative rejection test on tampered lock.
      2. Frame-by-frame, action-by-action, mask-by-mask verification of `RollingHist6BufferS65N` & `restore_env_with_hist6_s65n`.
      3. CUDA Graph rollout parity across shapes `(P, H)` AND across DIFFERENT root states, DIFFERENT history caches,
         and CROSS-DOMAIN alternating replays (`fetch_push` <-> `pusht` <-> `cw_pushing`), plus STRICT `speedup_x > 1.0`
         and verified zero-capacity eager fallback.
      4. Real P2 calibration (`fit_or_load_p2_calib_hist6_s65n`, Stage 65f canonical rules, zero fabricated zeros)
         + real closed-loop P2 `F1'` retry trajectory in MuJoCo!
      5. Real closed-loop P1 mini-step (`P=300, E=30, I=6`), real closed-loop P3 with `n_prior_rollouts=16`, real
         `critic` + `prior` + `DualEpisodeBufferS65M (85/15)` update + `I=6` (4a budget) + exact tail substeps +
         atomic `.resume.pt` save/reload roundtrip!
      6. Strict B05 merger negative tests (rejects budget mismatch, unknown domain, wrong checkpoint SHA) + B03 tag guards!
    """
    dev = torch.device(device)
    RES_S65N.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65N / f'ecc_anomaly_verify_ctrl_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_ctrl_s65n_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    # 1. Identity-locked loader + negative rejection test (B01)
    adapter_cg = Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=device, use_cudagraph=True)
    adapter_eg = Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=device, use_cudagraph=False)
    assert adapter_cg.ckpt_provenance['identity_lock_verified'] is True
    bad_lock_rejected = False
    try:
        bad_lock = dict(APPROVED_T4_HIST6_LOCK_S65N, file_sha256='0' * 64)
        Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=device, use_cudagraph=False, expected_lock=bad_lock)
    except ValueError:
        bad_lock_rejected = True
    assert bad_lock_rejected

    # 2. Frame-by-frame / action-by-action / mask-by-mask RollingHist6 verification (B06)
    man_p1 = torch.load(DATA_S65E / 'manifest_fork25_50ep_s65e.pt', map_location='cpu', weights_only=False)
    hist_audit = {}
    root_obs_by_dom = {}
    for dom in ('fetch_push', 'pusht', 'ogbench_single', 'cw_pushing'):
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        try:
            obs_r, hbuf = restore_env_with_hist6_s65n(env, dom, man_p1[dom][0]['restore_spec'])
            root_obs_by_dom[dom] = obs_r
            init_tr = hbuf.n_valid_transitions()
            hv = obs_r['hist_valid']
            for fi in range(HIST_FRAMES_6_S65N):
                if hv[fi] < 0.5:
                    assert float(np.abs(obs_r['ent_hist'][fi]).max()) == 0.0
                    assert float(np.abs(obs_r['pro_hist'][fi]).max()) == 0.0
            # Step 7 real blocks from reset and assert EXACT frame/action/mask correspondence!
            obs0 = env.reset(seed=9300000 + DOMAIN_TO_ID[dom] * 10)
            hb_p3 = RollingHist6BufferS65N(dom)
            hb_p3.reset_from_obs(obs0)
            gt_x = [obs0['x'].copy()]
            gt_p = [obs0['proprio'].copy()]
            gt_a = []
            seq_counts = [hb_p3.n_valid_transitions()]
            codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
            rng_act = np.random.default_rng(77 + DOMAIN_TO_ID[dom])
            for st_k in range(7):
                a_blk = rng_act.uniform(-0.3, 0.3, size=(BLOCK_STEPS_S59, codec.adim)).astype(np.float32)
                on, _, tm, tr, inf = env.step(a_blk)
                if int(inf.get('exec_len', 5)) == 5:
                    hb_p3.push(on, a_blk)
                    gt_x.append(on['x'].copy())
                    gt_p.append(on['proprio'].copy())
                    gt_a.append(a_blk.copy())
                    # Verify exact frame-by-frame, action-by-action, mask-by-mask match!
                    k_f = min(len(gt_x), HIST_FRAMES_6_S65N)
                    for offset in range(k_f):
                        assert np.allclose(hb_p3.ent_hist[-1 - offset], gt_x[-1 - offset], atol=1e-6)
                        assert np.allclose(hb_p3.pro_hist[-1 - offset], gt_p[-1 - offset], atol=1e-6)
                        assert hb_p3.hist_valid[-1 - offset] == 1.0
                    for lead in range(HIST_FRAMES_6_S65N - k_f):
                        assert hb_p3.hist_valid[lead] == 0.0 and float(np.abs(hb_p3.ent_hist[lead]).max()) == 0.0
                    k_a = min(len(gt_a), HIST_STEPS_6_S65N)
                    for offset_a in range(k_a):
                        assert np.allclose(hb_p3.act_hist_raw[-1 - offset_a], gt_a[-1 - offset_a], atol=1e-6)
                        exp_node = block_raw_to_pure_graph_node_action(dom, gt_a[-1 - offset_a])
                        assert np.allclose(hb_p3.act_hist_node[-1 - offset_a], exp_node, atol=1e-6)
                seq_counts.append(hb_p3.n_valid_transitions())
                if tm or tr:
                    break
            assert seq_counts[0] == 0 and seq_counts[-1] == 6, f'{dom}: rolling hist6 failed: {seq_counts}'
            hist_audit[dom] = dict(p1_preroot_valid_trans=init_tr, p3_rolling_progression=seq_counts, frame_action_mask_exact=True)
        finally:
            env.close()

    # 3. CUDA Graph Rollout Parity across shapes + DIFFERENT root states / history caches / CROSS-DOMAIN replays!
    r_fp_cg = adapter_cg.prepare_root('fetch_push', root_obs_by_dom['fetch_push'])
    r_fp_eg = adapter_eg.prepare_root('fetch_push', root_obs_by_dom['fetch_push'])
    r_pt_cg = adapter_cg.prepare_root('pusht', root_obs_by_dom['pusht'])
    r_pt_eg = adapter_eg.prepare_root('pusht', root_obs_by_dom['pusht'])
    r_cw_cg = adapter_cg.prepare_root('cw_pushing', root_obs_by_dom['cw_pushing'])
    r_cw_eg = adapter_eg.prepare_root('cw_pushing', root_obs_by_dom['cw_pushing'])

    cg_parity = {}
    torch.manual_seed(1234)
    for (p_sz, h_sz) in ((2, 4), (16, 4), (128, 4), (300, 5), (256, 1)):
        a_rand = torch.empty((p_sz, h_sz, 5, 4), device=dev).uniform_(-0.8, 0.8)
        o_eg = adapter_eg.rollout_candidates(r_fp_eg, a_rand)
        o_cg = adapter_cg.rollout_candidates(r_fp_cg, a_rand)
        d_pose = float((o_eg['pose'] - o_cg['pose']).abs().max().item())
        d_pro = float((o_eg['proprio'] - o_cg['proprio']).abs().max().item())
        d_ep = float((o_eg['e_prob_max'] - o_cg['e_prob_max']).abs().max().item())
        assert d_pose < 1e-4 and d_pro < 1e-4 and d_ep < 1e-4
        cg_parity[f'P{p_sz}_H{h_sz}'] = dict(max_pose_diff=d_pose, max_pro_diff=d_pro, max_ep_diff=d_ep)

    # Cross-domain AND same-domain DIFFERENT-root alternating replay on the EXACT same captured shape (P=128, H=4)!
    env_fp_alt = OfficialEnvS65D('fetch_push', frameskip=BLOCK_STEPS_S59)
    try:
        obs_fp_root1, _ = restore_env_with_hist6_s65n(env_fp_alt, 'fetch_push', man_p1['fetch_push'][1]['restore_spec'])
    finally:
        env_fp_alt.close()
    assert not np.allclose(obs_fp_root1['x'], root_obs_by_dom['fetch_push']['x'], atol=1e-4), 'Expected distinct fetch_push root 1!'
    r_fp1_cg = adapter_cg.prepare_root('fetch_push', obs_fp_root1)
    r_fp1_eg = adapter_eg.prepare_root('fetch_push', obs_fp_root1)

    cross_dom_parity = {}
    for dom_k, rc_cg, rc_eg in (
        ('pusht', r_pt_cg, r_pt_eg),
        ('cw_pushing', r_cw_cg, r_cw_eg),
        ('fetch_push_distinct_root1', r_fp1_cg, r_fp1_eg),
    ):
        adim_k = int(OFFICIAL_SPEC_S59[rc_cg['dom']]['act_dim'])
        a_k = torch.empty((128, 4, 5, adim_k), device=dev).uniform_(-0.8, 0.8)
        oe = adapter_eg.rollout_candidates(rc_eg, a_k)
        oc = adapter_cg.rollout_candidates(rc_cg, a_k)
        dp = float((oe['pose'] - oc['pose']).abs().max().item())
        dpr = float((oe['proprio'] - oc['proprio']).abs().max().item())
        assert dp < 1e-4 and dpr < 1e-4, f'Cross-domain/distinct-root CG replay mismatch on {dom_k}: {dp}, {dpr}'
        cross_dom_parity[dom_k] = dict(max_pose_diff=dp, max_pro_diff=dpr)

    # Benchmark P=128, H=4 and P=300, H=5 speedup (STRICT `speedup_x > 1.0`!)
    cg_timing = {}
    for (p_sz, h_sz) in ((128, 4), (300, 5)):
        a_t = torch.empty((p_sz, h_sz, 5, 4), device=dev).uniform_(-0.8, 0.8)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            adapter_eg.rollout_candidates(r_fp_eg, a_t)
        torch.cuda.synchronize(dev)
        ms_eg = (time.perf_counter() - t0) * 1000.0 / 10.0

        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        for _ in range(20):
            adapter_cg.rollout_candidates(r_fp_cg, a_t)
        torch.cuda.synchronize(dev)
        ms_cg = (time.perf_counter() - t1) * 1000.0 / 20.0
        sp_x = float(ms_eg / max(1e-3, ms_cg))
        assert sp_x > 1.0, f'Controller CUDA Graph speedup {sp_x:.2f}x <= 1.0 on P{p_sz}_H{h_sz}!'
        cg_timing[f'P{p_sz}_H{h_sz}'] = dict(eager_ms=ms_eg, cg_ms=ms_cg, speedup_x=sp_x)

    # Verify fallback path cleanly works when `max_cached_graphs=0`
    eng_fb = CUDAGraphRolloutEngineS65N(adapter_cg.raw, dev, enabled=True, max_cached_graphs=0)
    a_fb = block_raw_to_pure_graph_node_action('fetch_push', torch.zeros((4, 2, 5, 4), device=dev))[None]
    o_fb = eng_fb.rollout(r_fp_cg, a_fb)
    assert eng_fb.n_eager_fallback_calls == 1 and eng_fb.stats()['active'] is False and torch.isfinite(o_fb['pose']).all()

    # 4. Real P2 Calibration (Stage 65f rules, own complete start->end ECC trace NEVER overwritten on read!) + Formal P1/P2!
    cal_p2 = fit_or_load_p2_calib_hist6_s65n(adapter_cg, list(OFFICIAL_DOMAINS_S54), seed=seed, gpu_uuid=gpu_ref)
    assert cal_p2['calib_fingerprint']['protocol'] == 'stage65f_canonical_max256_sample128_pool16'
    assert _ecc_trace_complete_s65n(
        cal_p2.get('ecc_trace'), expected_final_uuid=cal_p2.get('fit_gpu_ref'),
        require_all_segments_closed=True, require_final_uuid=True,
    )
    assert all(len(cal_p2['per_domain'][d]['eps_contact']) >= 16 and len(cal_p2['per_domain'][d]['eps_nocontact']) >= 16 for d in OFFICIAL_DOMAINS_S54)

    with tempfile.TemporaryDirectory() as td_ep:
        td_ep_p = Path(td_ep)
        p1_sm_p = td_ep_p / 'smoke_p1.json'
        p2_sm_p = td_ep_p / 'smoke_p2.json'
        p1_sm = run_p1_hist6_s65n(
            ['fetch_push'], tag='smoke_verify_p1', n_episodes=1, num_samples=300, num_elites=30, n_iters=6,
            seed=seed, device=device, gpu_uuid=gpu_ref, use_cudagraph=True, out_path=p1_sm_p,
        )
        p2_sm = run_p2_hist6_s65n(
            ['fetch_push'], tag='smoke_verify_p2', n_events=1, num_samples=256, num_elites=32, n_iters=4,
            seed=seed, device=device, gpu_uuid=gpu_ref, use_cudagraph=True, out_path=p2_sm_p,
        )
        assert p1_sm_p.exists() and p1_sm['per_domain']['fetch_push']['n_episodes'] == 1
        assert p2_sm_p.exists() and p2_sm['per_domain']['fetch_push']['n_events'] == 1
        formal_p1_p2_smoke = dict(
            p1_n_episodes=p1_sm['per_domain']['fetch_push']['n_episodes'],
            p1_cg_active=p1_sm['cudagraph_rollout_stats']['active'],
            p2_n_events=p2_sm['per_domain']['fetch_push']['n_events'],
            p2_cg_active=p2_sm['cudagraph_rollout_stats']['active'],
        )

    man_p2 = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    env_fp = OfficialEnvS65D('fetch_push', frameskip=BLOCK_STEPS_S59)
    try:
        # Full closed-loop P2 `F1'` retry (attempt 0 planned -> real MuJoCo step -> restore -> re-abduct -> attempt 1 planned -> step)!
        obs_p2, _ = restore_env_with_hist6_s65n(env_fp, 'fetch_push', man_p2['fetch_push'][0]['restore_spec'])
        r_p2_0 = adapter_cg.prepare_root('fetch_push', obs_p2)
        codec_fp = ActionCodecS65F('fetch_push', use_delta_param=True, cw_centroid_squeeze=True)
        gb_p2 = torch.as_tensor(obs_p2['goal_blocks'].copy(), device=dev, dtype=torch.float32)
        cfg_p2_sm = CleanACMPCConfigV2(
            horizon=1, tail_blocks=0, max_rollout_blocks=5, num_samples=256, num_elites=32, n_iters=4, beta=2.0,
            use_anchors=True, kappa_gate=0.05, sampling_center_mode='warm', reg_center_mode='brake',
            reg_lambda=0.01, n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
        )
        res_att0 = solve_clean_ac_mpc_v2(
            adapter_cg, codec_fp, r_p2_0,
            lambda out_r, _ac, _kn: task_potential_s65f('fetch_push', out_r['pose'][:, -1], gb_p2[None].expand(out_r['pose'].shape[0], -1, -1)),
            cfg_p2_sm, seed=65401,
        )
        a_att0 = res_att0['a_exec'].cpu().numpy().astype(np.float32)
        obs_att0_next, _, _, _, inf_att0 = env_fp.step(a_att0)
        assert int(inf_att0.get('exec_len', 5)) == BLOCK_STEPS_S59
        obs_p2_r1, _ = restore_env_with_hist6_s65n(env_fp, 'fetch_push', man_p2['fetch_push'][0]['restore_spec'])
        r_p2_r1 = adapter_cg.prepare_root('fetch_push', obs_p2_r1)
        r_p2_1 = adapter_cg.apply_f1_prime_retry_reabduction_s65n(r_p2_r1, a_att0, obs_att0_next)
        h_con0_diff = float((r_p2_1['cache']['h_con0'] - r_p2_r1['cache']['h_con0']).abs().max().item())
        z_con_diff = float((r_p2_1['cache']['z_con'] - r_p2_r1['cache']['z_con']).abs().max().item())
        assert h_con0_diff == 0.0 and z_con_diff > 1e-5
        res_att1 = solve_clean_ac_mpc_v2(
            adapter_cg, codec_fp, r_p2_1,
            lambda out_r, _ac, _kn: task_potential_s65f('fetch_push', out_r['pose'][:, -1], gb_p2[None].expand(out_r['pose'].shape[0], -1, -1)),
            cfg_p2_sm, seed=65498,
        )
        _, _, _, _, inf_att1 = env_fp.step(res_att1['a_exec'].cpu().numpy().astype(np.float32))
        assert int(inf_att1.get('exec_len', 5)) == BLOCK_STEPS_S59

        # 5. Real closed-loop P3 mini-run WITH formal `p3_phi_tiebreak=0.15`, ACTUAL critic + prior + n_prior_rollouts=16 +
        #    I=6 (4a budget) + DualEpisodeBufferS65M (85/15) + BOTH critic & prior parameter deltas > 0 + exact tail=3 +
        #    atomic `.resume.pt` save/reload & continuation parity!
        train_shared_p3_components_s65f(seed=seed, offline_steps=6000, batch_size=256, domains=['fetch_push'], device=device, cw_centroid_squeeze=True)
        ck_p3 = torch.load(_shared_p3_ckpt_path_s65f('fetch_push', True, 6000, seed), map_location='cpu', weights_only=False)
        critic_v = ResidualTerminalValueS65F('fetch_push', int(ck_p3['state_dim']), hid=256).to(dev)
        critic_v.load_state_dict(ck_p3['critic_state'], strict=True)
        critic_t = copy.deepcopy(critic_v).eval()
        prior_v = DistilledPriorPolicyS65F('fetch_push', int(ck_p3['state_dim']), int(ck_p3['blk_param_dim']), hid=256).to(dev)
        prior_v.load_state_dict(ck_p3['prior_state'], strict=True)
        opt_cv = torch.optim.AdamW(critic_v.parameters(), lr=3e-4)
        opt_pv = torch.optim.AdamW(prior_v.parameters(), lr=3e-4)

        dual_v = DualEpisodeBufferS65M('fetch_push', online_ratio=0.85, diluted_single_buf=False)
        for ep_off in _load_stage65_offline_episodes_s65f('fetch_push', max_roots=1024):
            dual_v.add_offline_episode(ep_off)

        obs_p3 = env_fp.reset(seed=9400001)
        hb_v = RollingHist6BufferS65N('fetch_push')
        hb_v.reset_from_obs(obs_p3)
        obs_p3 = hb_v.inject_into_obs(obs_p3)
        gb_v = torch.as_tensor(obs_p3['goal_blocks'].copy(), device=dev, dtype=torch.float32)
        h_p3, l_p3 = compute_effective_horizon_s65l(*P3_HORIZON_TAIL_S65F['fetch_push'], 10, max_rollout_blocks=5)
        assert h_p3 == 3 and l_p3 == 1 and (h_p3 + l_p3) <= 5
        cfg_4a = CleanACMPCConfigV2(
            horizon=h_p3, tail_blocks=l_p3, max_rollout_blocks=5,
            num_samples=300, num_elites=30, n_iters=6, beta=2.0,
            use_anchors=True, kappa_gate=0.0, sampling_center_mode='warm', reg_center_mode='brake',
            reg_lambda=0.02, n_prior_rollouts=16, sampler_mode='gmm_cem', gmm_components=3,
        )
        def _p3_sf_v(gb_cur, te_cur, ter_cur):
            def _sc(out_r, _ac, _kn):
                poses = out_r['pose']
                gb_e = gb_cur[None].expand(poses.shape[0], -1, -1)
                w_e = critic_v.value(poses[:, -1], out_r['proprio'][:, -1], gb_e, torch.full((poses.shape[0],), float(te_cur), device=dev))
                s_all = native_score_s65f('fetch_push', poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                j_val = torch.maximum(w_e, s_all.amax(dim=1))
                if ter_cur > 0:
                    phi_all = task_potential_s65f('fetch_push', poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                    j_val = j_val + 0.15 * phi_all.amax(dim=1)
                return j_val
            return _sc

        r_p3_v = adapter_cg.prepare_root('fetch_push', obs_p3)
        res_4a = solve_clean_ac_mpc_v2(
            adapter_cg, codec_fp, r_p3_v, _p3_sf_v(gb_v, 6, 6), cfg_4a,
            prior_policy=prior_v, prior_codec=codec_fp, goal_blocks_t=gb_v, tau_blocks=10, seed=77,
        )
        sym_err, sym_n = _check_step_unified_symmetry(res_4a)
        assert sym_n == 2 and sym_err < 1e-5 and res_4a['gmm_entropy'] > 0.1
        a_p3_np = res_4a['a_exec'].cpu().numpy().astype(np.float32)
        obs_p3_n, _, _, _, _ = env_fp.step(a_p3_np)
        ach_v = extract_achieved_goal_blocks_torch('fetch_push', torch.from_numpy(obs_p3_n['x'])[None])[0].numpy()
        dual_v.add_online_episode(dict(
            x=np.stack([obs_p3['x']]), pro=np.stack([obs_p3['proprio']]),
            x_next=np.stack([obs_p3_n['x']]), pro_next=np.stack([obs_p3_n['proprio']]),
            a_blk=np.stack([a_p3_np]), achieved_next=np.stack([ach_v]),
            goal_blocks=obs_p3['goal_blocks'].copy(), T_max=env_fp.max_steps, has_real_goal=True,
        ))
        w_c_before = {n: p.detach().clone() for n, p in critic_v.named_parameters()}
        w_p_before = {n: p.detach().clone() for n, p in prior_v.named_parameters()}
        rng_pol_v = np.random.default_rng(19)
        b_mix_v = dual_v.sample_mixed_batch(256, codec_fp, rng_pol_v, dev, n_step=3, her_ratio=0.60)
        critic_v.train(); prior_v.train()
        update_critic_and_prior_any_s65m('fetch_push', critic_v, critic_t, prior_v, opt_cv, opt_pv, b_mix_v, any_target=True)
        critic_v.eval(); prior_v.eval()
        c_delta = max(float((p.detach() - w_c_before[n]).abs().max().item()) for n, p in critic_v.named_parameters())
        p_delta = max(float((p.detach() - w_p_before[n]).abs().max().item()) for n, p in prior_v.named_parameters())
        on_frac_v = float(dual_v.total_online_samples_drawn / max(1, dual_v.total_online_samples_drawn + dual_v.total_offline_samples_drawn))
        assert c_delta > 0.0 and p_delta > 0.0 and 0.80 <= on_frac_v <= 0.90

        # Real atomic P3 resume save/reload & continuation equivalence test (B04 / B06)!
        with tempfile.TemporaryDirectory() as td_r:
            rp = Path(td_r) / 'smoke_p3.resume.pt'
            tmp_rp = rp.with_suffix('.tmp')
            torch.save(dict(
                critic_state={k: v.detach().cpu() for k, v in critic_v.state_dict().items()},
                critic_targ_state={k: v.detach().cpu() for k, v in critic_t.state_dict().items()},
                prior_state={k: v.detach().cpu() for k, v in prior_v.state_dict().items()},
                opt_c_state=opt_cv.state_dict(), opt_p_state=opt_pv.state_dict(),
                rng_pol_state=rng_pol_v.bit_generator.state,
                torch_cpu_rng_state=torch.get_rng_state(),
                torch_cuda_rng_state=(torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None),
                online_episodes_buf=dual_v.online_buf.episodes,
                total_online_samples_drawn=int(dual_v.total_online_samples_drawn),
                total_offline_samples_drawn=int(dual_v.total_offline_samples_drawn),
            ), tmp_rp)
            os.replace(tmp_rp, rp)
            rk_v = torch.load(rp, map_location='cpu', weights_only=False)
            # Run 1 continuation update on original vs restored twin and verify bit/numerical parity!
            critic_v2 = ResidualTerminalValueS65F('fetch_push', int(ck_p3['state_dim']), hid=256).to(dev)
            critic_v2.load_state_dict(rk_v['critic_state'], strict=True)
            critic_t2 = copy.deepcopy(critic_v2).eval()
            critic_t2.load_state_dict(rk_v['critic_targ_state'], strict=True)
            prior_v2 = DistilledPriorPolicyS65F('fetch_push', int(ck_p3['state_dim']), int(ck_p3['blk_param_dim']), hid=256).to(dev)
            prior_v2.load_state_dict(rk_v['prior_state'], strict=True)
            opt_cv2 = torch.optim.AdamW(critic_v2.parameters(), lr=3e-4); opt_cv2.load_state_dict(rk_v['opt_c_state'])
            opt_pv2 = torch.optim.AdamW(prior_v2.parameters(), lr=3e-4); opt_pv2.load_state_dict(rk_v['opt_p_state'])
            dual_v2 = DualEpisodeBufferS65M('fetch_push', online_ratio=0.85, diluted_single_buf=False)
            for ep_off in _load_stage65_offline_episodes_s65f('fetch_push', max_roots=1024):
                dual_v2.add_offline_episode(ep_off)
            for ep_on in rk_v['online_episodes_buf']:
                dual_v2.add_online_episode(ep_on)
            rng_pol_v2 = np.random.default_rng(0)
            rng_pol_v2.bit_generator.state = rk_v['rng_pol_state']
            # Continuous step on original
            b_cont1 = dual_v.sample_mixed_batch(256, codec_fp, rng_pol_v, dev, n_step=3, her_ratio=0.60)
            critic_v.train(); prior_v.train()
            update_critic_and_prior_any_s65m('fetch_push', critic_v, critic_t, prior_v, opt_cv, opt_pv, b_cont1, any_target=True)
            # Restored step on twin
            torch.set_rng_state(rk_v['torch_cpu_rng_state'])
            if dev.type == 'cuda' and rk_v['torch_cuda_rng_state'] is not None:
                torch.cuda.set_rng_state(rk_v['torch_cuda_rng_state'], device=dev)
            b_cont2 = dual_v2.sample_mixed_batch(256, codec_fp, rng_pol_v2, dev, n_step=3, her_ratio=0.60)
            critic_v2.train(); prior_v2.train()
            update_critic_and_prior_any_s65m('fetch_push', critic_v2, critic_t2, prior_v2, opt_cv2, opt_pv2, b_cont2, any_target=True)
            resume_c_diff = max(float((p1.detach() - p2.detach()).abs().max().item()) for p1, p2 in zip(critic_v.parameters(), critic_v2.parameters()))
            resume_p_diff = max(float((p1.detach() - p2.detach()).abs().max().item()) for p1, p2 in zip(prior_v.parameters(), prior_v2.parameters()))
            assert resume_c_diff < 1e-6 and resume_p_diff < 1e-6, f'P3 resume parity failed: c={resume_c_diff}, p={resume_p_diff}'

        # Real exact tail substeps (`rem_steps = 3`) check!
        ex_tail_v, _ = _run_exact_tail_substeps_hist6_s65n(
            env_fp, 'fetch_push', 9400002, 3, adapter_cg, codec_fp, _p3_sf_v,
            dict(
                horizon=1, tail_blocks=0, max_rollout_blocks=5,
                num_samples=128, num_elites=16, n_iters=4, beta=2.0,
                use_anchors=True, kappa_gate=0.0, sampling_center_mode='warm', reg_center_mode='brake',
                reg_lambda=0.02, n_prior_rollouts=16, sampler_mode='gmm_cem', gmm_components=3,
            ),
            prior_v, dev, seed_step=88,
        )
        assert ex_tail_v == 3
    finally:
        env_fp.close()

    # 6. B03/R3-03 canonical tag/budget mismatch rejection + R3-04 multi-domain CG dedup + B05 COMPLETE 8-domain merger tests!
    b03_rejected = {}
    for case_nm, fn in (
        ('4a_wrong_samples', lambda: run_p3_hist6_s65n(['fetch_push'], tag='p3_hist6_p1budget_noE4_6B_Ldef_on20k', num_samples=128, num_elites=16, n_iters=4, p1_budget_aligned=True)),
        ('on20k_with_p1aligned', lambda: run_p3_hist6_s65n(['fetch_push'], tag='p3_hist6_noE4_6B_Ldef_on20k', num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8, p1_budget_aligned=True)),
        ('on50k_wrong_budget', lambda: run_p3_hist6_s65n(['fetch_push'], tag='p3_hist6_noE4_6B_Ldef_on50k', online_native_steps=50000, num_samples=300, num_elites=30, n_iters=6)),
        ('p1_wrong_budget', lambda: run_p1_hist6_s65n(['fetch_push'], tag='p1_hist6_gmmv2', num_samples=128)),
        ('4a_wrong_reg_lambda', lambda: run_p3_hist6_s65n(['fetch_push'], tag='p3_hist6_p1budget_noE4_6B_Ldef_on20k', num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8, reg_lambda=0.03, p1_budget_aligned=True)),
        ('4a_wrong_phi_tiebreak', lambda: run_p3_hist6_s65n(['fetch_push'], tag='p3_hist6_p1budget_noE4_6B_Ldef_on20k', num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8, p3_phi_tiebreak=0.0, p1_budget_aligned=True)),
        ('4a_nan_phi_tiebreak', lambda: run_p3_hist6_s65n(['fetch_push'], tag='p3_hist6_p1budget_noE4_6B_Ldef_on20k', num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8, p3_phi_tiebreak=float('nan'), p1_budget_aligned=True)),
        ('p1_wrong_pusht_iters', lambda: run_p1_hist6_s65n(['fetch_push'], tag='p1_hist6_gmmv2', pusht_n_iters=6)),
    ):
        rej = False
        try:
            fn()
        except ValueError:
            rej = True
        assert rej, f'B03/R3-03 failed to reject {case_nm}'
        b03_rejected[case_nm] = True

    # R3-04: REAL 2-domain (`fetch_push` + `pusht`) CUDA Graph rollout + atomic disk `.resume.pt` reload +
    # production `_aggregate_p3_cg_segments_s65n` deduplication verification (ZERO double-counting on shared engine!)
    with tempfile.TemporaryDirectory() as td_cg:
        cg_tot_before = int(adapter_cg.cg_engine.stats()['n_cg_replay_calls'])
        # Domain A (`fetch_push`) live CG rollout & atomic disk checkpoint save
        a_act_a = torch.zeros((2, 4, BLOCK_STEPS_S59, 4), device=dev)
        cg_a0 = adapter_cg.cg_engine.stats()
        adapter_cg.rollout_candidates(r_fp_cg, a_act_a)
        adapter_cg.rollout_candidates(r_fp_cg, a_act_a)
        cg_a1 = adapter_cg.cg_engine.stats()
        seg_a = dict(
            segment_id='real_seg_fetch_push', dom='fetch_push', gpu_ref=gpu_ref,
            active=bool(cg_a1['active']), n_graphs_captured=int(cg_a1['n_graphs_captured']),
            delta_cg_replay_calls=int(cg_a1['n_cg_replay_calls'] - cg_a0['n_cg_replay_calls']),
            delta_eager_fallback_calls=int(cg_a1['n_eager_fallback_calls'] - cg_a0['n_eager_fallback_calls']),
        )
        rp_a = Path(td_cg) / 'domA.resume.pt'
        torch.save(dict(cudagraph_segments=[seg_a]), rp_a.with_suffix('.tmp'))
        os.replace(rp_a.with_suffix('.tmp'), rp_a)
        loaded_a = torch.load(rp_a, map_location='cpu', weights_only=False)['cudagraph_segments']

        # Domain B (`pusht`) live CG rollout on SAME shared adapter_cg + atomic disk checkpoint save & reload
        a_act_b = torch.zeros((2, 4, BLOCK_STEPS_S59, 2), device=dev)
        cg_b0 = adapter_cg.cg_engine.stats()
        adapter_cg.rollout_candidates(r_pt_cg, a_act_b)
        adapter_cg.rollout_candidates(r_pt_cg, a_act_b)
        adapter_cg.rollout_candidates(r_pt_cg, a_act_b)
        cg_b1 = adapter_cg.cg_engine.stats()
        seg_b = dict(
            segment_id='real_seg_pusht', dom='pusht', gpu_ref=gpu_ref,
            active=bool(cg_b1['active']), n_graphs_captured=int(cg_b1['n_graphs_captured']),
            delta_cg_replay_calls=int(cg_b1['n_cg_replay_calls'] - cg_b0['n_cg_replay_calls']),
            delta_eager_fallback_calls=int(cg_b1['n_eager_fallback_calls'] - cg_b0['n_eager_fallback_calls']),
        )
        rp_b = Path(td_cg) / 'domB.resume.pt'
        torch.save(dict(cudagraph_segments=[seg_b]), rp_b.with_suffix('.tmp'))
        os.replace(rp_b.with_suffix('.tmp'), rp_b)
        loaded_b = torch.load(rp_b, map_location='cpu', weights_only=False)['cudagraph_segments']

        # Feed reloaded segments + intentional duplicate segment_id into ACTUAL production `_aggregate_p3_cg_segments_s65n`!
        sim_pd_cg = dict(
            fetch_push=dict(cudagraph_segments=loaded_a + loaded_a),
            pusht=dict(cudagraph_segments=loaded_b),
        )
        agg_r34 = _aggregate_p3_cg_segments_s65n(sim_pd_cg, ['fetch_push', 'pusht'], cg_b1)
        expected_real_delta = int(cg_b1['n_cg_replay_calls'] - cg_tot_before)
        assert expected_real_delta == 5 and agg_r34['n_cg_replay_calls'] == expected_real_delta and agg_r34['n_segments'] == 2, (
            f'R3-04 real 2-domain disk-reloaded CG dedup failed: got {agg_r34}, expected={expected_real_delta}'
        )

    eval_man_m = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        _sh_ecc_ckpt = dict(ecc_trace[0], event='checkpoint', step=1000)
        _sh_ecc_end = dict(ecc_trace[0], event='end')
        def _mk_valid_sh(dom, tag_v='p3_hist6_noE4_6B_Ldef_on20k', ns=128, ne=16, ni=4, pni=4, p1a=False, file_sha=None, ecc_override=None):
            fsha = file_sha if file_sha is not None else APPROVED_T4_HIST6_LOCK_S65N['file_sha256']
            ckp_v = dict(adapter_cg.ckpt_provenance, file_sha256=fsha)
            return dict(
                protocol=dict(
                    protocol='P3_online_closed_loop', tag=tag_v, seed=6501, domains=[dom],
                    solver_entrypoint_qualname=REQUIRED_SOLVER_QUALNAME_S65M,
                    eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({dom: eval_man_m[dom]}, 32),
                    num_samples=ns, num_elites=ne, n_iters=ni, pusht_n_iters=pni, beta=2.0,
                    reg_lambda=0.02, p3_phi_tiebreak=0.15, kappa_gate=0.0, sampler_mode='gmm_cem', gmm_components=3, use_anchors=True,
                    n_eval=32, online_native_steps_per_domain=20000, online_updates_per_domain=4000,
                    sampling_center_mode='warm', reg_center_mode='brake', n_prior_rollouts=16,
                    use_hold_tail=True, max_rollout_blocks=5, any_target_bellman=True,
                    online_ratio=0.85, offline_prefill_roots=1024, diluted_legacy_single_buf=False,
                    p1_budget_aligned=p1a, per_domain_independent_training=True, gpu_ref=ecc_trace[0]['uuid'],
                ),
                ckpt_provenance=ckp_v,
                cudagraph_rollout_stats=dict(active=True, n_graphs_captured=2, n_cg_replay_calls=10, n_eager_fallback_calls=0),
                ecc_trace=(ecc_override if ecc_override is not None else [ecc_trace[0], _sh_ecc_ckpt, _sh_ecc_end]),
                per_domain={dom: dict(
                    n_episodes=32, online_native_steps=20000, online_updates=4000,
                    n_iters_dom=(pni if dom == 'pusht' else ni),
                    official_substep_any_success_rate=0.5, official_final_success_rate=0.4,
                    official_native_primary_score=0.5, official_return_mean=1.0,
                    anchor_exec_rate=0.05, gmm_entropy_mean=0.6, online_gmm_entropy_mean=0.6,
                    observed_online_sample_fraction=0.85, plan_ms_per_block=50.0,
                    max_rollout_blocks_observed=5, max_anchor_sym_err_observed=1e-8,
                    online_env_blocks=4000, online_gmmv2_calls=4000, eval_env_blocks=320, eval_gmmv2_calls=320,
                )},
            )

        # Positive control: COMPLETE valid 8-domain merge (WITH real `checkpoint` ECC events!) MUST succeed!
        ok_paths = []
        for d_ok in OFFICIAL_DOMAINS_S54:
            p_d = td_p / f'ok_{d_ok}.json'
            p_d.write_text(json.dumps(_mk_valid_sh(d_ok)))
            ok_paths.append(p_d)
        m_pos = merge_ctrl_shards_s65n('p3_hist6_noE4_6B_Ldef_on20k', 'P3', ok_paths, td_p / 'pos_merged.json')
        assert len(m_pos['per_domain']) == 8 and m_pos['cudagraph_rollout_stats']['n_cg_replay_calls'] == 80
        assert 'gpu_refs_by_domain' in m_pos['protocol'] and 'gpu_ref' not in m_pos['protocol']
        assert len(m_pos['protocol'].get('merged_shard_sha256', {})) == 8

        # Single-mutation negative tests on top of the COMPLETE 8-domain valid set (verifying exact error substring!)
        neg_hits = {}
        # 1) Mutate 1 shard's budget (`num_samples=300`)
        mut_bud = list(ok_paths)
        p_mb = td_p / 'mut_bud.json'; p_mb.write_text(json.dumps(_mk_valid_sh('pusht', ns=300)))
        mut_bud[OFFICIAL_DOMAINS_S54.index('pusht')] = p_mb
        # 2) Add an unknown extra domain into a shard
        mut_unk = list(ok_paths)
        sh_unk = _mk_valid_sh('pusht'); sh_unk['per_domain']['bogus_dom'] = sh_unk['per_domain']['pusht']; sh_unk['protocol']['domains'].append('bogus_dom')
        p_mu = td_p / 'mut_unk.json'; p_mu.write_text(json.dumps(sh_unk))
        mut_unk[OFFICIAL_DOMAINS_S54.index('pusht')] = p_mu
        # 3) Tamper ALL 8 shards' file_sha256 identically (proves merger checks APPROVED lock, not just shard-0!)
        mut_sha_all = []
        for d_ok in OFFICIAL_DOMAINS_S54:
            p_ms = td_p / f'sha_{d_ok}.json'; p_ms.write_text(json.dumps(_mk_valid_sh(d_ok, file_sha='f' * 64)))
            mut_sha_all.append(p_ms)
        # 4) All 8 shards share same wrong budget under canonical tag
        mut_canon_all = []
        for d_ok in OFFICIAL_DOMAINS_S54:
            p_mc = td_p / f'canon_{d_ok}.json'; p_mc.write_text(json.dumps(_mk_valid_sh(d_ok, ns=256)))
            mut_canon_all.append(p_mc)
        # 5) Bare unclosed resumed segment `start(A) -> start(B) -> end(B)` rejected!
        mut_bare_ecc = list(ok_paths)
        p_be = td_p / 'mut_bare_ecc.json'
        p_be.write_text(json.dumps(_mk_valid_sh('pusht', ecc_override=[dict(ecc_trace[0], index=5, uuid='GPU-7f3d7620-e87d-6784-603e-20fef856e737'), ecc_trace[0], _sh_ecc_end])))
        mut_bare_ecc[OFFICIAL_DOMAINS_S54.index('pusht')] = p_be
        # 6) R6-02: Single-shard wrong seed (`6502`) rejected!
        mut_seed = list(ok_paths)
        sh_sd = _mk_valid_sh('pusht'); sh_sd['protocol']['seed'] = 6502
        p_sd = td_p / 'mut_seed.json'; p_sd.write_text(json.dumps(sh_sd))
        mut_seed[OFFICIAL_DOMAINS_S54.index('pusht')] = p_sd
        # 7) R6-02: Fractional per-domain `online_updates=4000.5` rejected (no int truncation)!
        mut_flt_upd = list(ok_paths)
        sh_fu = _mk_valid_sh('pusht'); sh_fu['per_domain']['pusht']['online_updates'] = 4000.5
        p_fu = td_p / 'mut_flt_upd.json'; p_fu.write_text(json.dumps(sh_fu))
        mut_flt_upd[OFFICIAL_DOMAINS_S54.index('pusht')] = p_fu
        # 8) R6-02: String float `beta="2.0"` rejected!
        mut_str_beta = list(ok_paths)
        sh_sb = _mk_valid_sh('pusht'); sh_sb['protocol']['beta'] = '2.0'
        p_sb = td_p / 'mut_str_beta.json'; p_sb.write_text(json.dumps(sh_sb))
        mut_str_beta[OFFICIAL_DOMAINS_S54.index('pusht')] = p_sb
        # 9) R7-01: Epsilon float drift `beta=2.0000005` rejected identically!
        mut_eps_beta = list(ok_paths)
        sh_eb = _mk_valid_sh('pusht'); sh_eb['protocol']['beta'] = 2.0000005
        p_eb = td_p / 'mut_eps_beta.json'; p_eb.write_text(json.dumps(sh_eb))
        mut_eps_beta[OFFICIAL_DOMAINS_S54.index('pusht')] = p_eb
        # 10) R7-01: All-8 epsilon positive `kappa_gate=0.0000005` rejected!
        mut_eps_kap = []
        for d_ok in OFFICIAL_DOMAINS_S54:
            sh_ek = _mk_valid_sh(d_ok); sh_ek['protocol']['kappa_gate'] = 0.0000005
            p_ek = td_p / f'mut_ek_{d_ok}.json'; p_ek.write_text(json.dumps(sh_ek))
            mut_eps_kap.append(p_ek)
        # 11) R7-02: `cudagraph_rollout_stats: null` rejected!
        mut_null_cg = list(ok_paths)
        sh_nc = _mk_valid_sh('pusht'); sh_nc['cudagraph_rollout_stats'] = None
        p_nc = td_p / 'mut_null_cg.json'; p_nc.write_text(json.dumps(sh_nc))
        mut_null_cg[OFFICIAL_DOMAINS_S54.index('pusht')] = p_nc
        # 12) R7-02: String per-domain metric `official_return_mean="-1.0"` rejected!
        mut_str_ret = list(ok_paths)
        sh_sr = _mk_valid_sh('pusht'); sh_sr['per_domain']['pusht']['official_return_mean'] = '-1.0'
        p_sr = td_p / 'mut_str_ret.json'; p_sr.write_text(json.dumps(sh_sr))
        mut_str_ret[OFFICIAL_DOMAINS_S54.index('pusht')] = p_sr
        # 13) R7-03: `max_rollout_blocks_observed=6` (> 5 hard cap) rejected!
        mut_roll6 = list(ok_paths)
        sh_r6 = _mk_valid_sh('pusht'); sh_r6['per_domain']['pusht']['max_rollout_blocks_observed'] = 6
        p_r6 = td_p / 'mut_roll6.json'; p_r6.write_text(json.dumps(sh_r6))
        mut_roll6[OFFICIAL_DOMAINS_S54.index('pusht')] = p_r6
        # 14) R7-03: `online_gmmv2_calls != online_env_blocks` rejected!
        mut_on_c = list(ok_paths)
        sh_oc = _mk_valid_sh('pusht'); sh_oc['per_domain']['pusht']['online_gmmv2_calls'] = 3999
        p_oc = td_p / 'mut_on_c.json'; p_oc.write_text(json.dumps(sh_oc))
        mut_on_c[OFFICIAL_DOMAINS_S54.index('pusht')] = p_oc
        # 15) R7-03: `eval_gmmv2_calls != eval_env_blocks` rejected!
        mut_ev_c = list(ok_paths)
        sh_ec = _mk_valid_sh('pusht'); sh_ec['per_domain']['pusht']['eval_gmmv2_calls'] = 319
        p_ec = td_p / 'mut_ev_c.json'; p_ec.write_text(json.dumps(sh_ec))
        mut_ev_c[OFFICIAL_DOMAINS_S54.index('pusht')] = p_ec
        # 16) R8-02: Reserved key `'domains'` inside `cudagraph_rollout_stats` rejected!
        mut_cg_dom = list(ok_paths)
        sh_cd = _mk_valid_sh('pusht'); sh_cd['cudagraph_rollout_stats']['domains'] = ['pusht']
        p_cd = td_p / 'mut_cg_dom.json'; p_cd.write_text(json.dumps(sh_cd))
        mut_cg_dom[OFFICIAL_DOMAINS_S54.index('pusht')] = p_cd
        # 17) R8-02: Reserved key `'gpu_ref'` inside `cudagraph_rollout_stats` rejected!
        mut_cg_gpu = list(ok_paths)
        sh_cg = _mk_valid_sh('pusht'); sh_cg['cudagraph_rollout_stats']['gpu_ref'] = ecc_trace[0]['uuid']
        p_cg = td_p / 'mut_cg_gpu.json'; p_cg.write_text(json.dumps(sh_cg))
        mut_cg_gpu[OFFICIAL_DOMAINS_S54.index('pusht')] = p_cg
        # 18) R8-03: Dual-reduced `online_env_blocks=3999 & online_gmmv2_calls=3999` (3999*5=19995 < 20000!) rejected!
        mut_blk_low = list(ok_paths)
        sh_bl = _mk_valid_sh('pusht')
        sh_bl['per_domain']['pusht']['online_env_blocks'] = 3999
        sh_bl['per_domain']['pusht']['online_gmmv2_calls'] = 3999
        p_bl = td_p / 'mut_blk_low.json'; p_bl.write_text(json.dumps(sh_bl))
        mut_blk_low[OFFICIAL_DOMAINS_S54.index('pusht')] = p_bl
        # 19) Section 5.5: Formal 20k P3 ECC trace stripped of all `checkpoint` events (`[start, end]` only) rejected!
        mut_no_ckpt = list(ok_paths)
        p_nck = td_p / 'mut_no_ckpt.json'; p_nck.write_text(json.dumps(_mk_valid_sh('pusht', ecc_override=[ecc_trace[0], _sh_ecc_end])))
        mut_no_ckpt[OFFICIAL_DOMAINS_S54.index('pusht')] = p_nck
        # 20) R9-02: `fetch_push` eval_env_blocks=321 & eval_gmmv2_calls=321 (> 32 * 10 = 320 physical cap!) rejected!
        mut_ev_hi = list(ok_paths)
        sh_eh = _mk_valid_sh('fetch_push'); sh_eh['per_domain']['fetch_push']['eval_env_blocks'] = 321; sh_eh['per_domain']['fetch_push']['eval_gmmv2_calls'] = 321
        p_eh = td_p / 'mut_ev_hi.json'; p_eh.write_text(json.dumps(sh_eh))
        mut_ev_hi[OFFICIAL_DOMAINS_S54.index('fetch_push')] = p_eh
        # 21) R9-02: `fetch_push` eval_env_blocks=31 & eval_gmmv2_calls=31 (< 32 episodes lower bound!) rejected!
        mut_ev_lo = list(ok_paths)
        sh_el = _mk_valid_sh('fetch_push'); sh_el['per_domain']['fetch_push']['eval_env_blocks'] = 31; sh_el['per_domain']['fetch_push']['eval_gmmv2_calls'] = 31
        p_el = td_p / 'mut_ev_lo.json'; p_el.write_text(json.dumps(sh_el))
        mut_ev_lo[OFFICIAL_DOMAINS_S54.index('fetch_push')] = p_el
        # 22) R10-01: Duplicate domain in shard `protocol.domains` (`['fetch_push', 'fetch_push']`) rejected!
        mut_dup_dom = list(ok_paths)
        sh_dd = _mk_valid_sh('fetch_push'); sh_dd['protocol']['domains'] = ['fetch_push', 'fetch_push']
        p_dd = td_p / 'mut_dup_dom.json'; p_dd.write_text(json.dumps(sh_dd))
        mut_dup_dom[OFFICIAL_DOMAINS_S54.index('fetch_push')] = p_dd

        # Also test P1 2-shard positive merge + R8-01 (`kappa_gate=0.0000005`, wrong protocol) + R8-03 (`max_rollout_blocks_observed=6`)!
        def _mk_p1_sh(d_sub, kap=0.0, proto_nm='P1', mr=5):
            return dict(
                protocol=dict(
                    protocol=proto_nm, tag='p1_hist6_gmmv2', seed=6501, domains=list(d_sub),
                    solver_entrypoint_qualname=REQUIRED_SOLVER_QUALNAME_S65M,
                    n_episodes=50, num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8,
                    use_anchors=True, reg_lambda=0.02, kappa_gate=kap,
                    use_hold_tail=True, max_rollout_blocks=5, sampler_mode='gmm_cem', gmm_components=3,
                    gpu_ref=ecc_trace[0]['uuid'],
                ),
                ckpt_provenance=dict(adapter_cg.ckpt_provenance),
                cudagraph_rollout_stats=dict(active=True, n_graphs_captured=2, n_cg_replay_calls=10, n_eager_fallback_calls=0),
                ecc_trace=[ecc_trace[0], _sh_ecc_end],
                per_domain={
                    dm: dict(
                        n_episodes=50, early_stop_subgoal_success=0.8, strict_final_subgoal_success=0.7,
                        best_dist_reduction_pct=50.0, final_dist_reduction_pct=45.0,
                        anchor_exec_rate=0.05, gmm_entropy_mean=0.6, plan_ms_per_block=40.0,
                        n_iters_dom=(8 if dm == 'pusht' else 6), max_rollout_blocks_observed=mr,
                    ) for dm in d_sub
                },
            )
        p1_h0 = td_p / 'p1_h0.json'; p1_h0.write_text(json.dumps(_mk_p1_sh(OFFICIAL_DOMAINS_S54[:4])))
        p1_h1 = td_p / 'p1_h1.json'; p1_h1.write_text(json.dumps(_mk_p1_sh(OFFICIAL_DOMAINS_S54[4:])))
        m_p1_pos = merge_ctrl_shards_s65n('p1_hist6_gmmv2', 'P1', [p1_h0, p1_h1], td_p / 'p1_pos_merged.json')
        assert len(m_p1_pos['per_domain']) == 8
        p1_h1_kap = td_p / 'p1_h1_kap.json'; p1_h1_kap.write_text(json.dumps(_mk_p1_sh(OFFICIAL_DOMAINS_S54[4:], kap=0.0000005)))
        p1_h0_kap = td_p / 'p1_h0_kap.json'; p1_h0_kap.write_text(json.dumps(_mk_p1_sh(OFFICIAL_DOMAINS_S54[:4], kap=0.0000005)))
        p1_h1_pr = td_p / 'p1_h1_pr.json'; p1_h1_pr.write_text(json.dumps(_mk_p1_sh(OFFICIAL_DOMAINS_S54[4:], proto_nm='P1_bad')))
        p1_h1_mr6 = td_p / 'p1_h1_mr6.json'; p1_h1_mr6.write_text(json.dumps(_mk_p1_sh(OFFICIAL_DOMAINS_S54[4:], mr=6)))

        for nm, pk_t, tg_t, sp_list, expected_sub in (
            ('budget_mismatch', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_bud, 'Protocol/budget mismatch'),
            ('unknown_domain', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_unk, 'Unknown/unexpected domains'),
            ('all8_tampered_ckpt_lock', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_sha_all, 'approved lock mismatch'),
            ('all8_noncanonical_budget', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_canon_all, 'contract violated'),
            ('bare_resumed_ecc_segment', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_bare_ecc, 'Incomplete or unhealthy ECC trace'),
            ('seed_mismatch', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_seed, 'Protocol/budget mismatch'),
            ('float_per_domain_updates', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_flt_upd, 'online_updates=4000.5'),
            ('string_beta_type', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_str_beta, 'must be a finite numeric value'),
            ('eps_beta_2p0000005', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_eps_beta, 'Protocol/budget mismatch'),
            ('all8_eps_kappa_0p0000005', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_eps_kap, 'contract violated'),
            ('null_cudagraph_stats', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_null_cg, 'cudagraph_rollout_stats must be a dict'),
            ('string_return_metric', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_str_ret, 'must be finite numeric'),
            ('rollout_blocks_exceeds_5', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_roll6, 'violates hard horizon cap'),
            ('online_calls_mismatch', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_on_c, 'violates [4000, 20000] or equality'),
            ('eval_calls_mismatch', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_ev_c, 'violates [32, 1920] or equality'),
            ('eval_blocks_exceeds_horizon', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_ev_hi, 'violates [32, 320] or equality'),
            ('eval_blocks_below_episodes', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_ev_lo, 'violates [32, 320] or equality'),
            ('duplicate_protocol_domain', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_dup_dom, 'invalid/duplicate'),
            ('cg_reserved_domains_key', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_cg_dom, 'reserved merger key'),
            ('cg_reserved_gpu_ref_key', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_cg_gpu, 'reserved merger key'),
            ('online_blocks_below_physical_lb', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_blk_low, 'violates [4000, 20000] or equality'),
            ('p3_formal_missing_checkpoint_ecc', 'P3', 'p3_hist6_noE4_6B_Ldef_on20k', mut_no_ckpt, 'Incomplete or unhealthy ECC trace'),
            ('p1_single_shard_eps_kappa', 'P1', 'p1_hist6_gmmv2', [p1_h0, p1_h1_kap], 'Protocol/budget mismatch'),
            ('p1_both_shards_eps_kappa', 'P1', 'p1_hist6_gmmv2', [p1_h0_kap, p1_h1_kap], 'contract violated'),
            ('p1_wrong_protocol_name', 'P1', 'p1_hist6_gmmv2', [p1_h0, p1_h1_pr], 'protocol must be P1'),
            ('p1_rollout_blocks_exceeds_5', 'P1', 'p1_hist6_gmmv2', [p1_h0, p1_h1_mr6], 'violates hard horizon cap'),
        ):
            err_msg = None
            try:
                merge_ctrl_shards_s65n(tg_t, pk_t, sp_list, td_p / f'neg_{nm}.json')
            except ValueError as exc:
                err_msg = str(exc)
            assert err_msg is not None and expected_sub in err_msg, f'Merger negative {nm} failed: got {err_msg!r}, expected substring {expected_sub!r}'
            neg_hits[nm] = err_msg

    # STRICT assertion: CUDA Graph MUST have genuinely captured & replayed with ZERO fallbacks!
    cg_st_chk = adapter_cg.cg_engine.stats()
    assert cg_st_chk['active'] is True and cg_st_chk['n_graphs_captured'] >= 5, f'CUDA Graph capture failed: {cg_st_chk}'
    assert cg_st_chk['n_cg_replay_calls'] >= 50 and len(cg_st_chk['fallback_reasons']) == 0, (
        f'Unexpected CUDA Graph fallbacks during verify: {cg_st_chk}'
    )

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_ctrl_s65n_end',
    )
    rep = dict(
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        source_sha256=_file_sha256(ROOT / 'whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py'),
        ckpt_provenance=adapter_cg.ckpt_provenance,
        loader_negative_lock_rejected=bad_lock_rejected,
        b03_budget_tag_mismatch_rejected=b03_rejected,
        r34_multidom_cg_dedup_verified=True,
        b05_merger_positive_8dom_verified=True,
        b05_merger_negative_tests=neg_hits,
        formal_p1_p2_smoke=formal_p1_p2_smoke,
        e4_removal_disclosure=E4_REMOVAL_DISCLOSURE_S65N,
        p3_p1_budget_decomposition=P3_P1_BUDGET_DECOMPOSITION_S65N,
        rolling_hist6_audit=hist_audit,
        cudagraph_parity=cg_parity,
        cudagraph_cross_domain_and_distinct_root_parity=cross_dom_parity,
        cudagraph_timing=cg_timing,
        cudagraph_fallback_verified=True,
        cudagraph_stats=cg_st_chk,
        p2_calib_verified=dict(
            protocol=cal_p2['calib_fingerprint']['protocol'],
            domains_fitted=len(cal_p2['per_domain']),
            has_val_files_sha256=(len(cal_p2['calib_fingerprint'].get('val_files_sha256', {})) == 8),
        ),
        p2_f1_prime_real_mujoco_retry=dict(h_con0_diff=h_con0_diff, z_con_diff=z_con_diff, full_2attempt_closed_loop=True),
        p3_4a_full_closed_loop_smoke=dict(
            sym_err=sym_err, gmm_entropy=res_4a['gmm_entropy'], h_eff=res_4a['h_eff'], l_eff=res_4a['l_eff'],
            n_iters=6, n_prior_rollouts=16, p3_phi_tiebreak=0.15, dual_buf_online_frac=on_frac_v,
            critic_update_delta=c_delta, prior_update_delta=p_delta,
            resume_critic_max_diff=resume_c_diff, resume_prior_max_diff=resume_p_diff,
            exact_tail_substeps_exec=ex_tail_v,
        ),
        ecc_trace=ecc_trace,
        all_checks_pass=True,
    )
    out_p = RES_S65N / 'verify_ctrl_s65n.json'
    _atomic_dump_json_s65n(out_p, rep)
    print(
        f'[VERIFY-CTRL-S65N] ALL PASS (B01-B06 verified!) -> {out_p} | '
        f'P128_H4 speedup={cg_timing["P128_H4"]["speedup_x"]:.2f}x ({cg_timing["P128_H4"]["eager_ms"]:.2f}->{cg_timing["P128_H4"]["cg_ms"]:.2f}ms) | '
        f'P300_H5 speedup={cg_timing["P300_H5"]["speedup_x"]:.2f}x ({cg_timing["P300_H5"]["eager_ms"]:.2f}->{cg_timing["P300_H5"]["cg_ms"]:.2f}ms)',
        flush=True,
    )
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'calib', 'p1', 'p2', 'p3', 'merge'])
    ap.add_argument('--tag', default=None)
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--n-eval', type=int, default=32)
    ap.add_argument('--online-native-steps', type=int, default=20000)
    ap.add_argument('--num-samples', type=int, default=None)
    ap.add_argument('--num-elites', type=int, default=None)
    ap.add_argument('--n-iters', type=int, default=None)
    ap.add_argument('--pusht-n-iters', type=int, default=None)
    ap.add_argument('--p1-budget-aligned', action='store_true')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    ap.add_argument('--out-path', default=None)
    ap.add_argument('--protocol-kind', default='P3', choices=['P1', 'P2', 'P3'])
    ap.add_argument('--shards', nargs='*', default=None)
    args = ap.parse_args()

    doms = list(OFFICIAL_DOMAINS_S54) if not args.domains else list(args.domains)
    out_p = Path(args.out_path) if args.out_path else None
    if args.cmd == 'verify':
        verify_ctrl_s65n(device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'calib':
        dev_c = torch.device(args.device)
        cli_ecc = []
        cli_anom = RES_S65N / 'calib' / f'ecc_anomaly_calib_cli_s{args.seed}_pid{os.getpid()}.json'
        ecc_cs = resolve_and_assert_cuda_gpu_s65l(
            dev_c, gpu_uuid=args.gpu_uuid, event='start', ecc_trace=cli_ecc,
            anomaly_save_path=cli_anom, context='calib_cli_start',
        )
        cli_gpu_ref = ecc_cs['uuid'] if ecc_cs is not None else args.gpu_uuid
        adapter = Hist6WMAdapterS65N(T4_HIST6_CKPT_S65M, device=args.device, use_cudagraph=False)
        cal = fit_or_load_p2_calib_hist6_s65n(adapter, list(OFFICIAL_DOMAINS_S54), seed=args.seed, gpu_uuid=cli_gpu_ref)
        resolve_and_assert_cuda_gpu_s65l(
            dev_c, gpu_uuid=cli_gpu_ref, event='end', ecc_trace=cli_ecc,
            anomaly_save_path=cli_anom, context='calib_cli_end',
        )
        assert _ecc_trace_complete_s65n(
            cal.get('ecc_trace'), expected_final_uuid=cal.get('fit_gpu_ref'),
            require_all_segments_closed=True, require_final_uuid=True,
        )
        # Save this CLI invocation's own runtime ECC check separately — NEVER overwriting cached `cal['ecc_trace']`!
        _atomic_dump_json_s65n(
            RES_S65N / 'calib' / f'calib_cli_check_s{args.seed}.json',
            dict(
                checked_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
                cli_gpu_ref=cli_gpu_ref,
                cli_ecc_trace=cli_ecc,
                cache_fit_gpu_ref=cal.get('fit_gpu_ref'),
            ),
        )
        print(f'[CALIB-P2-S65N] Ready for {len(cal["per_domain"])} domains ({cal["calib_fingerprint"]["protocol"]}, fit_gpu={cal.get("fit_gpu_ref")}, cli_gpu={cli_gpu_ref})', flush=True)
    elif args.cmd == 'p1':
        run_p1_hist6_s65n(
            doms, tag=(args.tag or 'p1_hist6_gmmv2'), n_episodes=args.n_episodes,
            num_samples=(args.num_samples if args.num_samples is not None else 300),
            num_elites=(args.num_elites if args.num_elites is not None else 30),
            n_iters=(args.n_iters if args.n_iters is not None else 6),
            pusht_n_iters=(args.pusht_n_iters if args.pusht_n_iters is not None else 8),
            seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph), out_path=out_p,
        )
    elif args.cmd == 'p2':
        run_p2_hist6_s65n(
            doms, tag=(args.tag or 'p2_hist6_gmmv2'), n_events=args.n_events,
            num_samples=(args.num_samples if args.num_samples is not None else 256),
            num_elites=(args.num_elites if args.num_elites is not None else 32),
            n_iters=(args.n_iters if args.n_iters is not None else 4),
            seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph), out_path=out_p,
        )
    elif args.cmd == 'p3':
        if args.p1_budget_aligned:
            ns = args.num_samples if args.num_samples is not None else 300
            ne = args.num_elites if args.num_elites is not None else 30
            ni = args.n_iters if args.n_iters is not None else 6
            pni = args.pusht_n_iters if args.pusht_n_iters is not None else 8
            tg = args.tag or 'p3_hist6_p1budget_noE4_6B_Ldef_on20k'
        else:
            ns = args.num_samples if args.num_samples is not None else 128
            ne = args.num_elites if args.num_elites is not None else 16
            ni = args.n_iters if args.n_iters is not None else 4
            pni = args.pusht_n_iters if args.pusht_n_iters is not None else ni
            tg = args.tag or (f'p3_hist6_noE4_6B_Ldef_on{args.online_native_steps // 1000}k')
        run_p3_hist6_s65n(
            doms, tag=tg, online_native_steps=args.online_native_steps, n_eval=args.n_eval,
            num_samples=ns, num_elites=ne, n_iters=ni, pusht_n_iters=pni,
            p1_budget_aligned=args.p1_budget_aligned,
            seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph), out_path=out_p,
        )
    elif args.cmd == 'merge':
        assert args.shards and out_p is not None and args.tag
        merge_ctrl_shards_s65n(args.tag, args.protocol_kind, [Path(s) for s in args.shards], out_p)


if __name__ == '__main__':
    main()
