"""Stage 56 True Multi-Action-Block Official-API Environment Adapter (8 Benchmarks).

Fixes Stage 54/55's action-block DoF simplification on frameskip=5 domains (`pusht`, `ogbench_single`,
`ogbench_double`) cleanly without touching Stage 48–55 files:
  - Unified multi-action-block shape across all 8 domains:
      * `MAX_BLOCK_STEPS = 5`, `MAX_ACT_DIM = 9`, `BLOCK_FLAT_DIM = 45`
      * Active block dimension `m_d = frameskip * act_dim`:
          - `pusht`:          `5 × 2 = 10` (matches Fork-JEPA Tab. 1 `m = 10`!)
          - `ogbench_single`: `5 × 5 = 25` (matches Fork-JEPA Tab. 1 `m = 25`!)
          - `ogbench_double`: `5 × 5 = 25` (matches Fork-JEPA Tab. 1 `m = 25`!)
          - `fetch_push/slide`: `1 × 4 = 4` (native `frameskip = 1`)
          - `cw_pushing/picking/stacking2`: `1 × 9 = 9` (native `skip_frame = 50, frameskip = 1`)
  - Every `step(a_block)` executes the `frameskip` INDEPENDENT actions `[a_0, ..., a_{F-1}]`
    sequentially via official `env.step(a_j)` (breaking immediately on `term` or `trunc`), matching
    `galilai-group/stable-worldmodel@21446f1e/policy.py:517-527`!
  - Preserves 100% official rewards (`official_simulator_reward_s55_torch`, including exact sparse
    `{0, 1}` on OGBench and exact raw-quaternion `cw_pushing`), unmodified official observations,
    goals, and time limits.
"""
import os
import subprocess

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import (
    ACT_DIM_NODE,
    DOMAIN_TO_ID,
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    N_SLOTS,
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    PY310_PYTHON,
    STATE_DIM_S54,
    OfficialEnvS54,
    _recv_ipc,
    _send_ipc,
    hold_still_action,
    official_action_to_node_action,
    official_obs_to_entities_torch,
    pad_obs_raw,
)
from whatif.stage55.official_rewards_s55 import official_simulator_reward_s55_torch

MAX_BLOCK_STEPS = 5
BLOCK_FLAT_DIM = MAX_BLOCK_STEPS * MAX_ACT_DIM  # 45


def block_act_dim(domain):
    """Active flat action-block dimension `m_d = frameskip * act_dim` (PushT=10, Cube=25, Fetch=4, CW=9)."""
    sp = OFFICIAL_SPEC_S54[domain]
    return int(sp['frameskip']) * int(sp['act_dim'])


def pad_act_block_raw(a_block, frameskip, act_dim, flat=False):
    """Pad an action block `(..., F, act_dim)` (flat=False) or `(..., F*act_dim)` (flat=True) into `(..., 5, 9)` + mask."""
    f_steps, adim = int(frameskip), int(act_dim)
    if torch.is_tensor(a_block):
        a = a_block.float()
        if flat:
            assert a.shape[-1] == f_steps * adim, f'Expected flat last dim {f_steps * adim}, got {a.shape}'
            a = a.unflatten(-1, (f_steps, adim))
        else:
            assert a.ndim >= 2 and a.shape[-2:] == (f_steps, adim), f'Expected (..., {f_steps}, {adim}), got {a.shape}'
        lead = a.shape[:-2]
        out = a.new_zeros((*lead, MAX_BLOCK_STEPS, MAX_ACT_DIM))
        mask = a.new_zeros((*lead, MAX_BLOCK_STEPS, MAX_ACT_DIM))
        out[..., :f_steps, :adim] = a.clamp(-1.0, 1.0)
        mask[..., :f_steps, :adim] = 1.0
        return out, mask

    a = np.asarray(a_block, dtype=np.float32)
    if flat:
        assert a.shape[-1] == f_steps * adim, f'Expected flat last dim {f_steps * adim}, got {a.shape}'
        a = a.reshape(*a.shape[:-1], f_steps, adim)
    else:
        assert a.ndim >= 2 and a.shape[-2:] == (f_steps, adim), f'Expected (..., {f_steps}, {adim}), got {a.shape}'
    lead = a.shape[:-2]
    out = np.zeros((*lead, MAX_BLOCK_STEPS, MAX_ACT_DIM), dtype=np.float32)
    mask = np.zeros((*lead, MAX_BLOCK_STEPS, MAX_ACT_DIM), dtype=np.float32)
    out[..., :f_steps, :adim] = np.clip(a, -1.0, 1.0)
    mask[..., :f_steps, :adim] = 1.0
    return out, mask


def block_raw_to_block_node(domain, a_block, flat=False, frameskip=None):
    """Map action block `(..., F, act_dim)` (flat=False) or `(..., F*act_dim)` (flat=True) -> `(..., 5, 6, 7)`."""
    sp = OFFICIAL_SPEC_S54[domain]
    f_steps = int(sp['frameskip'] if frameskip is None else frameskip)
    adim = int(sp['act_dim'])
    if torch.is_tensor(a_block):
        a = a_block.float()
        if flat:
            assert a.shape[-1] == f_steps * adim, f'Expected flat last dim {f_steps * adim}, got {a.shape}'
            a = a.unflatten(-1, (f_steps, adim))
        else:
            assert a.ndim >= 2 and a.shape[-2:] == (f_steps, adim), f'Expected (..., {f_steps}, {adim}), got {a.shape}'
        node_active = official_action_to_node_action(domain, a)  # (..., F, 6, 7)
        lead = a.shape[:-2]
        out = node_active.new_zeros((*lead, MAX_BLOCK_STEPS, N_SLOTS, ACT_DIM_NODE))
        out[..., :f_steps, :, :] = node_active
        return out

    a = np.asarray(a_block, dtype=np.float32)
    if flat:
        assert a.shape[-1] == f_steps * adim, f'Expected flat last dim {f_steps * adim}, got {a.shape}'
        a = a.reshape(*a.shape[:-1], f_steps, adim)
    else:
        assert a.ndim >= 2 and a.shape[-2:] == (f_steps, adim), f'Expected (..., {f_steps}, {adim}), got {a.shape}'
    node_active = official_action_to_node_action(domain, a).astype(np.float32)  # (..., F, 6, 7)
    lead = a.shape[:-2]
    out = np.zeros((*lead, MAX_BLOCK_STEPS, N_SLOTS, ACT_DIM_NODE), dtype=np.float32)
    out[..., :f_steps, :, :] = node_active
    return out


def hold_still_action_block(domain, official_obs):
    """Physics-faithful hold-still action block `(frameskip, act_dim)` (flat shape `m_d`)."""
    f_steps = int(OFFICIAL_SPEC_S54[domain]['frameskip'])
    a0 = hold_still_action(domain, official_obs)
    return np.repeat(a0[None], f_steps, axis=0).astype(np.float32)


class OfficialEnvS56(OfficialEnvS54):
    """Official 8-benchmark environment adapter executing true sequential `(frameskip, act_dim)` action blocks."""

    def __init__(self, domain, frameskip=None):
        super().__init__(domain, frameskip=frameskip)
        # Replace Py3.10 worker process with Stage 56 multi-action-block worker!
        if self._proc is not None:
            try:
                _send_ipc(self._proc, ('quit',))
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            env_vars = dict(
                os.environ,
                PYTHONPATH=f"{ROOT / 'work/stage7/upstream/pusht'}{os.pathsep}{ROOT}",
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
            )
            self._proc = subprocess.Popen(
                [PY310_PYTHON, '-u', '-m', 'whatif.stage56.official_py310_worker_s56'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )

    def _unpack_block(self, action_block):
        a = np.asarray(action_block, dtype=np.float32)
        if a.ndim == 1:
            if a.size == self.frameskip * self.act_dim:
                a = a.reshape(self.frameskip, self.act_dim)
            else:
                raise ValueError(
                    f'Strict Stage 56 multi-action block required: expected flat size {self.frameskip * self.act_dim} '
                    f'for {self.domain} (F={self.frameskip}, d={self.act_dim}), got {a.shape}'
                )
        elif a.ndim == 2:
            assert a.shape == (self.frameskip, self.act_dim), f'Expected {(self.frameskip, self.act_dim)}, got {a.shape}'
        else:
            raise ValueError(f'Invalid action block ndim={a.ndim}')
        return np.clip(a, -1.0, 1.0)

    def reset(self, seed=0):
        obs = super().reset(seed=seed)
        self._act_hist_raw = np.zeros((HIST_LEN - 1, MAX_BLOCK_STEPS, MAX_ACT_DIM), dtype=np.float32)
        self._act_hist_node = np.zeros((HIST_LEN - 1, MAX_BLOCK_STEPS, N_SLOTS, ACT_DIM_NODE), dtype=np.float32)
        return self._pack_obs(self._last_obs, self._last_ent)

    def _pack_obs(self, flat_o, ent):
        obs_pad, obs_mask = pad_obs_raw(flat_o)
        _, act_block_mask = pad_act_block_raw(
            np.zeros((self.frameskip, self.act_dim), dtype=np.float32), self.frameskip, self.act_dim,
        )
        return dict(
            domain=self.domain,
            domain_id=int(self.domain_id),
            block_steps=int(self.frameskip),
            official_obs=flat_o.copy(),
            obs_pad=obs_pad,
            obs_mask=obs_mask,
            act_block_mask=act_block_mask,             # (5, 9)
            obs_hist=self._obs_hist.copy(),            # (3, 84)
            ent_hist=self._ent_hist.copy(),            # (3, 6, 14)
            act_hist_raw=self._act_hist_raw.copy(),    # (2, 5, 9) full past action blocks!
            act_hist_node=self._act_hist_node.copy(),  # (2, 5, 6, 7)
            hist_valid=self._hist_valid.copy(),        # (3,)
            x=ent['x'].copy(),
            role=ent['role'].copy(),
            geom=ent['geom'].copy(),
            parts=ent['parts'].copy(),
            part_mask=ent['part_mask'].copy(),
            ctrl_mask=ent['ctrl_mask'].copy(),
            goal=ent['goal'].copy(),
            goal_blocks=ent['goal_blocks'].copy(),
            n_targets=int(ent['n_targets']),
            step_count=int(self.step_count),
            max_steps=int(self.max_steps),
        )

    def _push_history(self, flat_o, x_ent, a_block):
        obs_pad, _ = pad_obs_raw(flat_o)
        a_blk_pad, _ = pad_act_block_raw(a_block, self.frameskip, self.act_dim)
        a_blk_node = block_raw_to_block_node(self.domain, a_block, frameskip=self.frameskip)
        self._obs_hist = np.concatenate([self._obs_hist[1:], obs_pad[None]], axis=0)
        self._ent_hist = np.concatenate([self._ent_hist[1:], x_ent[None]], axis=0)
        self._act_hist_raw = np.concatenate([self._act_hist_raw[1:], a_blk_pad[None]], axis=0)
        self._act_hist_node = np.concatenate([self._act_hist_node[1:], a_blk_node[None]], axis=0)
        self._hist_valid = np.concatenate([self._hist_valid[1:], np.array([1.0], dtype=np.float32)], axis=0)

    def _step_mujoco_once(self, norm_action_block):
        a_blk = self._unpack_block(norm_action_block)  # (frameskip, act_dim)
        tot_r, last_succ, last_sparse = 0.0, 0.0, 0.0
        term_any, trunc_any = False, False
        flat_o, ent = self._last_obs, self._last_ent
        for si in range(self.frameskip):
            a = a_blk[si]
            if self.domain in ('fetch_push', 'fetch_slide'):
                o_d, r, term, trunc, inf = self._env.step(a)
                flat_o = np.concatenate([o_d['observation'], o_d['achieved_goal'], o_d['desired_goal']]).astype(np.float32)
                ent = self._fetch_obs_to_entities(o_d)
                tot_r += float(r)
                last_succ = float(inf.get('is_success', 0.0))
                last_sparse = float(0.0 if last_succ > 0.5 else -1.0)
            else:
                o_v, r, term, trunc, inf = self._env.step(a)
                flat_o = np.concatenate([np.asarray(o_v, dtype=np.float32), self._last_goal]).astype(np.float32)
                ent = self._ogb_obs_to_entities(o_v, self._last_goal)
                tot_r += float(r)
                last_succ = float(inf.get('success', 0.0))
                last_sparse = float(r)
            term_any = term_any or bool(term)
            trunc_any = trunc_any or bool(trunc)
            if term_any or trunc_any:
                break
        return flat_o, tot_r, term_any, trunc_any, last_succ, last_sparse, ent

    def step(self, norm_action_block):
        a_blk = self._unpack_block(norm_action_block)  # (frameskip, act_dim)
        if self._proc is None:
            flat_o, off_r, term, trunc_n, succ, sp_r, ent = self._step_mujoco_once(a_blk)
            self._last_obs = flat_o
            self._last_ent = ent
            self._prev_x_pos = ent['x'][:, :3].copy()
            self._push_history(flat_o, ent['x'], a_blk)
            self.step_count += 1
            trunc = bool(trunc_n or (self.step_count >= self.max_steps))
            info = dict(
                official_reward=float(off_r),
                official_sparse_reward=float(sp_r),
                official_success=float(succ),
                official_frac_success=float(succ),
                step_count=int(self.step_count),
                TimeLimit_truncated=bool(trunc and not term),
            )
            return self._pack_obs(flat_o, ent), float(off_r), bool(term), trunc, info

        _send_ipc(self._proc, ('step', a_blk))
        res_d, off_r, term, trunc, info = _recv_ipc(self._proc)
        flat_o = np.asarray(res_d['obs'], dtype=np.float32)
        ent = {
            k: (int(res_d[k]) if k == 'n_targets' else np.asarray(res_d[k], dtype=np.float32))
            for k in ('x', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
        self._last_obs = flat_o
        self._last_ent = ent
        self._prev_x_pos = ent['x'][:, :3].copy()
        self._push_history(flat_o, ent['x'], a_blk)
        self.step_count += 1
        info['official_sparse_reward'] = float(info['official_success'])
        return self._pack_obs(flat_o, ent), float(off_r), bool(term), bool(trunc), info

    def rollout_fork_trajectories(self, norm_seqs_khfa):
        """Exact deterministic multi-step counterfactual fork rollout `(K, H, F, act_dim)` from current state!"""
        seqs = np.clip(np.asarray(norm_seqs_khfa, dtype=np.float32), -1.0, 1.0)
        if seqs.ndim == 3 and seqs.shape[-1] == self.frameskip * self.act_dim:
            seqs = seqs.reshape(seqs.shape[0], seqs.shape[1], self.frameskip, self.act_dim)
        assert seqs.ndim == 4 and seqs.shape[2:] == (self.frameskip, self.act_dim), f'Bad fork shape {seqs.shape}'
        k_cnt, h_len = seqs.shape[:2]
        obs_pad_out = np.zeros((k_cnt, h_len, MAX_OBS_DIM), dtype=np.float32)
        if self._proc is not None:
            _send_ipc(self._proc, ('fork_traj', seqs))
            obs_kh, ent_kh, rew_kh, frac_kh, succ_kh = _recv_ipc(self._proc)
            obs_kh = np.asarray(obs_kh, dtype=np.float32)
            obs_pad_out[:, :, :obs_kh.shape[-1]] = obs_kh
            return (
                obs_pad_out,
                np.asarray(ent_kh, dtype=np.float32),
                np.asarray(rew_kh, dtype=np.float32),
                np.asarray(frac_kh, dtype=np.float32),
                np.asarray(succ_kh, dtype=np.float32),
            )

        snap = self._snapshot_mujoco()
        ent_out = np.zeros((k_cnt, h_len, N_SLOTS, STATE_DIM_S54), dtype=np.float32)
        rew_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        frac_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        succ_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        for ki in range(k_cnt):
            self._restore_mujoco(snap)
            for ti in range(h_len):
                flat_o, off_r, _, _, succ, _, ent = self._step_mujoco_once(seqs[ki, ti])
                self._last_obs = flat_o
                self._last_ent = ent
                self._prev_x_pos = ent['x'][:, :3].copy()
                obs_pad_out[ki, ti, :len(flat_o)] = flat_o
                ent_out[ki, ti] = ent['x']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = succ
                succ_out[ki, ti] = succ
        self._restore_mujoco(snap)
        return obs_pad_out, ent_out, rew_out, frac_out, succ_out


__all__ = [
    'ACT_DIM_NODE', 'BLOCK_FLAT_DIM', 'DOMAIN_TO_ID', 'HIST_LEN',
    'MAX_ACT_DIM', 'MAX_BLOCK_STEPS', 'MAX_OBS_DIM', 'N_SLOTS',
    'OFFICIAL_DOMAINS_S54', 'OFFICIAL_SPEC_S54', 'STATE_DIM_S54',
    'OfficialEnvS56', 'block_act_dim', 'block_raw_to_block_node',
    'hold_still_action', 'hold_still_action_block',
    'official_action_to_node_action', 'official_obs_to_entities_torch',
    'official_simulator_reward_s55_torch', 'pad_act_block_raw', 'pad_obs_raw',
]
