"""Stage 59 Persistent Py3.10 Worker for PushT & CausalWorld — All Codex Audit Bugs Fixed.

Fixes ALL Py3.10 environment bugs identified in `background_audit_20261214_041339_report.json` cleanly
without modifying Stage 48–58 files:
  1. PushT Native Reward Summation: accumulates `tot_r` across ALL executed native substeps (fixes Stage 57's
     `off_r = last_r` bug that dropped 4/5 substep rewards!).
  2. Strict Early-Termination Tracking: tracks `exec_len` (actual executed substeps in `0..5`), `done_native`,
     and `valid_step` (`1.0` ONLY when `exec_len == frameskip` on a live branch; immediately stops stepping
     a terminated branch and marks all subsequent blocks `valid_step = 0.0`).
  3. Per-Substep + Block-Endpoint Success Granularity: returns both `substep_off_succ` (max over executed
     substeps) and `block_off_succ` (final substep), PLUS `substep_x` (per-substep entity positions for
     exact per-substep goal-state success evaluation during CEM).
  4. Official Default CausalWorld `skip_frame=10` (`dt=0.04s`, 25 Hz): fixes the Stage 54->57 accidental
     double-frameskip bug (`skip_frame=50 × frameskip=5 = 250` PyBullet ticks = `1.00s`/block); restoring
     CausalWorld's official upstream default `skip_frame=10` makes each 5-action block `5 × 10 = 50`
     PyBullet ticks = `0.20s` (matching Fetch `0.20s` & OGBench `0.25s`, `max_ep_len=250/250/500`).
  5. Read-Only Ground-Truth Simulator Contact Flags `gt_contact (7, 7)`: directly queries Pymunk
     `env.n_contact_points` on PushT and PyBullet `p.getContactPoints` per finger/block on CausalWorld,
     strictly for post-hoc causal graph AUROC/AP evaluation (NEVER exposed to any model or training loss!).
"""
import math
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.stage54.official_py310_worker_s54 import (
    CW_SCALE,
    OfficialPy310InstanceS54,
    _id_rot6,
    _planar_rot6,
    _quat_xyzw_to_rot6,
    _read_exact,
    _to_plain,
)
from whatif.stage57.official_py310_worker_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
    pack_py310_pure_graph_nodes,
)


def _query_py310_gt_contact(domain, env):
    """Exact simulator ground-truth undirected contact matrix `(7, 7)` (read-only evaluation metadata)."""
    cmat = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
    if domain == 'pusht':
        if getattr(env, 'n_contact_points', 0) > 0:
            cmat[0, 1] = 1.0
            cmat[1, 0] = 1.0
        return cmat

    import pybullet as p
    cid = env._pybullet_client_full_id
    r_id = 1  # trifingeredu body id
    obj_entries = list(env._stage._rigid_objects.values())
    if domain == 'cw_stacking2':
        # OBJ slots 0, 1; EE finger slots 2, 3, 4
        b_ids = [obj_entries[0]._block_ids[0], obj_entries[1]._block_ids[0]]
        ee_base = 2
    else:
        # OBJ slot 0; EE finger slots 1, 2, 3
        b_ids = [obj_entries[0]._block_ids[0]]
        ee_base = 1

    for oi, bid in enumerate(b_ids):
        pts = p.getContactPoints(bodyA=r_id, bodyB=bid, physicsClientId=cid)
        for cp in pts:
            link_a = int(cp[3])
            if 1 <= link_a <= 5:
                fi = 0
            elif 6 <= link_a <= 10:
                fi = 1
            elif 11 <= link_a <= 15:
                fi = 2
            else:
                continue
            es = ee_base + fi
            cmat[oi, es] = 1.0
            cmat[es, oi] = 1.0
    if len(b_ids) == 2:
        pts_oo = p.getContactPoints(bodyA=b_ids[0], bodyB=b_ids[1], physicsClientId=cid)
        if len(pts_oo) > 0:
            cmat[0, 1] = 1.0
            cmat[1, 0] = 1.0
    return cmat


class OfficialPy310InstanceS59(OfficialPy310InstanceS54):
    """Stage 59 Unified `frameskip=5` Py3.10 Worker (Official CW `skip_frame=10`, Exact PushT Sum Reward & Term Masks)."""

    def reset(self, domain, seed, frameskip=5):
        if self.domain != domain or self.env is None:
            self._close()
            self.domain = domain
            if domain == 'pusht':
                from diffusion_policy.env.pusht.pusht_env import PushTEnv
                self.env = PushTEnv()
                self._native_max_steps = 250
            elif domain.startswith('cw_'):
                from causal_world.envs.causalworld import CausalWorld
                from causal_world.task_generators import generate_task
                tname = domain[3:]
                task = generate_task(task_generator_id=tname)
                # Official CausalWorld default `skip_frame=10` (dt=0.04s, 25Hz -> 5-action block = 0.20s!)
                self.env = CausalWorld(
                    task=task, skip_frame=10, enable_visualization=False,
                    normalize_observations=False, normalize_actions=True,
                )
                self.env.set_action_mode('end_effector_positions')
                self._native_max_steps = int(self.env._max_episode_length)
            else:
                raise ValueError(f'Unknown py310 official domain={domain}')
        self.frameskip = int(frameskip)
        self.max_steps = max(1, self._native_max_steps // self.frameskip)
        self.step_count = 0
        self.env.seed(int(seed))
        np.random.seed(int(seed) % (2**31 - 1))
        o = np.asarray(self.env.reset(), dtype=np.float32)
        if domain.startswith('cw_'):
            self.env.do_intervention(self.env.sample_new_goal())
            o = np.asarray(self.env._task.filter_structured_observations(), dtype=np.float32)
        ent = pack_py310_pure_graph_nodes(domain, o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        return dict(obs=o, **ent)

    def _unpack_block(self, norm_action_block):
        adim = 2 if self.domain == 'pusht' else 9
        a = np.asarray(norm_action_block, dtype=np.float32)
        if a.ndim == 1:
            if a.size == self.frameskip * adim:
                a = a.reshape(self.frameskip, adim)
            else:
                raise ValueError(f'Strict F={self.frameskip} block required for {self.domain}, got {a.shape}')
        elif a.ndim == 2:
            assert a.shape == (self.frameskip, adim), f'Expected {(self.frameskip, adim)}, got {a.shape}'
        else:
            raise ValueError(f'Invalid action block ndim={a.ndim}')
        return np.clip(a, -1.0, 1.0)

    def _step_official_once(self, norm_action_block):
        a_blk = self._unpack_block(norm_action_block)
        tot_r, last_frac, last_succ, sub_any_succ = 0.0, 0.0, 0.0, 0.0
        done_native = False
        exec_len = 0
        o = self._last_obs
        ent = None
        sub_xs = []
        gt_c = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
        for si in range(self.frameskip):
            a_n = a_blk[si]
            a_env = ((a_n + 1.0) * 0.5 * 512.0) if self.domain == 'pusht' else a_n.astype(np.float64)
            o_raw, r, d, inf = self.env.step(a_env)
            exec_len += 1
            o = np.asarray(o_raw, dtype=np.float32)
            tot_r += float(r)
            if self.domain == 'pusht':
                last_frac = float(r)
                last_succ = float(bool(d))
            else:
                last_frac = float(inf.get('fractional_success', 0.0))
                last_succ = float(last_frac > 0.9)
            sub_any_succ = max(sub_any_succ, last_succ)
            ent = pack_py310_pure_graph_nodes(self.domain, o, env=self.env)
            sub_xs.append(ent['x'].copy())
            gt_c = np.maximum(gt_c, _query_py310_gt_contact(self.domain, self.env))
            if d:
                done_native = True
                break
        if ent is None:
            ent = pack_py310_pure_graph_nodes(self.domain, o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        # FIXED: return exact `tot_r` summed across ALL executed native substeps for BOTH PushT and CausalWorld!
        return o, tot_r, done_native, last_frac, last_succ, sub_any_succ, exec_len, ent, np.stack(sub_xs, axis=0), gt_c

    def rollout_fork_trajectories(self, norm_seqs_khfa):
        snap = self.snapshot()
        seqs = np.asarray(norm_seqs_khfa, dtype=np.float32)
        k_cnt, h_len = seqs.shape[:2]
        obs_dim = len(self._last_obs)
        obs_out = np.zeros((k_cnt, h_len, obs_dim), dtype=np.float32)
        ent_out = np.zeros((k_cnt, h_len, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
        pro_out = np.zeros((k_cnt, h_len, PROPRIO_DIM_S57), dtype=np.float32)
        rew_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        frac_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        succ_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        exec_len_out = np.zeros((k_cnt, h_len), dtype=np.int32)
        valid_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        gt_c_out = np.zeros((k_cnt, h_len, N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)

        for ki in range(k_cnt):
            self.restore(snap)
            dead = False
            last_o = self._last_obs.copy()
            last_ent = pack_py310_pure_graph_nodes(self.domain, last_o, env=self.env)
            for ti in range(h_len):
                if dead:
                    obs_out[ki, ti] = last_o
                    ent_out[ki, ti] = last_ent['x']
                    pro_out[ki, ti] = last_ent['proprio']
                    exec_len_out[ki, ti] = 0
                    valid_out[ki, ti] = 0.0
                    continue
                o, off_r, done_nat, frac, succ, _sub_s, ex_l, ent, _sxs, gtc = self._step_official_once(seqs[ki, ti])
                obs_out[ki, ti] = o
                ent_out[ki, ti] = ent['x']
                pro_out[ki, ti] = ent['proprio']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = frac
                succ_out[ki, ti] = succ
                exec_len_out[ki, ti] = int(ex_l)
                # Valid ONLY if all `frameskip` native actions executed completely!
                valid_out[ki, ti] = 1.0 if (ex_l == self.frameskip) else 0.0
                gt_c_out[ki, ti] = gtc
                last_o = o
                last_ent = ent
                if done_nat:
                    dead = True
        self.restore(snap)
        return obs_out, ent_out, pro_out, rew_out, frac_out, succ_out, exec_len_out, valid_out, gt_c_out

    def step(self, norm_action):
        o, off_r, done_nat, frac, succ, sub_succ, ex_l, ent, sub_xs, gtc = self._step_official_once(norm_action)
        self.step_count += 1
        trunc = (self.step_count >= self.max_steps)
        term = bool(done_nat and self.domain == 'pusht')
        info = dict(
            official_reward=float(off_r),
            official_frac_success=float(frac),
            official_success=float(succ),
            official_substep_any_success=float(sub_succ),
            exec_len=int(ex_l),
            substep_xs=sub_xs,
            gt_contact=gtc,
            step_count=int(self.step_count),
            TimeLimit_truncated=bool(trunc and not term),
        )
        return dict(obs=o, **ent), float(off_r), term, bool(trunc), info


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS59()
    inp = sys.stdin.buffer
    while True:
        hdr = _read_exact(inp, 4)
        if hdr is None:
            break
        n = struct.unpack('!I', hdr)[0]
        buf = _read_exact(inp, n)
        if buf is None:
            break
        msg = pickle.loads(buf)
        cmd = msg[0]
        if cmd == 'quit':
            inst._close()
            break
        if cmd == 'reset':
            res = inst.reset(msg[1], msg[2], msg[3])
        elif cmd == 'step':
            res = inst.step(np.asarray(msg[1], dtype=np.float32))
        elif cmd == 'fork_traj':
            res = inst.rollout_fork_trajectories(np.asarray(msg[1], dtype=np.float32))
        elif cmd == 'snapshot':
            res = inst.snapshot()
        elif cmd == 'restore':
            inst.restore(msg[1]); res = True
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
