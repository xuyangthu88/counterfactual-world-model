"""Persistent Py3.10 Worker for PushT & CausalWorld — Stage 57 Unified `frameskip=5` Independent Action Blocks.

Upgrades ALL Py3.10 domains (`pusht`, `cw_pushing`, `cw_picking`, `cw_stacking2`) to execute
`frameskip = 5` INDEPENDENT sequential native actions per block:
  - `pusht`:       `5 × 2D = 10D` (`PushTEnv`, max 50 blocks = 250 native steps)
  - `cw_pushing`:  `5 × 9D = 45D` (`CausalWorld(skip_frame=50)`, max 10 blocks = 50 native steps)
  - `cw_picking`:  `5 × 9D = 45D` (`CausalWorld(skip_frame=50)`, max 10 blocks = 50 native steps)
  - `cw_stacking2`:`5 × 9D = 45D` (`CausalWorld(skip_frame=50)`, max 20 blocks = 100 native steps)
Also exports lossless `{PROPRIO + EE + OBJ + STATIC}` node states (with `obj_ang_vel` & full 18D TriFinger
joint pos/vel!) so ZERO official observation channel is ever dropped!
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

N_SLOTS_S57 = 7          # Slots 0..5 physical entities + Slot 6 dedicated PROPRIO node!
STATE_DIM_S57 = 18       # pos(3) + rot6(6) + lin_vel(3) + ang_vel(3) + aux(3)
PROPRIO_DIM_S57 = 24     # Dedicated proprioception vector on Slot 6 (joint pos/vel, finger state/vel)
ROLE_DIM_S57 = 4         # [is_obj(passive dyn), is_ee(effector), is_static, is_proprio]
ACT_DIM_NODE_S57 = 10    # [active_flag(1), raw_action(9)] — fits ALL 9D TriFinger actions losslessly!


def pack_py310_pure_graph_nodes(domain, raw_obs, env=None):
    """Lossless partition of official PushT / CausalWorld obs -> Pure Graph `{PROPRIO + EE + OBJ + STATIC}`."""
    o = np.asarray(raw_obs, dtype=np.float32)
    x = np.zeros((N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
    proprio = np.zeros((PROPRIO_DIM_S57,), dtype=np.float32)
    role = np.zeros((N_SLOTS_S57, ROLE_DIM_S57), dtype=np.float32)
    geom = np.zeros((N_SLOTS_S57, 6), dtype=np.float32)
    ctrl = np.zeros((N_SLOTS_S57,), dtype=np.float32)
    goal_blocks = np.zeros((2, 9), dtype=np.float32)

    if domain == 'pusht':
        # 5D official obs [ax, ay, bx, by, theta] — 100% captured by OBJ(0) + EE(1), no hidden joints!
        x[0, :2] = (o[2:4] - 256.0) / 100.0; x[0, 3:9] = _planar_rot6(o[4])
        x[1, :2] = (o[0:2] - 256.0) / 100.0; x[1, 3:9] = _id_rot6()
        walls = [((256.0, 5.0), 0.0), ((5.0, 256.0), math.pi / 2.0),
                 ((507.0, 256.0), -math.pi / 2.0), ((256.0, 507.0), math.pi)]
        for wi, ((wx, wy), wang) in enumerate(walls):
            x[2 + wi, :2] = [(wx - 256.0) / 100.0, (wy - 256.0) / 100.0]
            x[2 + wi, 3:9] = _planar_rot6(wang)
        role[0] = [1, 0, 0, 0]
        role[1] = [0, 1, 0, 0]
        role[2:6] = [0, 0, 1, 0]
        # Slot 6 PROPRIO inactive on 5D PushT (no hidden robot joints!)
        geom[0] = [-0.60, 0.00, -0.15, 0.60, 1.20, 0.15]
        geom[1] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]
        geom[2:6] = [-0.02, -2.505, -0.50, 0.02, 2.505, 0.50]
        parts = np.zeros((N_SLOTS_S57, 2, 6), dtype=np.float32); parts[:, 0] = geom
        parts[0, 0] = [-0.60, 0.00, -0.15, 0.60, 0.30, 0.15]
        parts[0, 1] = [-0.15, 0.30, -0.15, 0.15, 1.20, 0.15]
        pmask = np.zeros((N_SLOTS_S57, 2), dtype=np.float32)
        pmask[:6, 0] = 1.0; pmask[0, 1] = 1.0
        ctrl[1] = 1.0
        if env is not None:
            gp = np.asarray(env.goal_pose, dtype=np.float32)
            goal_blocks[0, :2] = (gp[:2] - 256.0) / 100.0
            goal_blocks[0, 3:9] = _planar_rot6(gp[2])
        n_tgt = 1
    else:
        sc = CW_SCALE
        ef = o[19:28].reshape(3, 3) * sc
        # Slot 6 PROPRIO holds 100% of TriFinger proprioception: time(0), joint_pos(1:10), joint_vel(10:19)!
        proprio[0] = o[0]
        proprio[1:10] = o[1:10]
        proprio[10:19] = o[10:19]
        role[6] = [0, 0, 0, 1]
        ctrl[6] = 1.0
        x[6, :3] = ef.mean(axis=0); x[6, 3:9] = _id_rot6()
        geom[6] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]

        if domain == 'cw_stacking2':
            # OBJ 0 & OBJ 1: pos, rot6, lin_vel, ang_vel (o[42:45], o[59:62]), AND block size (o[29:32], o[46:49])!
            x[0, :3] = o[32:35] * sc; x[0, 3:9] = _quat_xyzw_to_rot6(o[35:39]); x[0, 9:12] = o[39:42] * sc; x[0, 12:15] = o[42:45]; x[0, 15:18] = o[29:32] * sc
            x[1, :3] = o[49:52] * sc; x[1, 3:9] = _quat_xyzw_to_rot6(o[52:56]); x[1, 9:12] = o[56:59] * sc; x[1, 12:15] = o[59:62]; x[1, 15:18] = o[46:49] * sc
            for fi in range(3):
                x[2 + fi, :3] = ef[fi]; x[2 + fi, 3:9] = _id_rot6()
                role[2 + fi] = [0, 1, 0, 0]; geom[2 + fi] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]; ctrl[2 + fi] = 1.0
            role[0] = [1, 0, 0, 0]; geom[0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            role[1] = [1, 0, 0, 0]; geom[1] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            x[5, :3] = [0.0, 0.0, 0.0]; x[5, 3:9] = _id_rot6()
            role[5] = [0, 0, 1, 0]; geom[5] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
            goal_blocks[0, :3] = o[66:69] * sc; goal_blocks[0, 3:9] = _quat_xyzw_to_rot6(o[69:73])
            goal_blocks[1, :3] = o[77:80] * sc; goal_blocks[1, 3:9] = _quat_xyzw_to_rot6(o[80:84])
            n_tgt = 2
        else:
            x[0, :3] = o[32:35] * sc; x[0, 3:9] = _quat_xyzw_to_rot6(o[35:39]); x[0, 9:12] = o[39:42] * sc; x[0, 12:15] = o[42:45]; x[0, 15:18] = o[29:32] * sc
            for fi in range(3):
                x[1 + fi, :3] = ef[fi]; x[1 + fi, 3:9] = _id_rot6()
                role[1 + fi] = [0, 1, 0, 0]; geom[1 + fi] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]; ctrl[1 + fi] = 1.0
            role[0] = [1, 0, 0, 0]; geom[0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            x[4, :3] = [0.0, 0.0, 0.0]; x[4, 3:9] = _id_rot6()
            role[4] = [0, 0, 1, 0]; geom[4] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
            goal_blocks[0, :3] = o[49:52] * sc; goal_blocks[0, 3:9] = _quat_xyzw_to_rot6(o[52:56])
            n_tgt = 1
        present = (role.sum(axis=-1) > 0.5).astype(np.float32)
        parts = np.zeros((N_SLOTS_S57, 2, 6), dtype=np.float32); parts[:, 0] = geom
        pmask = np.zeros((N_SLOTS_S57, 2), dtype=np.float32); pmask[:, 0] = present

    return dict(
        x=x, proprio=proprio, role=role, geom=geom, parts=parts, part_mask=pmask,
        ctrl_mask=ctrl, goal_blocks=goal_blocks, n_targets=n_tgt, goal=goal_blocks[0].copy(),
    )


class OfficialPy310InstanceS57(OfficialPy310InstanceS54):
    """Unified `frameskip=5` Py3.10 official PushT & CausalWorld worker (strict 5-independent-action blocks!)."""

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
                self.env = CausalWorld(
                    task=task, skip_frame=50, enable_visualization=False,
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
        tot_r, last_r, last_frac, last_succ = 0.0, 0.0, 0.0, 0.0
        done_native = False
        o = self._last_obs
        for si in range(self.frameskip):
            a_n = a_blk[si]
            a_env = ((a_n + 1.0) * 0.5 * 512.0) if self.domain == 'pusht' else a_n.astype(np.float64)
            o_raw, r, d, inf = self.env.step(a_env)
            o = np.asarray(o_raw, dtype=np.float32)
            tot_r += float(r)
            last_r = float(r)
            if self.domain == 'pusht':
                last_frac = float(r)
                last_succ = float(bool(d))
            else:
                last_frac = float(inf.get('fractional_success', 0.0))
                last_succ = float(last_frac > 0.9)
            if d:
                done_native = True
                if self.domain == 'pusht':
                    break
        ent = pack_py310_pure_graph_nodes(self.domain, o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        off_r = last_r if self.domain == 'pusht' else tot_r
        return o, off_r, done_native, last_frac, last_succ, ent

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
        for ki in range(k_cnt):
            self.restore(snap)
            for ti in range(h_len):
                o, off_r, _, frac, succ, ent = self._step_official_once(seqs[ki, ti])
                obs_out[ki, ti] = o
                ent_out[ki, ti] = ent['x']
                pro_out[ki, ti] = ent['proprio']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = frac
                succ_out[ki, ti] = succ
        self.restore(snap)
        return obs_out, ent_out, pro_out, rew_out, frac_out, succ_out

    def step(self, norm_action):
        o, off_r, done_nat, frac, succ, ent = self._step_official_once(norm_action)
        self.step_count += 1
        trunc = (self.step_count >= self.max_steps)
        term = bool(done_nat) if self.domain == 'pusht' else False
        info = dict(
            official_reward=float(off_r),
            official_frac_success=float(frac),
            official_success=float(succ),
            step_count=int(self.step_count),
            TimeLimit_truncated=bool(trunc and not term),
        )
        return dict(obs=o, **ent), float(off_r), term, trunc, info


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS57()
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
