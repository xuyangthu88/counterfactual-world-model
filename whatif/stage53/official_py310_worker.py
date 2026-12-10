"""Persistent Python-3.10 Official-API Worker for PushT & CausalWorld (Stage 53).

Runs strictly UNMODIFIED official third-party environments under /tmp/whatif-push-venv/bin/python:
  - `pusht`       : Official `diffusion_policy.env.pusht.pusht_env.PushTEnv`
                    Exact 5D obs [ax, ay, bx, by, theta], exact 2D action Box(0, 512, (2,)),
                    exact polygon IoU reward & coverage > 0.95 success, frameskip=5 (LeWM/Fork-JEPA).
  - `cw_pushing`  : Official `CausalWorld(pushing)` with `end_effector_positions`
                    Exact 56D obs, exact 9D SIMULTANEOUS 3-finger action, official dense reward & frac > 0.9.
  - `cw_picking`  : Official `CausalWorld(picking)` with `end_effector_positions`
                    Exact 56D obs, exact 9D SIMULTANEOUS 3-finger action (pinch & lift solvable!).
  - `cw_stacking2`: Official `CausalWorld(stacking2)` with `end_effector_positions`
                    Exact 84D obs, exact 9D SIMULTANEOUS 3-finger action, 2 target cubes!

Supports exact deterministic `snapshot` / `restore` (PyMunk body state / PyBullet `saveState`)
for paired fork-future counterfactual rollouts & Oracle-Physics CEM verification.
"""
import math
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.effects.collect import ROOT

PUSHT_ROOT = str(ROOT / 'work/stage7/upstream/pusht')
if PUSHT_ROOT not in sys.path:
    sys.path.insert(0, PUSHT_ROOT)


def _quat_xyzw_to_rot6(q):
    """Convert PyBullet quaternion [x, y, z, w] -> 6D continuous rotation."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
        2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
    ], dtype=np.float32)


def _planar_rot6(ang):
    c, s = math.cos(float(ang)), math.sin(float(ang))
    return np.array([c, s, 0.0, -s, c, 0.0], dtype=np.float32)


def _id_rot6():
    return np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)


class OfficialPy310Instance:
    """100% unmodified official PushT & CausalWorld instance with exact snapshot/restore."""

    def __init__(self):
        self.env = None
        self.domain = None
        self.frameskip = 5
        self.max_steps = 50
        self.step_count = 0
        self._cw_saved_id = None
        self._last_obs = None
        self._last_frac = 0.0
        self._last_succ = 0.0
        self._last_rew = 0.0

    def _close(self):
        if self.env is not None:
            if self._cw_saved_id is not None and self.domain and self.domain.startswith('cw_'):
                try:
                    import pybullet as pb
                    pb.removeState(self._cw_saved_id, physicsClientId=self.env._pybullet_client_full_id)
                except Exception:
                    pass
                self._cw_saved_id = None
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None

    def _cw_obs_to_entities(self, raw_obs):
        """Lossless read-only slice of official CausalWorld unnormalized obs -> (6, 9) entities & (2, 9) goals."""
        o = np.asarray(raw_obs, dtype=np.float32)
        scale = 1.0 / 0.065  # match standard cube-width unit scale for world models
        x = np.zeros((6, 9), dtype=np.float32)
        goal_blocks = np.zeros((2, 9), dtype=np.float32)
        role = np.zeros((6, 3), dtype=np.float32)
        geom = np.zeros((6, 6), dtype=np.float32)
        ctrl = np.zeros((6,), dtype=np.float32)

        # Fingers are ALWAYS at o[19:28] (3 fingers x 3D end-effector positions!)
        ef = o[19:28].reshape(3, 3) * scale
        if self.domain == 'cw_stacking2':
            # Block 1: pos o[32:35], quat o[35:39]; Block 2: pos o[49:52], quat o[52:56]
            x[0, :3] = o[32:35] * scale; x[0, 3:9] = _quat_xyzw_to_rot6(o[35:39])
            x[1, :3] = o[49:52] * scale; x[1, 3:9] = _quat_xyzw_to_rot6(o[52:56])
            for fi in range(3):
                x[2 + fi, :3] = ef[fi]; x[2 + fi, 3:9] = _id_rot6()
                role[2 + fi] = [0, 1, 0]; geom[2 + fi] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]; ctrl[2 + fi] = 1.0
            role[0] = [1, 0, 0]; geom[0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            role[1] = [1, 0, 0]; geom[1] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            x[5, :3] = [0.0, 0.0, 0.0]; x[5, 3:9] = _id_rot6()
            role[5] = [0, 0, 1]; geom[5] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
            # Goal 1: o[66:69], quat o[69:73]; Goal 2: o[77:80], quat o[80:84]
            goal_blocks[0, :3] = o[66:69] * scale; goal_blocks[0, 3:9] = _quat_xyzw_to_rot6(o[69:73])
            goal_blocks[1, :3] = o[77:80] * scale; goal_blocks[1, 3:9] = _quat_xyzw_to_rot6(o[80:84])
            n_tgt = 2
        else:
            # pushing / picking: Block 0: pos o[32:35], quat o[35:39]; Goal 0: pos o[49:52], quat o[52:56]
            x[0, :3] = o[32:35] * scale; x[0, 3:9] = _quat_xyzw_to_rot6(o[35:39])
            for fi in range(3):
                x[1 + fi, :3] = ef[fi]; x[1 + fi, 3:9] = _id_rot6()
                role[1 + fi] = [0, 1, 0]; geom[1 + fi] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]; ctrl[1 + fi] = 1.0
            role[0] = [1, 0, 0]; geom[0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            x[4, :3] = [0.0, 0.0, 0.0]; x[4, 3:9] = _id_rot6()
            role[4] = [0, 0, 1]; geom[4] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
            goal_blocks[0, :3] = o[49:52] * scale; goal_blocks[0, 3:9] = _quat_xyzw_to_rot6(o[52:56])
            n_tgt = 1
        present = (role.sum(axis=-1) > 0.5).astype(np.float32)
        parts = np.zeros((6, 2, 6), dtype=np.float32)
        parts[:, 0] = geom
        pmask = np.zeros((6, 2), dtype=np.float32)
        pmask[:, 0] = present
        return dict(
            x=x, role=role, geom=geom, parts=parts, part_mask=pmask,
            ctrl_mask=ctrl, goal_blocks=goal_blocks, n_targets=n_tgt,
            goal=goal_blocks[0].copy(),
        )

    def _pusht_obs_to_entities(self, raw_obs):
        """Lossless read-only slice of official PushTEnv 5D obs -> (6, 9) entities & goal."""
        o = np.asarray(raw_obs, dtype=np.float32)
        x = np.zeros((6, 9), dtype=np.float32)
        # Slot 0: T-block (x, y, theta); Slot 1: agent (x, y); Slots 2..5: 4 arena walls
        x[0, :2] = (o[2:4] - 256.0) / 100.0; x[0, 3:9] = _planar_rot6(o[4])
        x[1, :2] = (o[0:2] - 256.0) / 100.0; x[1, 3:9] = _id_rot6()
        walls = [((256.0, 5.0), 0.0), ((5.0, 256.0), math.pi / 2.0),
                 ((507.0, 256.0), -math.pi / 2.0), ((256.0, 507.0), math.pi)]
        for wi, ((wx, wy), wang) in enumerate(walls):
            x[2 + wi, :2] = [(wx - 256.0) / 100.0, (wy - 256.0) / 100.0]
            x[2 + wi, 3:9] = _planar_rot6(wang)
        role = np.zeros((6, 3), dtype=np.float32)
        role[0] = [1, 0, 0]; role[1] = [0, 1, 0]; role[2:6] = [0, 0, 1]
        geom = np.zeros((6, 6), dtype=np.float32)
        geom[0] = [-0.60, 0.00, -0.15, 0.60, 1.20, 0.15]
        geom[1] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]
        geom[2:6] = [-0.02, -2.505, -0.50, 0.02, 2.505, 0.50]
        parts = np.zeros((6, 2, 6), dtype=np.float32)
        parts[:, 0] = geom
        parts[0, 0] = [-0.60, 0.00, -0.15, 0.60, 0.30, 0.15]
        parts[0, 1] = [-0.15, 0.30, -0.15, 0.15, 1.20, 0.15]
        pmask = np.zeros((6, 2), dtype=np.float32)
        pmask[:, 0] = 1.0; pmask[0, 1] = 1.0
        ctrl = np.zeros((6,), dtype=np.float32); ctrl[1] = 1.0
        gp = np.asarray(self.env.goal_pose, dtype=np.float32)
        g0 = np.zeros(9, dtype=np.float32)
        g0[:2] = (gp[:2] - 256.0) / 100.0; g0[3:9] = _planar_rot6(gp[2])
        goal_blocks = np.zeros((2, 9), dtype=np.float32); goal_blocks[0] = g0
        return dict(
            x=x, role=role, geom=geom, parts=parts, part_mask=pmask,
            ctrl_mask=ctrl, goal_blocks=goal_blocks, n_targets=1, goal=g0,
        )

    def reset(self, domain, seed, frameskip=5):
        if self.domain != domain or self.env is None:
            self._close()
            self.domain = domain
            if domain == 'pusht':
                from diffusion_policy.env.pusht.pusht_env import PushTEnv
                self.env = PushTEnv()
                self.max_steps = 50  # 50 * frameskip(5) = 250 native ticks (LeWM/Fork-JEPA standard!)
            elif domain.startswith('cw_'):
                from causal_world.envs.causalworld import CausalWorld
                from causal_world.task_generators import generate_task
                tname = domain[3:]
                task = generate_task(task_generator_id=tname)
                # Official unnormalized observations + official 9D simultaneous 3-finger end-effector positions!
                self.env = CausalWorld(task=task, enable_visualization=False, normalize_observations=False, normalize_actions=True)
                self.env.set_action_mode('end_effector_positions')
                self.max_steps = 50 if tname in ('pushing', 'picking') else 80
            else:
                raise ValueError(f'Unknown py310 official domain={domain}')
        self.frameskip = int(frameskip)
        self.step_count = 0
        if domain == 'pusht':
            self.env.seed(int(seed))
            o = np.asarray(self.env.reset(), dtype=np.float32)
            ent = self._pusht_obs_to_entities(o)
            act_low = self.env.action_space.low.astype(np.float32)
            act_high = self.env.action_space.high.astype(np.float32)
        else:
            self.env.seed(int(seed))
            o = np.asarray(self.env.reset(), dtype=np.float32)
            ent = self._cw_obs_to_entities(o)
            act_low = self.env.action_space.low.astype(np.float32)
            act_high = self.env.action_space.high.astype(np.float32)
        self._last_obs = o
        self._last_frac = 0.0
        self._last_succ = 0.0
        self._last_rew = 0.0
        # 5 sub-frames history initialized cleanly at t=0 (real official initial state, ZERO fake probe!)
        fact = np.repeat(ent['x'][None], 6, axis=0)
        fa = np.zeros((6, 7), dtype=np.float32)
        return dict(
            obs=o, act_low=act_low, act_high=act_high,
            fact=fact, fa=fa, **ent,
        )

    def _step_official_once(self, norm_action):
        """Execute official action (in normalized [-1, 1]^d) for `frameskip` official ticks."""
        a_n = np.clip(np.asarray(norm_action, dtype=np.float32), -1.0, 1.0)
        if self.domain == 'pusht':
            # Bijective mapping [-1, 1]^2 <-> official [0, 512]^2!
            a_env = (a_n + 1.0) * 0.5 * 512.0
        else:
            # Official CausalWorld normalized 9D simultaneous 3-finger action in [-1, 1]^9!
            a_env = a_n.astype(np.float64)
        frames = []
        tot_r = 0.0
        last_r = 0.0
        last_frac = 0.0
        last_succ = 0.0
        done_native = False
        o = self._last_obs
        for _ in range(self.frameskip):
            o_raw, r, d, inf = self.env.step(a_env)
            o = np.asarray(o_raw, dtype=np.float32)
            tot_r += float(r)
            last_r = float(r)
            if self.domain == 'pusht':
                last_frac = float(r)  # clip(coverage / 0.95, 0, 1)
                last_succ = float(bool(d))  # official coverage > 0.95!
                frames.append(self._pusht_obs_to_entities(o)['x'])
            else:
                last_frac = float(inf.get('fractional_success', 0.0))
                last_succ = float(last_frac > 0.9)
                frames.append(self._cw_obs_to_entities(o)['x'])
            if d:
                done_native = True
        # Ensure exactly 5 frames (matches world-model T=5 interface cleanly even if frameskip != 5)
        while len(frames) < 5:
            frames.append(frames[-1].copy())
        if len(frames) > 5:
            idx = np.linspace(0, len(frames) - 1, 5).round().astype(int)
            frames = [frames[i] for i in idx]
        ent = self._pusht_obs_to_entities(o) if self.domain == 'pusht' else self._cw_obs_to_entities(o)
        # Official PushT step reward is coverage in [0, 1] (last tick); CausalWorld is sum of official step rewards
        off_r = last_r if self.domain == 'pusht' else tot_r
        return o, off_r, done_native, last_frac, last_succ, np.stack(frames, axis=0), ent

    def step(self, norm_action):
        prev_x = (self._pusht_obs_to_entities(self._last_obs)['x'] if self.domain == 'pusht'
                  else self._cw_obs_to_entities(self._last_obs)['x'])
        o, off_r, done_nat, frac, succ, frames5, ent = self._step_official_once(norm_action)
        self._last_obs = o
        self._last_frac = frac
        self._last_succ = succ
        self._last_rew = off_r
        self.step_count += 1
        trunc = (self.step_count >= self.max_steps)
        term = bool(done_nat) if self.domain == 'pusht' else False
        fact = np.concatenate([prev_x[None], frames5], axis=0)
        info = dict(
            official_reward=float(off_r),
            official_frac_success=float(frac),
            official_success=float(succ),
            step_count=int(self.step_count),
            TimeLimit_truncated=bool(trunc and not term),
        )
        return dict(obs=o, fact=fact, frames5=frames5, **ent), float(off_r), term, trunc, info

    def snapshot(self):
        if self.domain == 'pusht':
            e = self.env
            return dict(
                agent_pos=tuple(e.agent.position), agent_vel=tuple(e.agent.velocity),
                block_pos=tuple(e.block.position), block_vel=tuple(e.block.velocity),
                block_ang=float(e.block.angle), block_angv=float(e.block.angular_velocity),
                last_obs=self._last_obs.copy(), step_count=self.step_count,
            )
        st = self.env.get_state()
        self._cw_saved_id = st['pybullet_state']
        rb = self.env._robot
        tk = self.env._task
        return dict(
            cw_state=st,
            ep_len=int(self.env._episode_length),
            last_jp=None if getattr(rb, '_last_applied_joint_positions', None) is None else np.array(rb._last_applied_joint_positions, copy=True),
            last_act=None if getattr(rb, '_last_action', None) is None else np.array(rb._last_action, copy=True),
            prev_obj=None if getattr(tk, '_previous_object_positions', None) is None else dict(tk._previous_object_positions),
            last_obs=self._last_obs.copy(),
            step_count=self.step_count,
        )

    def restore(self, snap):
        if self.domain == 'pusht':
            e = self.env
            e._setup()
            if e.block_cog is not None:
                e.block.center_of_gravity = e.block_cog
            if e.damping is not None:
                e.space.damping = e.damping
            e.agent.position = snap['agent_pos']
            e.agent.velocity = snap['agent_vel']
            # CRITICAL (see pusht_env.py:262): angle MUST be set BEFORE position because CoM != origin!
            e.block.angle = snap['block_ang']
            e.block.position = snap['block_pos']
            e.block.velocity = snap['block_vel']
            e.block.angular_velocity = snap['block_angv']
            e.space.reindex_shapes_for_body(e.agent)
            e.space.reindex_shapes_for_body(e.block)
            self._last_obs = snap['last_obs'].copy()
            self.step_count = int(snap['step_count'])
            return
        self.env.set_state(snap['cw_state'])
        self.env._episode_length = int(snap['ep_len'])
        rb = self.env._robot
        if snap['last_jp'] is not None:
            rb._last_applied_joint_positions = np.array(snap['last_jp'], copy=True)
        if snap['last_act'] is not None:
            rb._last_action = np.array(snap['last_act'], copy=True)
        if snap['prev_obj'] is not None:
            self.env._task._previous_object_positions = dict(snap['prev_obj'])
        self._last_obs = snap['last_obs'].copy()
        self.step_count = int(snap['step_count'])

    def rollout_fork_branches(self, norm_actions_k):
        """Exact deterministic counterfactual fork rollout from current state for K actions `(K, act_dim)`."""
        snap = self.snapshot()
        poses, rews, fracs, succs = [], [], [], []
        for k in range(len(norm_actions_k)):
            self.restore(snap)
            _, off_r, _, frac, succ, frames5, _ = self._step_official_once(norm_actions_k[k])
            poses.append(frames5); rews.append(off_r); fracs.append(frac); succs.append(succ)
        self.restore(snap)
        return (
            np.stack(poses, axis=0),
            np.asarray(rews, dtype=np.float32),
            np.asarray(fracs, dtype=np.float32),
            np.asarray(succs, dtype=np.float32),
        )

    def rollout_action_sequences(self, norm_seqs):
        """Exact Oracle-Physics batch rollout for Fork-JEPA CEM verification: `norm_seqs: (P, H, act_dim)`."""
        snap = self.snapshot()
        p_cnt, h_len = norm_seqs.shape[:2]
        end_poses = np.zeros((p_cnt, 6, 9), dtype=np.float32)
        ret_sum = np.zeros((p_cnt,), dtype=np.float32)
        last_fracs = np.zeros((p_cnt,), dtype=np.float32)
        for pi in range(p_cnt):
            self.restore(snap)
            r_tot = 0.0
            last_x = None
            lf = 0.0
            for t in range(h_len):
                _, off_r, d_nat, frac, _, frames5, _ = self._step_official_once(norm_seqs[pi, t])
                r_tot += off_r
                last_x = frames5[-1]
                lf = frac
                if d_nat and self.domain == 'pusht':
                    # PushT success achieved early!
                    r_tot += (h_len - 1 - t) * off_r
                    break
            end_poses[pi] = last_x
            ret_sum[pi] = r_tot
            last_fracs[pi] = lf
        self.restore(snap)
        return end_poses, ret_sum, last_fracs


def _read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        c = stream.read(rem)
        if not c:
            return None
        chunks.append(c)
        rem -= len(c)
    return b''.join(chunks)


def _to_plain(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_plain(v) for v in obj)
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310Instance()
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
        elif cmd == 'fork':
            res = inst.rollout_fork_branches(np.asarray(msg[1], dtype=np.float32))
        elif cmd == 'rollout_seqs':
            res = inst.rollout_action_sequences(np.asarray(msg[1], dtype=np.float32))
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
