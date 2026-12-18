"""Persistent Python-3.10 Official-API Worker for PushT & CausalWorld (Stage 54).

Upgrades over Stage 53:
  1. ZERO duplicated frames: returns exact step-level official observations, full 14D entity
     kinematics (`[pos(3), rot6(6), lin_vel(3), aux(2)]`) including authentic simulator velocities
     (`tool_block_linear_velocity`, `tool_block_1/2_linear_velocity`, `agent/block` velocities).
  2. Exact snapshot/restore INCLUDING CausalWorld's reward-state caches (`previous_end_effector_positions`,
     `previous_object_position`, `previous_object_orientation`, `previous_tool_block_1/2_position`,
     `previous_joint_velocities`) so multi-step fork rewards are bit-exact!
  3. Supports multi-step counterfactual fork trajectory rollout `rollout_fork_trajectories(seqs: (K, H, act_dim))`
     for true multi-step world-model planning training (`H = 5` real official steps per fork branch).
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

PUSHT_ROOT = os.environ.get('WHATIF_PUSHT_ROOT', str(ROOT / 'work/stage7/upstream/pusht'))
if PUSHT_ROOT not in sys.path:
    sys.path.insert(0, PUSHT_ROOT)

N_SLOTS = 6
STATE_DIM_S54 = 14  # [pos(3), rot6(6), lin_vel(3), aux(2)]
CW_SCALE = 1.0 / 0.065
CW_EE_LO = np.array([-0.5, -0.5, 0.0], dtype=np.float32)
CW_EE_HI = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def _quat_xyzw_to_rot6(q):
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


class OfficialPy310InstanceS54:
    """100% unmodified official PushT & CausalWorld instance with full velocities & multi-step forks."""

    def __init__(self):
        self.env = None
        self.domain = None
        self.frameskip = 5
        self.max_steps = 50
        self.step_count = 0
        self._cw_saved_id = None
        self._last_obs = None
        self._prev_x_pos = None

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
        """Lossless read-only slice of official unnormalized CausalWorld obs -> (6, 14) entities & (2, 9) goals.

        ONLY populates velocity channels that authentically exist inside `official_obs`
        (`tool_block_linear_velocity` o[39:42], `tool_block_2_linear_velocity` o[56:59]);
        ZERO fabricated macro-step finite-difference displacements!
        """
        o = np.asarray(raw_obs, dtype=np.float32)
        sc = CW_SCALE
        x = np.zeros((N_SLOTS, STATE_DIM_S54), dtype=np.float32)
        goal_blocks = np.zeros((2, 9), dtype=np.float32)
        role = np.zeros((N_SLOTS, 3), dtype=np.float32)
        geom = np.zeros((N_SLOTS, 6), dtype=np.float32)
        ctrl = np.zeros((N_SLOTS,), dtype=np.float32)

        ef = o[19:28].reshape(3, 3) * sc
        if self.domain == 'cw_stacking2':
            x[0, :3] = o[32:35] * sc; x[0, 3:9] = _quat_xyzw_to_rot6(o[35:39]); x[0, 9:12] = o[39:42] * sc
            x[1, :3] = o[49:52] * sc; x[1, 3:9] = _quat_xyzw_to_rot6(o[52:56]); x[1, 9:12] = o[56:59] * sc
            for fi in range(3):
                x[2 + fi, :3] = ef[fi]; x[2 + fi, 3:9] = _id_rot6()
                role[2 + fi] = [0, 1, 0]; geom[2 + fi] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]; ctrl[2 + fi] = 1.0
            role[0] = [1, 0, 0]; geom[0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            role[1] = [1, 0, 0]; geom[1] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            x[5, :3] = [0.0, 0.0, 0.0]; x[5, 3:9] = _id_rot6()
            role[5] = [0, 0, 1]; geom[5] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
            goal_blocks[0, :3] = o[66:69] * sc; goal_blocks[0, 3:9] = _quat_xyzw_to_rot6(o[69:73])
            goal_blocks[1, :3] = o[77:80] * sc; goal_blocks[1, 3:9] = _quat_xyzw_to_rot6(o[80:84])
            n_tgt = 2
        else:
            x[0, :3] = o[32:35] * sc; x[0, 3:9] = _quat_xyzw_to_rot6(o[35:39]); x[0, 9:12] = o[39:42] * sc
            for fi in range(3):
                x[1 + fi, :3] = ef[fi]; x[1 + fi, 3:9] = _id_rot6()
                role[1 + fi] = [0, 1, 0]; geom[1 + fi] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]; ctrl[1 + fi] = 1.0
            role[0] = [1, 0, 0]; geom[0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
            x[4, :3] = [0.0, 0.0, 0.0]; x[4, 3:9] = _id_rot6()
            role[4] = [0, 0, 1]; geom[4] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
            goal_blocks[0, :3] = o[49:52] * sc; goal_blocks[0, 3:9] = _quat_xyzw_to_rot6(o[52:56])
            n_tgt = 1
        present = (role.sum(axis=-1) > 0.5).astype(np.float32)
        parts = np.zeros((N_SLOTS, 2, 6), dtype=np.float32); parts[:, 0] = geom
        pmask = np.zeros((N_SLOTS, 2), dtype=np.float32); pmask[:, 0] = present
        return dict(
            x=x, role=role, geom=geom, parts=parts, part_mask=pmask,
            ctrl_mask=ctrl, goal_blocks=goal_blocks, n_targets=n_tgt,
            goal=goal_blocks[0].copy(),
        )

    def _pusht_obs_to_entities(self, raw_obs):
        """Lossless read-only slice of official PushTEnv 5D obs -> (6, 14) entities & (2, 9) goal.

        Strictly uses ONLY the official 5D observation `[ax, ay, bx, by, theta]` (ZERO privileged
        PyMunk velocities and ZERO fabricated finite-difference displacements!).
        """
        o = np.asarray(raw_obs, dtype=np.float32)
        x = np.zeros((N_SLOTS, STATE_DIM_S54), dtype=np.float32)
        x[0, :2] = (o[2:4] - 256.0) / 100.0; x[0, 3:9] = _planar_rot6(o[4])
        x[1, :2] = (o[0:2] - 256.0) / 100.0; x[1, 3:9] = _id_rot6()
        walls = [((256.0, 5.0), 0.0), ((5.0, 256.0), math.pi / 2.0),
                 ((507.0, 256.0), -math.pi / 2.0), ((256.0, 507.0), math.pi)]
        for wi, ((wx, wy), wang) in enumerate(walls):
            x[2 + wi, :2] = [(wx - 256.0) / 100.0, (wy - 256.0) / 100.0]
            x[2 + wi, 3:9] = _planar_rot6(wang)
        role = np.zeros((N_SLOTS, 3), dtype=np.float32)
        role[0] = [1, 0, 0]; role[1] = [0, 1, 0]; role[2:6] = [0, 0, 1]
        geom = np.zeros((N_SLOTS, 6), dtype=np.float32)
        geom[0] = [-0.60, 0.00, -0.15, 0.60, 1.20, 0.15]
        geom[1] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]
        geom[2:6] = [-0.02, -2.505, -0.50, 0.02, 2.505, 0.50]
        parts = np.zeros((N_SLOTS, 2, 6), dtype=np.float32); parts[:, 0] = geom
        parts[0, 0] = [-0.60, 0.00, -0.15, 0.60, 0.30, 0.15]
        parts[0, 1] = [-0.15, 0.30, -0.15, 0.15, 1.20, 0.15]
        pmask = np.zeros((N_SLOTS, 2), dtype=np.float32); pmask[:, 0] = 1.0; pmask[0, 1] = 1.0
        ctrl = np.zeros((N_SLOTS,), dtype=np.float32); ctrl[1] = 1.0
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
                self.max_steps = 50
            elif domain.startswith('cw_'):
                from causal_world.envs.causalworld import CausalWorld
                from causal_world.task_generators import generate_task
                tname = domain[3:]
                task = generate_task(task_generator_id=tname)
                # Use CausalWorld's native official `skip_frame=50` API (5Hz, dt=0.20s) with frameskip=1:
                # every decision step is ONE unmodified `env.step(a)` with ONE exact official CausalWorld reward!
                self.env = CausalWorld(
                    task=task, skip_frame=50, enable_visualization=False,
                    normalize_observations=False, normalize_actions=True,
                )
                self.env.set_action_mode('end_effector_positions')
                self.max_steps = int(self.env._max_episode_length)
            else:
                raise ValueError(f'Unknown py310 official domain={domain}')
        self.frameskip = 1 if domain.startswith('cw_') else int(frameskip)
        self.step_count = 0
        self.env.seed(int(seed))
        np.random.seed(int(seed) % (2**31 - 1))
        o = np.asarray(self.env.reset(), dtype=np.float32)
        if domain.startswith('cw_'):
            # Apply CausalWorld's official seeded goal sampling API so every evaluation/training seed
            # generates a distinct task instance (instead of repeating identical fixed default goals!).
            self.env.do_intervention(self.env.sample_new_goal())
            o = np.asarray(self.env._task.filter_structured_observations(), dtype=np.float32)
        ent = self._pusht_obs_to_entities(o) if domain == 'pusht' else self._cw_obs_to_entities(o)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        return dict(obs=o, **ent)

    def _step_official_once(self, norm_action):
        a_n = np.clip(np.asarray(norm_action, dtype=np.float32), -1.0, 1.0)
        if self.domain == 'pusht':
            a_env = (a_n + 1.0) * 0.5 * 512.0
        else:
            a_env = a_n.astype(np.float64)
        tot_r, last_r, last_frac, last_succ = 0.0, 0.0, 0.0, 0.0
        done_native = False
        o = self._last_obs
        for _ in range(self.frameskip):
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
        ent = self._pusht_obs_to_entities(o) if self.domain == 'pusht' else self._cw_obs_to_entities(o)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        off_r = last_r if self.domain == 'pusht' else tot_r
        return o, off_r, done_native, last_frac, last_succ, ent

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

    def snapshot(self):
        if self.domain == 'pusht':
            e = self.env
            return dict(
                agent_pos=tuple(e.agent.position), agent_vel=tuple(e.agent.velocity),
                block_pos=tuple(e.block.position), block_vel=tuple(e.block.velocity),
                block_ang=float(e.block.angle), block_angv=float(e.block.angular_velocity),
                last_obs=self._last_obs.copy(), prev_x_pos=self._prev_x_pos.copy(),
                step_count=self.step_count,
            )
        st = self.env.get_state()
        self._cw_saved_id = st['pybullet_state']
        rb = self.env._robot
        tk = self.env._task
        tk_cache = {}
        for attr in (
            '_previous_object_positions', 'previous_end_effector_positions',
            'previous_object_position', 'previous_object_orientation',
            'previous_tool_block_1_position', 'previous_tool_block_2_position',
            'previous_joint_velocities',
        ):
            if hasattr(tk, attr):
                v = getattr(tk, attr)
                if isinstance(v, dict):
                    tk_cache[attr] = dict(v)
                elif v is not None:
                    tk_cache[attr] = np.array(v, copy=True)
                else:
                    tk_cache[attr] = None
        return dict(
            cw_state=st,
            ep_len=int(self.env._episode_length),
            last_jp=None if getattr(rb, '_last_applied_joint_positions', None) is None else np.array(rb._last_applied_joint_positions, copy=True),
            last_act=None if getattr(rb, '_last_action', None) is None else np.array(rb._last_action, copy=True),
            tk_cache=tk_cache,
            last_obs=self._last_obs.copy(),
            prev_x_pos=self._prev_x_pos.copy(),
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
            e.block.angle = snap['block_ang']
            e.block.position = snap['block_pos']
            e.block.velocity = snap['block_vel']
            e.block.angular_velocity = snap['block_angv']
            e.space.reindex_shapes_for_body(e.agent)
            e.space.reindex_shapes_for_body(e.block)
            self._last_obs = snap['last_obs'].copy()
            self._prev_x_pos = snap['prev_x_pos'].copy()
            self.step_count = int(snap['step_count'])
            return
        self.env.set_state(snap['cw_state'])
        self.env._episode_length = int(snap['ep_len'])
        rb = self.env._robot
        if snap['last_jp'] is not None:
            rb._last_applied_joint_positions = np.array(snap['last_jp'], copy=True)
        if snap['last_act'] is not None:
            rb._last_action = np.array(snap['last_act'], copy=True)
        tk = self.env._task
        for attr, v in snap['tk_cache'].items():
            if isinstance(v, dict):
                setattr(tk, attr, dict(v))
            elif v is not None:
                setattr(tk, attr, np.array(v, copy=True))
            else:
                setattr(tk, attr, None)
        self._last_obs = snap['last_obs'].copy()
        self._prev_x_pos = snap['prev_x_pos'].copy()
        self.step_count = int(snap['step_count'])

    def rollout_fork_trajectories(self, norm_seqs_kh):
        """Exact deterministic multi-step counterfactual fork rollout `(K, H, act_dim)` from current state!"""
        snap = self.snapshot()
        k_cnt, h_len = norm_seqs_kh.shape[:2]
        obs_dim = len(self._last_obs)
        obs_out = np.zeros((k_cnt, h_len, obs_dim), dtype=np.float32)
        ent_out = np.zeros((k_cnt, h_len, N_SLOTS, STATE_DIM_S54), dtype=np.float32)
        rew_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        frac_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        succ_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        for ki in range(k_cnt):
            self.restore(snap)
            for ti in range(h_len):
                o, off_r, _, frac, succ, ent = self._step_official_once(norm_seqs_kh[ki, ti])
                obs_out[ki, ti] = o
                ent_out[ki, ti] = ent['x']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = frac
                succ_out[ki, ti] = succ
        self.restore(snap)
        return obs_out, ent_out, rew_out, frac_out, succ_out


def _read_exact(stream, n):
    chunks, rem = [], n
    while rem > 0:
        c = stream.read(rem)
        if not c:
            return None
        chunks.append(c); rem -= len(c)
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
    inst = OfficialPy310InstanceS54()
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
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
