"""Stage 65m Py3.10 Worker: Wide-Physics Overrides + Official CausalWorld Experts (`PPO2` & `GraspingPolicy`).

Strictly isolated under `whatif/stage65m_seven/` (zero edits to Stage 54–65l workers).
Supports:
  1. All Stage 65g wide-physics overrides & readback on CausalWorld (mass, proportional inertia, block & floor friction)
     and PushT (mass, proportional moment * moment_ratio, block & agent friction), preserved across `restore()`.
  2. In-place physics swap at a restored snapshot (`set_physics_override` without `reset`) for Task 1's
     Exact Same-Root Kinematics-Matched Physics-Twin Counterfactual evaluation!
  3. Authentic official CausalWorld expert execution (ZERO custom heuristics pretending to be official!):
       - `cw_official_grasp_step`: runs official `causal_world.actors.grasping_policy.GraspingPolicy` directly at
         native `skip_frame=10, action_mode='end_effector_positions'` using official normalized observation bounds!
       - `cw_official_ppo2_ee_plan`: runs official `causal_world/assets/baseline_actors/{pushing,picking,stacking2}_ppo_curr1.zip`
         in a dedicated native `skip_frame=3, action_mode='joint_positions'` CausalWorld instance initialized from the
         EXACT same seed, goal intervention, AND episode physics override, extracting the authentic 25 Hz (`10`-tick)
         fingertip trajectory (`end_effector_positions`) to replay inside the project's `skip_frame=10, end_effector_positions`
         environment!
  4. Optional extended episode length (`max_episode_length`) for official `GraspingPolicy` episodes so its 7-phase
     pick-lift-transport-place state machine reaches full task completion on `cw_picking` and `cw_stacking2`.
"""
import io
import os
import pickle
import struct
import sys
import warnings
import zipfile

import numpy as np

warnings.filterwarnings('ignore')

from whatif.stage54.official_py310_worker_s54 import _read_exact, _to_plain
from whatif.stage57.official_py310_worker_s57 import N_SLOTS_S57, pack_py310_pure_graph_nodes
from whatif.stage62.official_py310_worker_s62 import attach_pusht_agent_block_contact_hook
from whatif.stage65g.py310_phys_worker_s65g import OfficialPy310PhysInstanceS65G

_CW_EE_LOW_M = np.array([-0.5, -0.5, 0.0] * 3, dtype=np.float64)
_CW_EE_HIGH_M = np.array([0.5, 0.5, 0.5] * 3, dtype=np.float64)

_PPO2_CACHE = {}


def _load_official_cw_ppo2_actor(task_name: str):
    """Load verbatim official CausalWorld Stable-Baselines2 PPO2 MLP weights (`[256, 256]`, `tanh`) from package assets."""
    if task_name in _PPO2_CACHE:
        return _PPO2_CACHE[task_name]
    import causal_world
    cw_root = os.path.dirname(os.path.realpath(causal_world.__file__))
    zmap = {
        'pushing': 'pushing_ppo_curr1.zip',
        'picking': 'picking_ppo_curr1.zip',
        'stacking2': 'stacking2_ppo_curr1.zip',
    }
    if task_name not in zmap:
        raise ValueError(f'No official PPO2 actor for task_name={task_name}')
    zpath = os.path.join(cw_root, 'assets', 'baseline_actors', zmap[task_name])
    if not os.path.isfile(zpath):
        raise FileNotFoundError(f'Missing official CausalWorld PPO2 asset: {zpath}')
    with zipfile.ZipFile(zpath) as zf:
        params = np.load(io.BytesIO(zf.read('parameters')))
        w0 = np.asarray(params['model/shared_fc0/w:0'], dtype=np.float64)
        b0 = np.asarray(params['model/shared_fc0/b:0'], dtype=np.float64)
        w1 = np.asarray(params['model/shared_fc1/w:0'], dtype=np.float64)
        b1 = np.asarray(params['model/shared_fc1/b:0'], dtype=np.float64)
        wp = np.asarray(params['model/pi/w:0'], dtype=np.float64)
        bp = np.asarray(params['model/pi/b:0'], dtype=np.float64)

    def _act(obs_norm):
        h = np.tanh(np.asarray(obs_norm, dtype=np.float64) @ w0 + b0)
        h = np.tanh(h @ w1 + b1)
        return np.clip(h @ wp + bp, -1.0, 1.0)

    _PPO2_CACHE[task_name] = _act
    return _act


def _norm_cw_ee_m(ee_m: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * (np.asarray(ee_m, dtype=np.float64) - _CW_EE_LOW_M) / (_CW_EE_HIGH_M - _CW_EE_LOW_M) - 1.0, -1.0, 1.0).astype(np.float32)


class OfficialPy310InstanceS65M(OfficialPy310PhysInstanceS65G):
    """Stage 65m Py3.10 simulator worker with authentic official CausalWorld experts & extended-horizon support."""

    def __init__(self):
        super().__init__()
        self._cw_max_ep_override = None
        self._cw_grasp_policy = None
        self._cw_last_goal_intervention = None
        self._cw_obs_norm_low = None
        self._cw_obs_norm_high = None
        self._ppo2_src_envs = {}
        self._pusht_seed = None
        self._pusht_replay_blocks = []
        self._pusht_init_override = None

    def reset(self, domain, seed, frameskip=5):
        res = super().reset(domain, seed, frameskip=frameskip)
        if domain == 'pusht':
            self._pusht_seed = int(seed)
            self._pusht_replay_blocks = []
            self._pusht_init_override = None
        return res

    def set_physics_override(self, friction_scale=1.0, mass_scale=1.0, moment_ratio=1.0, pusht_friction=0.0):
        rb = super().set_physics_override(friction_scale, mass_scale, moment_ratio, pusht_friction)
        if self.domain == 'pusht' and len(self._pusht_replay_blocks) == 0:
            self._pusht_init_override = (float(mass_scale), float(friction_scale), float(moment_ratio), float(pusht_friction))
        return rb

    def step(self, a_block):
        res = super().step(a_block)
        if self.domain == 'pusht':
            self._pusht_replay_blocks.append(np.asarray(a_block, dtype=np.float32).copy())
        return res

    def readback_live_sim_state(self):
        """Read live underlying simulator state directly from PyBullet / Pymunk (NEVER cached `_last_ent`)."""
        if self.domain == 'pusht':
            e = self.env
            return np.array([
                float(e.agent.position.x), float(e.agent.position.y),
                float(e.agent.velocity.x), float(e.agent.velocity.y),
                float(e.block.position.x), float(e.block.position.y),
                float(e.block.velocity.x), float(e.block.velocity.y),
                float(e.block.angle), float(e.block.angular_velocity),
                float(e.n_contact_points), float(e.space.current_time_step),
            ], dtype=np.float64)
        if self.domain is not None and self.domain.startswith('cw_'):
            import pybullet as p
            cid = self.env._pybullet_client_full_id
            vals = []
            for o in self.env._stage._rigid_objects.values():
                bid = int(o._block_ids[0])
                pos, orn = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
                lin, ang = p.getBaseVelocity(bid, physicsClientId=cid)
                vals.extend(pos)
                vals.extend(orn)
                vals.extend(lin)
                vals.extend(ang)
            rs = self.env._robot.get_latest_full_state()
            vals.extend(np.asarray(rs['positions'], dtype=np.float64).tolist())
            vals.extend(np.asarray(rs['velocities'], dtype=np.float64).tolist())
            vals.extend(np.asarray(rs['end_effector_positions'], dtype=np.float64).tolist())
            return np.asarray(vals, dtype=np.float64)
        raise ValueError(f'Unsupported live readback domain={self.domain}')

    def _close(self):
        for e in self._ppo2_src_envs.values():
            try:
                e.close()
            except Exception:
                pass
        self._ppo2_src_envs = {}
        self._cw_grasp_policy = None
        super()._close()

    def reset_s65m(self, domain, seed, frameskip=5, max_episode_length=None):
        """Reset with optional `max_episode_length` override on CausalWorld (e.g. for official GraspingPolicy)."""
        want_max = None if max_episode_length is None else int(max_episode_length)
        if domain.startswith('cw_') and (self.domain != domain or self.env is None or self._cw_max_ep_override != want_max):
            # Recreate CW env cleanly when max_episode_length changes
            super()._close()
            self.domain = domain
            self._cw_max_ep_override = want_max
            from causal_world.envs.causalworld import CausalWorld
            from causal_world.task_generators import generate_task
            tname = domain[3:]
            task = generate_task(task_generator_id=tname)
            kw = dict(
                task=task, skip_frame=10, enable_visualization=False,
                normalize_observations=False, normalize_actions=True,
            )
            if want_max is not None:
                kw['max_episode_length'] = want_max
            self.env = CausalWorld(**kw)
            self.env.set_action_mode('end_effector_positions')
            self._native_max_steps = int(self.env._max_episode_length)
            sp = self.env.observation_space
            self._cw_obs_norm_low = np.asarray(sp.low, dtype=np.float64)
            self._cw_obs_norm_high = np.asarray(sp.high, dtype=np.float64)
        elif not domain.startswith('cw_'):
            self._cw_max_ep_override = None
            return self.reset(domain, seed, frameskip=frameskip)

        # Standard reset + goal intervention (preserving exact goal_intervention dict for PPO2 replay alignment!)
        self._active_override = None
        self._cw_grasp_policy = None
        self.frameskip = int(frameskip)
        self.max_steps = max(1, self._native_max_steps // self.frameskip)
        self.step_count = 0
        self.env.seed(int(seed))
        np.random.seed(int(seed) % (2**31 - 1))
        _ = self.env.reset()
        g_int = self.env.sample_new_goal()
        self._cw_last_goal_intervention = g_int
        self.env.do_intervention(g_int)
        o = np.asarray(self.env._task.filter_structured_observations(), dtype=np.float32)
        ent = pack_py310_pure_graph_nodes(domain, o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        self._capture_orig_phys()
        return dict(obs=o, **ent)

    def _normalize_cw_obs_for_official_actor(self, obs_raw: np.ndarray) -> np.ndarray:
        """Exact upstream CausalWorld observation normalization `2 * (o - low) / (high - low) - 1`."""
        lo = self._cw_obs_norm_low
        hi = self._cw_obs_norm_high
        span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
        return (2.0 * (np.asarray(obs_raw, dtype=np.float64) - lo) / span - 1.0).astype(np.float64)

    def init_cw_official_grasping(self):
        """Instantiate official `causal_world.actors.grasping_policy.GraspingPolicy` for current CW domain."""
        assert self.domain is not None and self.domain.startswith('cw_')
        from causal_world.actors.grasping_policy import GraspingPolicy
        order = [0, 1] if self.domain == 'cw_stacking2' else [0]
        self._cw_grasp_policy = GraspingPolicy(tool_blocks_order=order)
        return True

    def snapshot(self):
        if self.domain == 'pusht':
            # Deterministic replay snapshot preserves 100% bit-exact C-level cpSpace including ALL contact solver caches!
            return dict(
                pusht_exact_replay=True,
                seed=int(self._pusht_seed),
                frameskip=int(self.frameskip),
                init_override=self._pusht_init_override,
                active_override=self._active_override,
                replay_blocks=[b.copy() for b in self._pusht_replay_blocks],
            )
        snap = super().snapshot()
        if self._cw_grasp_policy is not None:
            gp = self._cw_grasp_policy
            gp_state = dict(
                program_counter=int(gp._program_counter),
                phase=int(gp._phase),
                t=float(gp._t),
                current_target_x=(None if gp.current_target_x is None else float(gp.current_target_x)),
                current_target_y=(None if gp.current_target_y is None else float(gp.current_target_y)),
            )
            return dict(base_snap=snap, cw_grasp_state=gp_state)
        return snap

    def restore(self, snap):
        if isinstance(snap, dict) and snap.get('pusht_exact_replay'):
            # Re-run exact deterministic PushT trajectory from `(seed, init_override)` to restore bit-exact cpSpace
            # including Chipmunk arbiter contact caches, impulses, and `current_time_step`!
            super().reset('pusht', int(snap['seed']), frameskip=int(snap['frameskip']))
            self._pusht_seed = int(snap['seed'])
            self._pusht_replay_blocks = []
            self._pusht_init_override = snap['init_override']
            if snap['init_override'] is not None:
                ms, fs, mr, pf = snap['init_override']
                super().set_physics_override(fs, ms, mr, pf)
            for blk in snap['replay_blocks']:
                super().step(blk)
                self._pusht_replay_blocks.append(blk.copy())
            if snap['active_override'] is not None and snap['active_override'] != snap['init_override']:
                ms, fs, mr, pf = snap['active_override']
                super().set_physics_override(fs, ms, mr, pf)
            return
        if isinstance(snap, dict) and 'base_snap' in snap and 'cw_grasp_state' in snap:
            super().restore(snap['base_snap'])
            if self._cw_grasp_policy is not None and snap['cw_grasp_state'] is not None:
                gs = snap['cw_grasp_state']
                self._cw_grasp_policy._program_counter = int(gs['program_counter'])
                self._cw_grasp_policy._phase = int(gs['phase'])
                self._cw_grasp_policy._t = float(gs['t'])
                self._cw_grasp_policy.current_target_x = gs['current_target_x']
                self._cw_grasp_policy.current_target_y = gs['current_target_y']
            return
        super().restore(snap)

    def cw_official_grasping_block(self, noise_std: float = 0.0, rng_seed: int = 0):
        """Step the simulator for one 5-substep macro-block using official `GraspingPolicy` closed-loop at 25 Hz!

        Returns `(a_blk (5, 9), step_res)` so every single substep inside the block queries `GraspingPolicy.act(obs_norm)`
        directly on the live normalized observation (100% authentic closed-loop official actor execution!).
        """
        assert self.domain is not None and self.domain.startswith('cw_')
        if self._cw_grasp_policy is None:
            self.init_cw_official_grasping()
        rng = np.random.default_rng(int(rng_seed)) if float(noise_std) > 0.0 else None

        a_blk = np.zeros((self.frameskip, 9), dtype=np.float32)
        tot_r, last_frac, last_succ, sub_any_succ = 0.0, 0.0, 0.0, 0.0
        done_native = False
        exec_len = 0
        o = self._last_obs
        ent = None
        sub_xs = []
        from whatif.stage62.official_py310_worker_s62 import _query_py310_gt_contact_s62
        gt_c = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)

        for si in range(self.frameskip):
            obs_norm = self._normalize_cw_obs_for_official_actor(o)
            a_n = np.asarray(self._cw_grasp_policy.act(obs_norm), dtype=np.float32)
            if rng is not None:
                a_n = a_n + rng.normal(0.0, float(noise_std), size=a_n.shape).astype(np.float32)
            a_n = np.clip(a_n, -1.0, 1.0).astype(np.float32)
            a_blk[si] = a_n

            o_raw, r, d, inf = self.env.step(a_n.astype(np.float64))
            exec_len += 1
            o = np.asarray(o_raw, dtype=np.float32)
            tot_r += float(r)
            last_frac = float(inf.get('fractional_success', 0.0))
            last_succ = float(last_frac > 0.9)
            sub_any_succ = max(sub_any_succ, last_succ)
            ent = pack_py310_pure_graph_nodes(self.domain, o, env=self.env)
            sub_xs.append(ent['x'].copy())
            gt_c = np.maximum(gt_c, _query_py310_gt_contact_s62(self.domain, self.env))
            if d:
                done_native = True
                break

        if ent is None:
            ent = pack_py310_pure_graph_nodes(self.domain, o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        self.step_count += 1
        trunc = (self.step_count >= self.max_steps) or (exec_len < self.frameskip)
        term = False
        info = dict(
            official_reward=float(tot_r),
            official_frac_success=float(last_frac),
            official_success=float(last_succ),
            official_substep_any_success=float(sub_any_succ),
            exec_len=int(exec_len),
            valid_step=float(exec_len == self.frameskip),
            substep_xs=np.stack(sub_xs, axis=0) if sub_xs else ent['x'][None],
            gt_contact=gt_c,
            step_count=int(self.step_count),
            TimeLimit_truncated=bool(trunc and not term),
        )
        return a_blk, (dict(obs=o, **ent), float(tot_r), term, trunc, info)

    def generate_cw_official_ppo2_ee_plan(self, seed: int, phys_override: tuple):
        """Generate 25 Hz (`skip_frame=10`) `end_effector_positions` action plan from official CausalWorld `PPO2`.

        Runs the official `*_ppo_curr1.zip` actor natively at `skip_frame=3, action_mode='joint_positions'`
        under the EXACT same `(seed, goal_intervention, phys_override)` and samples the achieved fingertip
        positions every 10 PyBullet ticks (25 Hz) so the plan replays directly in `end_effector_positions` mode!
        """
        assert self.domain is not None and self.domain.startswith('cw_')
        tname = self.domain[3:]
        act_fn = _load_official_cw_ppo2_actor(tname)
        if tname not in self._ppo2_src_envs:
            from causal_world.envs.causalworld import CausalWorld
            from causal_world.task_generators import generate_task
            self._ppo2_src_envs[tname] = CausalWorld(
                task=generate_task(task_generator_id=tname),
                enable_visualization=False, skip_frame=3,
                action_mode='joint_positions',
                normalize_observations=True, normalize_actions=True,
            )
        env_src = self._ppo2_src_envs[tname]
        env_src.seed(int(seed))
        np.random.seed(int(seed) % (2**31 - 1))
        _ = env_src.reset()
        if self._cw_last_goal_intervention is not None:
            env_src.do_intervention(self._cw_last_goal_intervention)

        # Apply exact same episode physics override to the native PPO2 source env!
        ms, fs = float(phys_override[0]), float(phys_override[1])
        import pybullet as p
        from causal_world.configs.world_constants import WorldConstants
        cid = env_src._pybullet_client_full_id
        for o in env_src._stage._rigid_objects.values():
            bid = int(o._block_ids[0])
            info = p.getDynamicsInfo(bid, -1, physicsClientId=cid)
            p.changeDynamics(
                bid, -1,
                mass=float(info[0] * ms),
                localInertiaDiagonal=[float(v * ms) for v in info[2]],
                lateralFriction=float(info[1] * fs),
                physicsClientId=cid,
            )
        fl_info = p.getDynamicsInfo(int(WorldConstants.FLOOR_ID), -1, physicsClientId=cid)
        p.changeDynamics(int(WorldConstants.FLOOR_ID), -1, lateralFriction=float(fl_info[1] * fs), physicsClientId=cid)

        obs = env_src._task.filter_structured_observations()
        ee_traj = []
        n_ticks = 0
        src_max_frac = 0.0
        for _ in range(int(env_src._max_episode_length)):
            a_jp = act_fn(obs)
            obs, _, d, inf = env_src.step(a_jp)
            n_ticks += 3
            src_max_frac = max(src_max_frac, float(inf.get('fractional_success', 0.0)))
            ee_m = env_src._robot.get_latest_full_state()['end_effector_positions']
            ee_traj.append((n_ticks, ee_m.copy()))
            if d:
                break

        max_tgt_steps = int(self._native_max_steps)
        ee_cmds = np.zeros((max_tgt_steps, 9), dtype=np.float32)
        idx = 0
        for st in range(max_tgt_steps):
            target_tick = (st + 1) * 10
            while idx + 1 < len(ee_traj) and ee_traj[idx][0] < target_tick:
                idx += 1
            ee_cmds[st] = _norm_cw_ee_m(ee_traj[idx][1])
        return dict(ee_cmds=ee_cmds, src_max_frac=float(src_max_frac))


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS65M()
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
        elif cmd == 'reset_s65m':
            res = inst.reset_s65m(msg[1], msg[2], msg[3], msg[4])
        elif cmd == 'step':
            res = inst.step(np.asarray(msg[1], dtype=np.float32))
        elif cmd == 'fork_traj':
            res = inst.rollout_fork_trajectories(np.asarray(msg[1], dtype=np.float32))
        elif cmd == 'snapshot':
            res = inst.snapshot()
        elif cmd == 'restore':
            inst.restore(msg[1])
            res = True
        elif cmd == 'set_physics_override':
            res = inst.set_physics_override(float(msg[1]), float(msg[2]), float(msg[3]), float(msg[4]))
        elif cmd == 'readback_physics':
            res = inst.readback_physics()
        elif cmd == 'readback_live_sim_state':
            res = inst.readback_live_sim_state()
        elif cmd == 'init_cw_official_grasping':
            res = inst.init_cw_official_grasping()
        elif cmd == 'cw_official_grasping_block':
            res = inst.cw_official_grasping_block(float(msg[1]), int(msg[2]))
        elif cmd == 'generate_cw_official_ppo2_ee_plan':
            res = inst.generate_cw_official_ppo2_ee_plan(int(msg[1]), tuple(msg[2]))
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
