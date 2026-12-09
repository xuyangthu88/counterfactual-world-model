"""Persistent real-simulator worker running under /tmp/whatif-push-venv/bin/python.

Supports ALL 9 exact benchmarks across 3 physics engines (PyBullet, CausalWorld, PyMunk)
with a single unified observation, action (N=6, A=7), and universal goal-progress +
collateral-isolation reward interface.

Protocol over binary length-prefixed pickle frames on stdin/stdout:
  - ('reset', domain, split, seed) -> obs_dict
  - ('step', action_np_6x7) -> (obs_dict, reward, done, info)
  - ('quit',) -> exits cleanly
"""
import math
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.benchmarks.collect import _Stacking2Sim, PROTOCOL as B_PROTO
from whatif.effects.collect import PUSH_WINDOWS, ROOT
from whatif.mechanism.collect import cophy_api
from whatif.mechanism.native import A, D, N, Simulator, menu, pose, roles
from whatif.suite6.collect import _PickAndPlaceSim, PROTOCOL as S6_PROTO
from whatif.suite9.collect import _MultiPush2DSim, _PickingSim, _multipush_actions

PUSHT_WALL_ANGLES = (0.0, math.pi / 2.0, -math.pi / 2.0, math.pi)


def _planar_rot6(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c, s, 0.0, -s, c, 0.0], dtype=np.float32)


def domain_geometry(domain, role_np):
    """Pure-NumPy mirror of whatif.geometry.data.domain_geometry (no torch import)."""
    b, n = role_np.shape[:2]
    present = role_np.sum(axis=-1) > 0.5
    geom = np.zeros((b, n, 6), dtype=np.float32)
    if domain == 'cophy':
        geom[present] = np.array([-0.5, -0.5, -0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    elif domain == 'ballscf':
        geom[present] = np.array([-0.25, -0.25, -0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    elif domain == 'causalworld':
        geom[:, 0] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
        geom[:, 1:4] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]
        geom[:, 4] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
    elif domain == 'stacking2':
        geom[:, 0:2] = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
        geom[:, 2:5] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]
        geom[:, 5] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
    elif domain == 'pusht':
        geom[:, 0] = [-0.60, 0.00, -0.15, 0.60, 1.20, 0.15]
        geom[:, 1] = [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15]
        geom[:, 2:6] = [-0.02, -2.505, -0.50, 0.02, 2.505, 0.50]
    geom[~present] = 0.0
    return geom


def domain_multiconvex(domain, role_np, geom_np):
    """Pure-NumPy mirror of whatif.multiconvex.data.domain_multiconvex (no torch import)."""
    b, n = role_np.shape[:2]
    present = role_np.sum(axis=-1) > 0.5
    parts = np.zeros((b, n, 2, 6), dtype=np.float32)
    part_mask = np.zeros((b, n, 2), dtype=np.float32)
    parts[:, :, 0] = geom_np
    part_mask[:, :, 0] = present.astype(np.float32)
    if domain == 'pusht':
        parts[:, 0, 0] = [-0.60, 0.00, -0.15, 0.60, 0.30, 0.15]
        parts[:, 0, 1] = [-0.15, 0.30, -0.15, 0.15, 1.20, 0.15]
        part_mask[:, 0, 0] = 1.0
        part_mask[:, 0, 1] = 1.0
    return parts, part_mask

ACTUATED_DOMAINS = ('causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht', 'multipush2d')
RETRO_DOMAINS = ('cophy', 'ballscf', 'collisioncf')
ALL_CTRL_DOMAINS = ACTUATED_DOMAINS + RETRO_DOMAINS

HORIZON = {
    'causalworld': 5,
    'stacking2': 5,
    'pickandplace': 5,
    'picking': 5,
    'pusht': 5,
    'multipush2d': 5,
    'ballscf': 1,
    'collisioncf': 1,
    'cophy': 1,
}

# Standard generic action-space bounds per domain (from simulator physical workspace)
ACT_BOUNDS = {
    'causalworld': np.array([2.2, 2.2, 1.5, 2.2, 2.2, 1.5], np.float32),
    'stacking2': np.array([2.2, 2.2, 1.5, 2.2, 2.2, 1.5], np.float32),
    'pickandplace': np.array([2.2, 2.2, 1.8, 2.2, 2.2, 1.8], np.float32),
    'picking': np.array([2.2, 2.2, 2.2, 2.2, 2.2, 2.2], np.float32),
    'pusht': np.array([2.6, 2.6, 0.0, 2.6, 2.6, 0.0], np.float32),
    'multipush2d': np.array([2.4, 2.4, 0.0, 2.4, 2.4, 0.0], np.float32),
    'ballscf': np.array([0.75, 0.75, 0.0, 0.75, 0.75, 0.0], np.float32),
    'collisioncf': np.array([0.75, 0.75, 0.0, 0.75, 0.75, 0.0], np.float32),
    'cophy': np.array([1.6, 1.6, 0.0, 1.6, 1.6, 0.0], np.float32),
}


def _enrich_pusht_walls(x):
    """Apply exact Stage 34+ Push-T wall inward normals so states match world-model training bit-for-bit."""
    x = x.copy()
    for w_idx, ang in enumerate(PUSHT_WALL_ANGLES):
        x[2 + w_idx, 3:9] = _planar_rot6(ang)
    return x


def _universal_reward(prev_x, next_x, goal_pos, target_idx, coll_mask, domain):
    """100% domain-agnostic goal-progress + proximity - collateral disturbance utility."""
    d_prev = float(np.linalg.norm(prev_x[target_idx, :3] - goal_pos))
    d_next = float(np.linalg.norm(next_x[target_idx, :3] - goal_pos))
    progress = d_prev - d_next
    prox = 0.25 * math.exp(-d_next)
    if coll_mask.any():
        disp = np.linalg.norm(next_x[:, :3] - prev_x[:, :3], axis=-1)
        coll = float((disp * coll_mask).sum())
    else:
        coll = 0.0
    r = progress + prox - 0.12 * coll
    return float(r), d_prev, d_next, coll


class _RetroBallsEnv:
    """Interactive PyBullet BallsCF / CollisionCF counterfactual striker-control episode."""

    def __init__(self, domain, seed, split):
        import pybullet as pb
        import pybullet_data
        self.pb = pb
        self.domain = domain
        self.seed = seed
        self.split = split
        if not hasattr(_RetroBallsEnv, '_cid') or _RetroBallsEnv._cid is None:
            _RetroBallsEnv._cid = pb.connect(pb.DIRECT)
            pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=_RetroBallsEnv._cid)
        self.cid = _RetroBallsEnv._cid
        rng = np.random.default_rng(seed)

        if domain == 'ballscf':
            spec = B_PROTO['ballscf']
            self.times = np.array(B_PROTO['cophy_clock'], dtype=np.int64)
            counts = spec['transfer_balls'] if split == 'transfer' else spec['train_balls']
            self.k = int(counts[seed % len(counts)])
            self.masses = rng.choice(spec['masses'], self.k)
            self.frictions = rng.choice(spec['frictions'], self.k)
            self.restitutions = rng.choice(spec['restitutions'], self.k)
            self.radius = float(spec['radius'])
            theta = rng.uniform(-np.pi, np.pi)
            dir_v = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
            side_v = np.array([-dir_v[1], dir_v[0]], dtype=np.float64)
            poses = [(-dir_v * rng.uniform(1.20, 1.48) + side_v * rng.uniform(-0.12, 0.12))]
            poses.append(dir_v * rng.uniform(-0.10, 0.28) + side_v * rng.uniform(-0.22, 0.22))
            for _ in range(2, self.k):
                for _try in range(200):
                    cand = dir_v * rng.uniform(0.10, 1.25) + side_v * rng.uniform(-0.90, 0.90)
                    if all(np.linalg.norm(cand - p) >= 2.35 * self.radius for p in poses):
                        poses.append(cand)
                        break
                else:
                    ang = 2 * np.pi * len(poses) / self.k
                    poses.append(np.array([np.cos(ang), np.sin(ang)]) * 1.45)
            self.poses = np.asarray(poses, dtype=np.float64)
            self.v0 = dir_v * rng.uniform(4.6, 6.6)
            self.dir_v, self.side_v = dir_v, side_v
            self.role = roles(list(range(self.k)), [], [])
            self.geom = domain_geometry('ballscf', self.role[None])[0]
            self.parts, self.part_mask = domain_multiconvex('ballscf', self.role[None], self.geom[None])
            self.parts, self.part_mask = self.parts[0], self.part_mask[0]
        else:
            spec = S6_PROTO['collisioncf']
            self.shapes_cfg = spec['shapes']
            shape_names = ('sphere', 'cylinder_up', 'box_flat')
            self.times = np.array(S6_PROTO['cophy_clock'], dtype=np.int64)
            counts = spec['transfer_objects'] if split == 'transfer' else spec['train_objects']
            self.k = int(counts[seed % len(counts)])
            self.masses = rng.choice(spec['masses'], self.k)
            self.frictions = rng.choice(spec['frictions'], self.k)
            self.restitutions = rng.choice(spec['restitutions'], self.k)
            self.obj_shapes = [str(rng.choice(['sphere', 'box_flat']))]
            for idx in range(1, self.k):
                self.obj_shapes.append('cylinder_up' if idx == 1 else str(rng.choice(shape_names)))
            theta = rng.uniform(-np.pi, np.pi)
            dir_v = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
            side_v = np.array([-dir_v[1], dir_v[0]], dtype=np.float64)
            poses = [(-dir_v * rng.uniform(1.30, 1.58) + side_v * rng.uniform(-0.10, 0.10))]
            poses.append(dir_v * rng.uniform(-0.05, 0.30) + side_v * rng.uniform(-0.24, 0.24))
            self.yaws = [float(theta)] + [float(rng.uniform(-np.pi, np.pi)) for _ in range(1, self.k)]
            for idx in range(2, self.k):
                r_new = self._shape_rad(self.obj_shapes[idx])
                for _try in range(200):
                    cand = dir_v * rng.uniform(0.15, 1.35) + side_v * rng.uniform(-0.95, 0.95)
                    if all(np.linalg.norm(cand - p) >= (r_new + self._shape_rad(self.obj_shapes[m]) + 0.18)
                           for m, p in enumerate(poses)):
                        poses.append(cand)
                        break
                else:
                    ang = 2 * np.pi * idx / self.k
                    poses.append(np.array([np.cos(ang), np.sin(ang)]) * 1.65)
            self.poses = np.asarray(poses, dtype=np.float64)
            self.v0 = dir_v * rng.uniform(5.0, 7.2)
            self.dir_v, self.side_v = dir_v, side_v
            self.role = roles(list(range(self.k)), [], [])
            self.geom = np.zeros((N, 6), np.float32)
            for idx, sname in enumerate(self.obj_shapes):
                self.geom[idx] = np.asarray(self.shapes_cfg[sname]['bbox'], np.float32)
            self.parts, self.part_mask = domain_multiconvex('collisioncf', self.role[None], self.geom[None])
            self.parts, self.part_mask = self.parts[0], self.part_mask[0]

        self.ends = np.searchsorted(self.times, (6, 12, 18, 24, 30))
        self.x0, fact_coarse = self.simulate(self.poses)
        self.fact = np.concatenate([self.x0[None], fact_coarse], axis=0)
        # Sample a physically reachable goal for target node 1 by running a hidden counterfactual deflection probe!
        rng_g = np.random.default_rng(seed ^ 91337)
        sign = float(rng_g.choice([-1.0, 1.0]))
        delta_g = self.side_v * sign * rng_g.uniform(0.24, 0.55) + self.dir_v * rng_g.uniform(-0.18, 0.18)
        alt_g = self.poses.copy()
        alt_g[0] = alt_g[0] + delta_g
        _, y_g = self.simulate(alt_g)
        self.goal = y_g[-1, 1].copy()

    def _shape_z0(self, sname):
        if sname == 'sphere':
            return float(self.shapes_cfg['sphere']['radius'])
        if sname == 'cylinder_up':
            return 0.5 * float(self.shapes_cfg['cylinder_up']['height'])
        return float(self.shapes_cfg['box_flat']['half_extents'][2])

    def _shape_rad(self, sname):
        if sname == 'sphere':
            return float(self.shapes_cfg['sphere']['radius'])
        if sname == 'cylinder_up':
            return float(self.shapes_cfg['cylinder_up']['radius'])
        hx, hy, _ = self.shapes_cfg['box_flat']['half_extents']
        return float(np.hypot(hx, hy))

    def simulate(self, init_xy):
        pb, cid = self.pb, self.cid
        pb.resetSimulation(physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        pb.setTimeStep(1.0 / 60.0, physicsClientId=cid)
        pb.setPhysicsEngineParameter(numSubSteps=1, restitutionVelocityThreshold=0.01, physicsClientId=cid)
        plane = pb.loadURDF('plane.urdf', physicsClientId=cid)
        ids = []
        if self.domain == 'ballscf':
            pb.changeDynamics(plane, -1, lateralFriction=1.0, rollingFriction=0.05, restitution=0.0, physicsClientId=cid)
            col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=self.radius, physicsClientId=cid)
            for i, (xy, m, fr, re) in enumerate(zip(init_xy, self.masses, self.frictions, self.restitutions)):
                bid = pb.createMultiBody(baseMass=float(m), baseCollisionShapeIndex=col,
                                         basePosition=[float(xy[0]), float(xy[1]), self.radius], physicsClientId=cid)
                pb.changeDynamics(bid, -1, lateralFriction=float(fr), rollingFriction=0.06 * float(fr),
                                  spinningFriction=0.05 * float(fr), linearDamping=0.25 * float(fr),
                                  angularDamping=0.20 * float(fr), restitution=float(re), physicsClientId=cid)
                if i == 0:
                    pb.resetBaseVelocity(bid, [float(self.v0[0]), float(self.v0[1]), 0.0], [0, 0, 0], physicsClientId=cid)
                ids.append(bid)
        else:
            pb.changeDynamics(plane, -1, lateralFriction=0.8, rollingFriction=0.04, restitution=0.1, physicsClientId=cid)
            for i, (xy, sname, yaw, m, fr, re) in enumerate(
                    zip(init_xy, self.obj_shapes, self.yaws, self.masses, self.frictions, self.restitutions)):
                if sname == 'sphere':
                    col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=self.shapes_cfg['sphere']['radius'], physicsClientId=cid)
                elif sname == 'cylinder_up':
                    col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=self.shapes_cfg['cylinder_up']['radius'],
                                                  height=self.shapes_cfg['cylinder_up']['height'], physicsClientId=cid)
                else:
                    col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=self.shapes_cfg['box_flat']['half_extents'], physicsClientId=cid)
                q0 = pb.getQuaternionFromEuler([0.0, 0.0, yaw])
                bid = pb.createMultiBody(baseMass=float(m), baseCollisionShapeIndex=col,
                                         basePosition=[float(xy[0]), float(xy[1]), self._shape_z0(sname)],
                                         baseOrientation=q0, physicsClientId=cid)
                pb.changeDynamics(bid, -1, lateralFriction=float(fr), rollingFriction=0.04 * float(fr),
                                  spinningFriction=0.04 * float(fr), linearDamping=0.18 * float(fr),
                                  angularDamping=0.12 * float(fr), restitution=float(re), physicsClientId=cid)
                if i == 0:
                    pb.resetBaseVelocity(bid, [float(self.v0[0]), float(self.v0[1]), 0.0], [0, 0, 0], physicsClientId=cid)
                ids.append(bid)

        def obs():
            x = np.zeros((N, D), np.float32)
            for idx, bid in enumerate(ids):
                p, q = pb.getBasePositionAndOrientation(bid, physicsClientId=cid)
                x[idx] = pose(p, q)
            return x

        start = obs()
        snaps = []
        tick_set = set(self.times.tolist())
        for tick in range(1, int(self.times[-1]) + 1):
            for _ in range(2):
                pb.stepSimulation(physicsClientId=cid)
            if tick in tick_set:
                snaps.append(obs())
        snaps = np.stack(snaps)
        return start, snaps[self.ends]

    def execute_intervention(self, action):
        node = int(action[:, 0].argmax())
        if node >= self.k:
            node = 0
        delta = np.clip(action[node, 1:3], -0.75, 0.75)
        alt = self.poses.copy()
        alt[node] = alt[node] + delta
        _, coarse = self.simulate(alt)
        return coarse[-1], coarse


class _RetroCophyEnv:
    """Interactive PyBullet CoPhy 3D Tower Stabilization / Recourse Control."""

    def __init__(self, seed, split):
        import random
        self.api = cophy_api()
        self.pb = self.api['pb']
        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.height = 5 if split == 'transfer' else (3 + seed % 2)
        self.poses, self.angles = self.api['generate_random_tower'](self.height)
        self.masses = rng.choice([1.0, 10.0], self.height)
        self.frictions = rng.choice([0.5, 1.0], self.height)
        self.gravity = [0.0, 0.0, -10.0]
        self.gravity[rng.integers(2)] = rng.choice([-0.5, 0.0, 0.5])
        self.windows = (6, 12, 18, 24, 30)
        self.role = roles(list(range(self.height)), [], [])
        self.geom = domain_geometry('cophy', self.role[None])[0]
        self.parts, self.part_mask = domain_multiconvex('cophy', self.role[None], self.geom[None])
        self.parts, self.part_mask = self.parts[0], self.part_mask[0]
        self.x0, fact_coarse = self.simulate(self.poses)
        self.fact = np.concatenate([self.x0[None], fact_coarse], axis=0)
        # Goal: keep top block (height-1) close to its upright initial pose (stabilize / shift cleanly!)
        self.goal = self.x0[self.height - 1].copy()

    def simulate(self, p):
        api, pb = self.api, self.pb
        api['set_up_env'](0.2, 5, self.gravity)
        colors = (['red', 'green', 'blue', 'yellow'] * ((self.height + 3) // 4))[:self.height]
        ids = api['set_up_tower'](p, self.angles, colors, self.masses, self.frictions)

        def obs():
            x = np.zeros((N, D), np.float32)
            for i, v in enumerate(api['get_current_states'](ids)):
                x[i] = pose(v[:3], v[3:7])
            return x

        start = obs()
        snaps = []
        for tick in range(self.windows[-1]):
            pb.stepSimulation()
            if tick + 1 in self.windows:
                snaps.append(obs())
        return start, np.stack(snaps)

    def execute_intervention(self, action):
        node = int(action[:, 0].argmax())
        if node >= self.height:
            node = 0
        dx, dy = float(np.clip(action[node, 1], -1.6, 1.6)), float(np.clip(action[node, 2], -1.6, 1.6))
        alt = [list(pos) for pos in self.poses]
        alt[node][0] += dx
        alt[node][1] += dy
        _, coarse = self.simulate(alt)
        return coarse[-1], coarse


class UnifiedSimInstance:
    """Single-env stateful wrapper unifying ALL 9 real simulators."""

    def __init__(self):
        self.sim = None
        self.domain = None

    def _close_sim(self):
        if self.sim is not None and hasattr(self.sim, 'close'):
            try:
                self.sim.close()
            except Exception:
                pass
        self.sim = None

    def reset(self, domain, split, seed):
        self._close_sim()
        self.domain = domain
        self.split = split
        self.seed = int(seed)
        self.step_idx = 0
        self.horizon = HORIZON[domain]
        rng = np.random.default_rng(self.seed ^ 41009)

        if domain in ACTUATED_DOMAINS:
            self.is_retro = False
            if domain == 'causalworld':
                self.sim = Simulator('causalworld', self.seed, 'transfer' if split == 'transfer' else 'train')
                self.role = self.sim.role.copy()
                self.geom = domain_geometry('causalworld', self.role[None])[0]
                self.parts, self.part_mask = domain_multiconvex('causalworld', self.role[None], self.geom[None])
                self.parts, self.part_mask = self.parts[0], self.part_mask[0]
            elif domain == 'pusht':
                self.sim = Simulator('pusht', self.seed, 'test' if split == 'transfer' else 'train')
                self.role = self.sim.role.copy()
                self.geom = domain_geometry('pusht', self.role[None])[0]
                self.parts, self.part_mask = domain_multiconvex('pusht', self.role[None], self.geom[None])
                self.parts, self.part_mask = self.parts[0], self.part_mask[0]
            elif domain == 'stacking2':
                self.sim = _Stacking2Sim(self.seed, split)
                self.role = self.sim.role.copy()
                self.geom = domain_geometry('stacking2', self.role[None])[0]
                self.parts, self.part_mask = domain_multiconvex('stacking2', self.role[None], self.geom[None])
                self.parts, self.part_mask = self.parts[0], self.part_mask[0]
            elif domain == 'pickandplace':
                self.sim = _PickAndPlaceSim(self.seed, split)
                self.role = self.sim.role.copy()
                self.geom = self.sim.geom_obj.copy()
                self.parts, self.part_mask = domain_multiconvex('pickandplace', self.role[None], self.geom[None])
                self.parts, self.part_mask = self.parts[0], self.part_mask[0]
            elif domain == 'picking':
                self.sim = _PickingSim(self.seed, split)
                self.role = self.sim.role.copy()
                self.geom = self.sim.geom_obj.copy()
                self.parts = self.sim.parts_obj.copy()
                self.part_mask = self.sim.part_mask_obj.copy()
            elif domain == 'multipush2d':
                self.sim = _MultiPush2DSim(self.seed, split)
                self.role = self.sim.role.copy()
                self.geom = self.sim.geom_obj.copy()
                self.parts = self.sim.parts_obj.copy()
                self.part_mask = self.sim.part_mask_obj.copy()

            # Execute 1 initial factual probe macro-step so EVERY controller receives an identical real factual trace!
            f0, self.goal = self._observe_clean()
            if domain == 'multipush2d':
                probe_a = _multipush_actions(f0, self.role, rng, 1)[0]
                probe_a[:, 1:7] *= 0.45  # gentle initial probe so blocks stay in controllable central cluster
            else:
                probe_a = menu(f0, self.role, rng, 1, fine=True)[0]
                probe_a[:, 1:7] *= 0.65
            obs_5 = self._execute_5win(probe_a)
            self.fact = np.concatenate([f0[None], obs_5], axis=0)
            self.fa = probe_a.copy()
            self.x, self.goal = self._observe_clean()
            self.target_idx = 0
            self.ctrl_mask = (self.role[:, 1] > 0.5).astype(np.float32)
            self.coll_mask = (self.role[:, 0] > 0.5).astype(np.float32)
            self.coll_mask[self.target_idx] = 0.0
        else:
            self.is_retro = True
            if domain in ('ballscf', 'collisioncf'):
                self.sim = _RetroBallsEnv(domain, self.seed, split)
                self.target_idx = 1
                self.ctrl_mask = np.zeros(N, np.float32)
                self.ctrl_mask[0] = 1.0  # striker 0 controlled
                self.coll_mask = (self.sim.role[:, 0] > 0.5).astype(np.float32)
                self.coll_mask[0] = 0.0
                self.coll_mask[1] = 0.0
            else:
                self.sim = _RetroCophyEnv(self.seed, split)
                self.target_idx = self.sim.height - 1
                self.ctrl_mask = (self.sim.role[:, 0] > 0.5).astype(np.float32)
                self.coll_mask = (self.sim.role[:, 0] > 0.5).astype(np.float32)
                self.coll_mask[self.target_idx] = 0.0
            self.role = self.sim.role.copy()
            self.geom = self.sim.geom.copy()
            self.parts = self.sim.parts.copy()
            self.part_mask = self.sim.part_mask.copy()
            self.x = self.sim.x0.copy()
            self.fact = self.sim.fact.copy()
            self.fa = np.zeros((N, A), np.float32)
            self.goal = self.sim.goal.copy()

        # Reference initial distance (for retrospective domains, distance of factual endpoint vs goal!)
        ref_x = self.fact[-1] if self.is_retro else self.x
        self.init_dist = float(np.linalg.norm(ref_x[self.target_idx, :3] - self.goal[:3]))
        self.zero_dist = self.init_dist
        return self._pack_obs()

    def _observe_clean(self):
        x, goal = self.sim.observe()
        if self.domain == 'pusht':
            x = _enrich_pusht_walls(x)
        return x.astype(np.float32), goal.astype(np.float32)

    def _execute_5win(self, action):
        # Guard genuine no-op / zero action: hold first controllable actuator stationary instead of argmax()=0!
        if float(action[:, 0].max()) < 0.5:
            action = np.zeros_like(action)
            c_idx = int(np.flatnonzero(self.role[:, 1] > 0.5)[0])
            action[c_idx, 0] = 1.0
        ticks, tick_rews = [], []
        if self.domain in ('causalworld', 'pusht'):
            self.sim.execute(action, landmarks=True, on_tick=lambda y, e, r: (ticks.append(y.copy()), tick_rews.append(float(r))))
        else:
            self.sim.execute(action, on_tick=lambda y, e, r: (ticks.append(y.copy()), tick_rews.append(float(r))))
        if self.domain == 'pusht':
            ticks = [_enrich_pusht_walls(y) for y in ticks]
        self._last_tick_rews = tick_rews
        return np.stack([ticks[end - 1] for end in PUSH_WINDOWS]).astype(np.float32)

    def _pack_obs(self):
        return dict(
            domain=self.domain,
            x=self.x.astype(np.float32),
            fact=self.fact.astype(np.float32),
            fa=self.fa.astype(np.float32),
            role=self.role.astype(np.float32),
            goal=self.goal.astype(np.float32),
            geom=self.geom.astype(np.float32),
            parts=self.parts.astype(np.float32),
            part_mask=self.part_mask.astype(np.float32),
            target_idx=int(self.target_idx),
            ctrl_mask=self.ctrl_mask.astype(np.float32),
            coll_mask=self.coll_mask.astype(np.float32),
            act_scale=ACT_BOUNDS[self.domain].astype(np.float32),
            is_retro=bool(self.is_retro),
            step_idx=int(self.step_idx),
            horizon=int(self.horizon),
            init_dist=float(self.init_dist),
            cur_dist=float(np.linalg.norm((self.fact[-1] if self.is_retro and self.step_idx == 0 else self.x)[self.target_idx, :3] - self.goal[:3])),
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        prev_x = self.fact[-1].copy() if self.is_retro else self.x.copy()
        if self.is_retro:
            if float(action[:, 0].max()) < 0.5:
                next_x = self.fact[-1].copy()
            else:
                next_x, coarse = self.sim.execute_intervention(action)
            self.x = next_x.astype(np.float32)
        else:
            x_before = self.x.copy()
            obs_5 = self._execute_5win(action)
            self.fact = np.concatenate([x_before[None], obs_5], axis=0)
            self.fa = action.copy()
            self.x, self.goal = self._observe_clean()
            next_x = self.x

        rew, d_prev, d_next, coll = _universal_reward(
            prev_x, next_x, self.goal[:3], self.target_idx, self.coll_mask, self.domain
        )
        self.step_idx += 1
        done = (self.step_idx >= self.horizon)
        tick_rews = getattr(self, '_last_tick_rews', [])
        if self.domain == 'pusht':
            # Official PushTEnv step reward is IoU coverage in [0, 1]; report final tick coverage & mean
            off_rew = float(tick_rews[-1]) if tick_rews else 0.0
            off_frac = float(getattr(self.sim, 'last_frac_success', off_rew))
            off_succ = float(getattr(self.sim, 'last_official_success', off_frac >= 0.95))
        elif self.domain in ('causalworld', 'stacking2', 'pickandplace', 'picking'):
            # Official CausalWorld dense reward summed over the 8 official env.step ticks + fractional_success
            off_rew = float(np.sum(tick_rews)) if tick_rews else 0.0
            off_frac = float(getattr(self.sim, 'last_frac_success', 0.0))
            off_succ = float(getattr(self.sim, 'last_official_success', off_frac > 0.9))
        else:
            off_rew = float(rew)
            off_frac = 0.0
            off_succ = 0.0
        info = dict(
            dist_prev=d_prev, dist_next=d_next, init_dist=self.init_dist,
            collateral=coll, gdr_pct=100.0 * (self.init_dist - d_next) / max(self.init_dist, 1e-4),
            harm=int(d_next > self.zero_dist + 1e-4),
            official_reward=off_rew,
            official_frac_success=off_frac,
            official_success=off_succ,
        )
        return self._pack_obs(), rew, done, info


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


def _read_msg(stream):
    hdr = _read_exact(stream, 4)
    if hdr is None:
        return None
    n = struct.unpack('!I', hdr)[0]
    buf = _read_exact(stream, n)
    if buf is None:
        return None
    return pickle.loads(buf)


def _write_msg(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack('!I', len(data)))
    stream.write(data)
    stream.flush()


def main():
    # Move binary protocol off OS fd 1 so C/C++ prints (e.g., PyBullet) on fd 1 never corrupt frames!
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    env = UnifiedSimInstance()
    inp = sys.stdin.buffer
    while True:
        msg = _read_msg(inp)
        if msg is None or msg[0] == 'quit':
            env._close_sim()
            break
        cmd = msg[0]
        if cmd == 'reset':
            _, domain, split, seed = msg
            obs = env.reset(domain, split, seed)
            _write_msg(real_out, obs)
        elif cmd == 'step':
            _, action = msg
            res = env.step(action)
            _write_msg(real_out, res)
    real_out.close()


if __name__ == '__main__':
    main()
