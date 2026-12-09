"""Collect Stage 36 new benchmarks: CoPhy CollisionCF (3D heterogeneous shape collisions)
and CausalWorld PickAndPlace (3D block manipulation with central fixed obstacle wall).

Run with simulator Python: /tmp/whatif-push-venv/bin/python -m whatif.suite6.collect <domain>
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from whatif.effects.collect import PUSH_WINDOWS, ROOT
from whatif.mechanism.native import A, D, N, menu, pose, roles

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text())
DATA = ROOT / 'data/suite6'
NATIVE_DATA = DATA / 'native'

_PB_CID = None


def _pb_client():
    global _PB_CID
    if _PB_CID is None:
        import pybullet as pb
        import pybullet_data
        _PB_CID = pb.connect(pb.DIRECT)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=_PB_CID)
    return _PB_CID


def collect_collisioncf(seed, split):
    """CoPhy CollisionCF (Baradel et al., ICLR 2020): 3D heterogeneous shapes (sphere, tall upright
    cylinder, flat box) colliding with unobserved mass/friction/restitution confounders.

    Train/val/test use 3-4 objects; transfer uses 5-6 objects (unseen count & dense 3D toppling cascades).
    Stores exact per-object body-local bounding box `geom_obj (N, 6)` so both our model and baselines
    know every rigid body's physical collision shape.
    """
    import pybullet as pb

    cid = _pb_client()
    spec = PROTOCOL['collisioncf']
    shapes_cfg = spec['shapes']
    shape_names = ('sphere', 'cylinder_up', 'box_flat')
    times = np.array(PROTOCOL['cophy_clock'], dtype=np.int64)
    ends = np.searchsorted(times, (6, 12, 18, 24, 30))
    rng = np.random.default_rng(seed)

    counts = spec['transfer_objects'] if split == 'transfer' else spec['train_objects']
    k = int(counts[seed % len(counts)])
    masses = rng.choice(spec['masses'], k)
    frictions = rng.choice(spec['frictions'], k)
    restitutions = rng.choice(spec['restitutions'], k)

    # Object 0 is the moving striker (sphere or flat box); targets mix tall upright cylinders, boxes & spheres
    obj_shapes = [str(rng.choice(['sphere', 'box_flat']))]
    for idx in range(1, k):
        if idx == 1:
            obj_shapes.append('cylinder_up')  # guarantee at least one tall toppleable target
        else:
            obj_shapes.append(str(rng.choice(shape_names)))

    def shape_z0(sname):
        if sname == 'sphere':
            return float(shapes_cfg['sphere']['radius'])
        if sname == 'cylinder_up':
            return 0.5 * float(shapes_cfg['cylinder_up']['height'])
        return float(shapes_cfg['box_flat']['half_extents'][2])

    def shape_rad(sname):
        if sname == 'sphere':
            return float(shapes_cfg['sphere']['radius'])
        if sname == 'cylinder_up':
            return float(shapes_cfg['cylinder_up']['radius'])
        hx, hy, _ = shapes_cfg['box_flat']['half_extents']
        return float(np.hypot(hx, hy))

    theta = rng.uniform(-np.pi, np.pi)
    dir_v = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    side_v = np.array([-dir_v[1], dir_v[0]], dtype=np.float64)

    poses_xy = [(-dir_v * rng.uniform(1.30, 1.58) + side_v * rng.uniform(-0.10, 0.10))]
    # Place target 1 near impact path (slightly off-center to excite rich 3D toppling/spin torque!)
    poses_xy.append(dir_v * rng.uniform(-0.05, 0.30) + side_v * rng.uniform(-0.24, 0.24))
    yaws = [float(theta)] + [float(rng.uniform(-np.pi, np.pi)) for _ in range(1, k)]

    for idx in range(2, k):
        r_new = shape_rad(obj_shapes[idx])
        for _try in range(300):
            cand = dir_v * rng.uniform(0.15, 1.35) + side_v * rng.uniform(-0.95, 0.95)
            if all(np.linalg.norm(cand - p) >= (r_new + shape_rad(obj_shapes[m]) + 0.18)
                   for m, p in enumerate(poses_xy)):
                poses_xy.append(cand)
                break
        else:
            ang = 2 * np.pi * idx / k
            poses_xy.append(np.array([np.cos(ang), np.sin(ang)]) * 1.65)
    poses_xy = np.asarray(poses_xy, dtype=np.float64)
    v0 = dir_v * rng.uniform(5.0, 7.2)

    geom_obj = np.zeros((N, 6), np.float32)
    for idx, sname in enumerate(obj_shapes):
        geom_obj[idx] = np.asarray(shapes_cfg[sname]['bbox'], np.float32)

    def simulate(init_xy, remove=None):
        pb.resetSimulation(physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        pb.setTimeStep(1.0 / 60.0, physicsClientId=cid)
        pb.setPhysicsEngineParameter(numSubSteps=1, restitutionVelocityThreshold=0.01, physicsClientId=cid)
        plane = pb.loadURDF('plane.urdf', physicsClientId=cid)
        pb.changeDynamics(plane, -1, lateralFriction=0.8, rollingFriction=0.04, restitution=0.1,
                          physicsClientId=cid)
        ids = []
        for idx, (xy, sname, yaw, m, fr, re) in enumerate(
                zip(init_xy, obj_shapes, yaws, masses, frictions, restitutions)):
            if sname == 'sphere':
                col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=shapes_cfg['sphere']['radius'],
                                              physicsClientId=cid)
            elif sname == 'cylinder_up':
                col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=shapes_cfg['cylinder_up']['radius'],
                                              height=shapes_cfg['cylinder_up']['height'], physicsClientId=cid)
            else:
                col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=shapes_cfg['box_flat']['half_extents'],
                                              physicsClientId=cid)
            q0 = pb.getQuaternionFromEuler([0.0, 0.0, yaw])
            bid = pb.createMultiBody(baseMass=float(m), baseCollisionShapeIndex=col,
                                     basePosition=[float(xy[0]), float(xy[1]), shape_z0(sname)],
                                     baseOrientation=q0, physicsClientId=cid)
            pb.changeDynamics(bid, -1, lateralFriction=float(fr), rollingFriction=0.04 * float(fr),
                              spinningFriction=0.04 * float(fr), linearDamping=0.18 * float(fr),
                              angularDamping=0.12 * float(fr), restitution=float(re), physicsClientId=cid)
            if idx == 0:
                pb.resetBaseVelocity(bid, [float(v0[0]), float(v0[1]), 0.0], [0.0, 0.0, 0.0],
                                     physicsClientId=cid)
            ids.append(bid)
        if remove is not None:
            pb.setCollisionFilterPair(ids[remove[0]], ids[remove[1]], -1, -1, 0, physicsClientId=cid)

        def obs():
            x = np.zeros((N, D), np.float32)
            for idx, bid in enumerate(ids):
                p, q = pb.getBasePositionAndOrientation(bid, physicsClientId=cid)
                x[idx] = pose(p, q)
            return x

        start = obs()
        lookup = {bid: idx for idx, bid in enumerate(ids)}
        edge = np.zeros((N, N), np.float32)
        snaps, contacts = [], []
        tick_set = set(times.tolist())
        for tick in range(1, int(times[-1]) + 1):
            for _ in range(2):
                pb.stepSimulation(physicsClientId=cid)
                for cp in pb.getContactPoints(physicsClientId=cid):
                    i, j = lookup.get(cp[1]), lookup.get(cp[2])
                    if i is not None and j is not None and cp[9] > 1e-4:
                        edge[i, j] = edge[j, i] = 1.0
            if tick in tick_set:
                snaps.append(obs())
                contacts.append(edge.copy())
                edge.fill(0)
        return start, np.stack(snaps), np.stack(contacts)

    x, f_native, fe_native = simulate(poses_xy)
    fa = np.zeros((N, A), np.float32)
    pairs = list(zip(*np.tril_indices(N, -1)))

    actions, native_poses, native_edges, native_offs = [], [], [], []
    for branch in range(PROTOCOL['branches']):
        delta = np.zeros(2, dtype=np.float64)
        j = 0
        for _try in range(200):
            j = 0 if branch < 2 else int(rng.integers(1, k))
            if j == 0:
                delta = (side_v * rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.80)
                         + dir_v * rng.uniform(-0.30, 0.30))
            else:
                delta = rng.uniform(-0.85, 0.85, size=2)
                if np.linalg.norm(delta) < 0.25:
                    continue
            alt = poses_xy.copy()
            alt[j] = alt[j] + delta
            if all(np.linalg.norm(alt[j] - alt[m]) >= (shape_rad(obj_shapes[j]) + shape_rad(obj_shapes[m]) + 0.14)
                   for m in range(k) if m != j):
                break
        else:
            alt = poses_xy.copy()
            j = 0
            delta = side_v * (0.38 if branch % 2 == 0 else -0.38)
            alt[0] = alt[0] + delta

        act = np.zeros((N, A), np.float32)
        act[j, 0] = 1.0
        act[j, 1:3] = act[j, 4:6] = delta.astype(np.float32)
        _, y_nat, e_nat = simulate(alt)

        signed = np.zeros((len(pairs), len(times), N, 3), np.float32)
        for p_idx, (src, dst) in enumerate(pairs):
            if src >= k:
                break
            _, miss_nat, _ = simulate(alt, (src, dst))
            signed[p_idx] = y_nat[..., :3] - miss_nat[..., :3]

        actions.append(act)
        native_poses.append(y_nat)
        native_edges.append(e_nat)
        native_offs.append(signed)

    native_pose = np.asarray(native_poses, np.float32)
    native_edge = np.asarray(native_edges, np.float32)
    native_off = np.asarray(native_offs, np.float32)
    fact = np.concatenate([x[None], f_native[ends]], axis=0)
    traj = native_pose[:, ends]
    contact = np.stack([native_edge[:, a:b + 1].max(1)
                        for a, b in zip(np.r_[0, ends[:-1] + 1], ends)], axis=1)
    off = native_off[:, :, ends]
    return dict(
        seed=seed,
        x=x,
        a=np.asarray(actions, np.float32),
        role=roles(list(range(k)), [], []),
        goal=np.zeros(D, np.float32),
        fa=fa,
        fact=fact,
        fe=fe_native.max(0),
        traj=traj,
        contact=contact,
        off=off,
        geom_obj=geom_obj,
        native_pose=native_pose,
        native_edge=native_edge,
        native_off=native_off,
    )


class _PickAndPlaceSim:
    """Official CausalWorld PICK_AND_PLACE_BENCHMARK wrapper matching N=6, D=9, A=7:
      node 0: tool_block (movable)
      nodes 1..3: 3 TriFinger tips (actors)
      node 4: floor (fixed)
      node 5: central obstacle wall (fixed, 0.500 x 0.015 x 0.065m)
    """

    def __init__(self, seed, split):
        import logging
        import pybullet as pb
        logging.getLogger().setLevel(logging.ERROR)
        from causal_world.benchmark import PICK_AND_PLACE_BENCHMARK
        from causal_world.configs.world_constants import WorldConstants
        from causal_world.envs import CausalWorld
        from causal_world.task_generators import generate_task

        self.pb = pb
        self.floor_id = WorldConstants.FLOOR_ID
        self.robot_id = WorldConstants.ROBOT_ID
        task = generate_task(task_generator_id='pick_and_place')
        self.env = CausalWorld(task=task, skip_frame=4, normalize_actions=False,
                               normalize_observations=False, seed=seed, max_episode_length=500,
                               enable_visualization=False)
        self.env.set_action_mode('end_effector_positions')
        self.env.reset()
        protos = PROTOCOL['pickandplace']['transfer_protocols' if split == 'transfer' else 'train_protocols']
        pname = protos[seed % len(protos)]
        proto = next(p for p in PICK_AND_PLACE_BENCHMARK['evaluation_protocols'] if p.get_name() == pname)
        proto.init_protocol(self.env, None)
        np.random.seed(seed)
        for attempt in range(64):
            iv = proto.get_intervention(0, 0)
            ok, _ = self.env.set_starting_state(iv)
            if ok:
                break
        else:
            raise RuntimeError(f'PickAndPlace intervention failed at seed={seed}, proto={pname}')

        self.stage = self.env._stage
        self.robot = self.env._robot
        self.client = self.env._pybullet_client_full_id
        self.body = self.stage._rigid_objects['tool_block']._block_ids[0]
        self.wall_id = self.stage._rigid_objects['obstacle']._block_ids[0]
        self.links = np.array(self.robot._finger_tip_ids)
        self.role = roles([0], [1, 2, 3], [4, 5])
        # Exact body-local [b_min, b_max] in 0.065m object units (handles P10/P11 size/wall-height variations!)
        b_sz = np.asarray(self.stage._rigid_objects['tool_block']._size, dtype=np.float32) / 0.065
        w_sz = np.asarray(self.stage._rigid_objects['obstacle']._size, dtype=np.float32) / 0.065
        self.geom_obj = np.zeros((N, 6), np.float32)
        self.geom_obj[0] = np.r_[-0.5 * b_sz, 0.5 * b_sz]
        self.geom_obj[1:4] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]
        self.geom_obj[4] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
        self.geom_obj[5] = np.r_[-0.5 * w_sz, 0.5 * w_sz]
        rest = self.robot.get_latest_full_state()['end_effector_positions'].copy()
        rest = np.clip(rest, self.env.action_space.low, self.env.action_space.high)
        for _ in range(8):
            self.env.step(rest)

    def observe(self):
        x = np.zeros((N, D), np.float32)
        p, q = self.pb.getBasePositionAndOrientation(self.body, physicsClientId=self.client)
        x[0] = pose(np.asarray(p) / 0.065, q)
        tips = self.robot.get_latest_full_state()['end_effector_positions'].reshape(3, 3)
        for i, xyz in enumerate(tips):
            x[1 + i] = pose(xyz / 0.065)
        x[4] = pose([0.0, 0.0, 0.0])
        wp, wq = self.pb.getBasePositionAndOrientation(self.wall_id, physicsClientId=self.client)
        x[5] = pose(np.asarray(wp) / 0.065, wq)
        gp = self.stage.get_object_state('goal_block', 'cartesian_position')
        gq = self.stage.get_object_state('goal_block', 'orientation')
        goal = pose(gp / 0.065, gq).astype(np.float32)
        return x, goal

    def disable_object_contact(self, pair):
        other, movable = sorted(map(int, pair), reverse=True)
        if movable != 0 or not self.role[other].any():
            raise ValueError(f'Invalid PickAndPlace contact pair {pair}')
        if other == 4:
            self.pb.setCollisionFilterPair(self.body, self.floor_id, -1, -1, 0, physicsClientId=self.client)
        elif other == 5:
            self.pb.setCollisionFilterPair(self.body, self.wall_id, -1, -1, 0, physicsClientId=self.client)
        else:
            f_idx = other - 1
            lo = self.links[f_idx - 1] + 1 if f_idx > 0 else 0
            for link in range(lo, self.links[f_idx] + 1):
                self.pb.setCollisionFilterPair(self.robot_id, self.body, link, -1, 0, physicsClientId=self.client)

    def execute(self, action, on_tick=None):
        x0, _ = self.observe()
        node = int(action[:, 0].argmax())
        planned = x0[node, :3].copy()
        all_edges = np.zeros((N, N), np.float32)
        for d in (action[node, 1:4], action[node, 4:7]):
            waypoint = x0[node, :3] + d
            seg = planned.copy()
            for tick in range(4):
                planned = seg + (waypoint - seg) * ((tick + 1) / 4)
                cmd = x0[1:4, :3].copy() * 0.065
                cmd[node - 1] = planned * 0.065
                cmd = np.clip(cmd.ravel(), self.env.action_space.low, self.env.action_space.high)
                _, r, _, info = self.env.step(cmd)
                self.last_frac_success = float(info.get('fractional_success', 0.0))
                self.last_official_success = bool(self.last_frac_success > 0.9)
                edge = np.zeros((N, N), np.float32)
                for cp in self.pb.getContactPoints(bodyA=self.body, physicsClientId=self.client):
                    if cp[9] <= 0.001:
                        continue
                    other = cp[2]
                    j = None
                    if other == self.floor_id:
                        j = 4
                    elif other == self.wall_id:
                        j = 5
                    elif other == self.robot_id and 0 <= cp[4] <= self.links[-1]:
                        j = 1 + int(np.searchsorted(self.links, cp[4]))
                    if j is not None:
                        edge[0, j] = edge[j, 0] = 1.0
                np.maximum(all_edges, edge, out=all_edges)
                if on_tick is not None:
                    on_tick(self.observe()[0], edge, float(r))
        return self.observe()[0], all_edges

    def close(self):
        self.env.close()


def collect_pickandplace(seed, split):
    rng = np.random.default_rng(seed)
    prefix = []
    branches = []

    def record(sim, action):
        ticks = []
        sim.execute(action, on_tick=lambda y, e, r: ticks.append((y, e, r)))
        state, edge, reward = zip(*ticks)
        starts = (0, *PUSH_WINDOWS[:-1])
        coarse = (
            np.stack([state[end - 1] for end in PUSH_WINDOWS]),
            np.stack([np.maximum.reduce(edge[start:end]) for start, end in zip(starts, PUSH_WINDOWS)]),
            np.array([np.mean(reward[start:end]) for start, end in zip(starts, PUSH_WINDOWS)], np.float32),
        )
        return coarse, ticks

    for branch in range(PROTOCOL['branches']):
        sim = _PickAndPlaceSim(seed, split)
        try:
            if branch == 0:
                for _ in range(1 + seed % 4):
                    f0, goal = sim.observe()
                    prefix.append(menu(f0, sim.role, rng, 1, fine=True)[0])
                    (observed, factual_edge, _), _ = record(sim, prefix[-1])
                x, goal = sim.observe()
                role = sim.role.copy()
                geom_obj = sim.geom_obj.copy()
                actions = menu(x, role, rng, PROTOCOL['branches'], fine=True)
            else:
                for act in prefix:
                    sim.execute(act)
                if not np.allclose(sim.observe()[0], x, atol=1e-5):
                    raise RuntimeError(f'pickandplace {seed}: factual replay diverged')
            branches.append(record(sim, actions[branch]))
        finally:
            sim.close()

    coarse, traces = zip(*branches)
    traj, contact, rewards = map(np.stack, zip(*coarse))
    native_pose, native_edge, native_reward = zip(*(zip(*ticks) for ticks in traces))
    native_pose = np.asarray(native_pose, np.float32)
    native_edge = np.asarray(native_edge, np.float32)
    native_reward = np.asarray(native_reward, np.float32)

    rng_pair = np.random.default_rng(seed ^ 24107)
    i, j = np.tril_indices(N, -1)
    valid = (j == 0) & role[i].any(-1)
    touched = native_edge[:, :, i, j].any(1)
    weight = (1 + 4 * touched.any(0) + 6 * (touched.any(0) != touched.all(0))) * valid
    pair = int(rng_pair.choice(len(i), p=weight / weight.sum()))

    edited = []
    for action in actions:
        sim = _PickAndPlaceSim(seed, split)
        try:
            for act in prefix:
                sim.execute(act)
            sim.disable_object_contact((i[pair], j[pair]))
            points = []
            sim.execute(action, on_tick=lambda y, e, r: points.append(y[:, :3]))
            edited.append(np.stack(points))
        finally:
            sim.close()

    native_off = native_pose[..., :3] - np.asarray(edited, np.float32)
    return dict(
        seed=seed,
        x=x,
        a=actions,
        role=role,
        goal=goal,
        fa=prefix[-1],
        fact=np.concatenate([f0[None], observed], axis=0),
        fe=factual_edge.max(0),
        traj=traj,
        contact=contact,
        rewards=rewards,
        geom_obj=geom_obj,
        native_pose=native_pose,
        native_edge=native_edge,
        native_reward=native_reward,
        native_off=native_off,
        removed_pair=pair,
    )


def _sample(item):
    domain, seed, split = item
    return collect_collisioncf(seed, split) if domain == 'collisioncf' else collect_pickandplace(seed, split)


def write_split(rows, domain, split):
    DATA.mkdir(parents=True, exist_ok=True)
    NATIVE_DATA.mkdir(parents=True, exist_ok=True)
    coarse_fields = ['seed', 'x', 'a', 'role', 'goal', 'fa', 'fact', 'fe', 'traj', 'contact', 'geom_obj',
                     *(['off'] if domain == 'collisioncf' else ['rewards'])]
    native_fields = ['seed', 'native_pose', 'native_edge', 'native_off',
                     *([] if domain == 'collisioncf' else ['native_reward', 'removed_pair'])]
    c_path = DATA / f'{domain}-{split}.npz'
    n_path = NATIVE_DATA / f'{domain}-{split}.npz'
    np.savez_compressed(c_path, **{k: np.asarray([r[k] for r in rows]) for k in coarse_fields})
    np.savez_compressed(n_path, **{k: np.asarray([r[k] for r in rows]) for k in native_fields})

    traj = np.asarray([r['traj'] for r in rows])
    role = np.asarray([r['role'] for r in rows])
    mov = role[..., 0] > 0.5
    end = traj[:, :, -1, :, :3]
    ii, jj = np.triu_indices(end.shape[1], 1)
    diff = np.linalg.norm(end[:, ii] - end[:, jj], axis=-1)
    mov_exp = mov[:, None].repeat(len(ii), axis=1)
    delta_rms = float(np.sqrt(np.mean((diff ** 2)[mov_exp])))
    edge = np.asarray([r['contact'] for r in rows])
    edge_rate = float(edge.max(2).mean())
    print(f'{c_path.relative_to(ROOT)} n={len(rows)} delta_rms={delta_rms:.4f} edge_density={edge_rate:.4f}',
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('domain', choices=PROTOCOL['new_domains'])
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--split', choices=list(PROTOCOL['splits']))
    p.add_argument('--count', type=int)
    a = p.parse_args()
    splits = [a.split] if a.split else list(PROTOCOL['splits'])
    with mp.Pool(a.workers, maxtasksperchild=64) as pool:
        for split in splits:
            spec = PROTOCOL['splits'][split]
            n = a.count or spec[a.domain]
            base = spec['base']
            items = [(a.domain, base + i, split) for i in range(n)]
            rows = pool.map(_sample, items, chunksize=2)
            write_split(rows, a.domain, split)


if __name__ == '__main__':
    main()
