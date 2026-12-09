"""Stage 39: Collect CausalWorld Picking (official PICKING_BENCHMARK) & PyMunk MultiPush2D
(multi-body non-convex planar cascades) with exact native-tick traces & contact-disable edge-edit truth."""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from whatif.effects.collect import PUSH_WINDOWS, ROOT
from whatif.mechanism.collect import D, N, pose, roles
from whatif.mechanism.native import menu

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text())
DATA_S9 = ROOT / 'data/suite9'
NATIVE_S9 = DATA_S9 / 'native'


# =============================================================================
# 1. CausalWorld Picking (official PICKING_BENCHMARK, Ahmed et al. ICLR 2021)
# =============================================================================
class _PickingSim:
    """Official CausalWorld PICKING_BENCHMARK wrapper (N=6, D=9, A=7):
      node 0: tool_block (movable)
      nodes 1..3: 3 TriFinger tips (actors)
      node 4: floor (fixed)
      node 5: absent (padded)
    """

    def __init__(self, seed, split):
        import logging
        import pybullet as pb
        logging.getLogger().setLevel(logging.ERROR)
        from causal_world.benchmark import PICKING_BENCHMARK
        from causal_world.configs.world_constants import WorldConstants
        from causal_world.envs import CausalWorld
        from causal_world.task_generators import generate_task

        self.pb = pb
        self.floor_id = WorldConstants.FLOOR_ID
        self.robot_id = WorldConstants.ROBOT_ID
        task = generate_task(task_generator_id='picking')
        self.env = CausalWorld(task=task, skip_frame=4, normalize_actions=False,
                               normalize_observations=False, seed=seed, max_episode_length=500,
                               enable_visualization=False)
        self.env.set_action_mode('end_effector_positions')
        self.env.reset()
        protos = PROTOCOL['new_benchmarks']['picking']['transfer_protocols' if split == 'transfer' else 'train_protocols']
        pname = protos[seed % len(protos)]
        proto = next(p for p in PICKING_BENCHMARK['evaluation_protocols'] if p.get_name() == pname)
        proto.init_protocol(self.env, None)
        np.random.seed(seed)
        for _ in range(64):
            iv = proto.get_intervention(0, 0)
            ok, _ = self.env.set_starting_state(iv)
            if ok:
                break
        else:
            raise RuntimeError(f'Picking intervention failed at seed={seed}, proto={pname}')

        self.stage = self.env._stage
        self.robot = self.env._robot
        self.client = self.env._pybullet_client_full_id
        self.body = self.stage._rigid_objects['tool_block']._block_ids[0]
        self.links = np.array(self.robot._finger_tip_ids)
        self.role = roles([0], [1, 2, 3], [4])
        b_sz = np.asarray(self.stage._rigid_objects['tool_block']._size, dtype=np.float32) / 0.065
        self.geom_obj = np.zeros((N, 6), np.float32)
        self.geom_obj[0] = np.r_[-0.5 * b_sz, 0.5 * b_sz]
        self.geom_obj[1:4] = [-0.23, -0.23, -0.23, 0.23, 0.23, 0.23]
        self.geom_obj[4] = [-3.0, -3.0, -0.05, 3.0, 3.0, 0.0]
        self.parts_obj = np.zeros((N, 2, 6), np.float32)
        self.part_mask_obj = np.zeros((N, 2), np.float32)
        self.parts_obj[:, 0, :] = self.geom_obj
        self.part_mask_obj[:5, 0] = 1.0

        rest = self.robot.get_latest_full_state()['end_effector_positions'].copy()
        rest = np.clip(rest, self.env.action_space.low, self.env.action_space.high)
        for _ in range(10):
            self.env.step(rest)

    def observe(self):
        x = np.zeros((N, D), np.float32)
        p, q = self.pb.getBasePositionAndOrientation(self.body, physicsClientId=self.client)
        x[0] = pose(np.asarray(p) / 0.065, q)
        tips = self.robot.get_latest_full_state()['end_effector_positions'].reshape(3, 3)
        for i, xyz in enumerate(tips):
            x[1 + i] = pose(xyz / 0.065)
        x[4] = pose([0.0, 0.0, 0.0])
        gp = self.stage.get_object_state('goal_block', 'cartesian_position')
        gq = self.stage.get_object_state('goal_block', 'orientation')
        goal = pose(gp / 0.065, gq).astype(np.float32)
        return x, goal

    def disable_object_contact(self, pair):
        other, movable = sorted(map(int, pair), reverse=True)
        if movable != 0 or not self.role[other].any():
            raise ValueError(f'Invalid Picking contact pair {pair}')
        if other == 4:
            self.pb.setCollisionFilterPair(self.body, self.floor_id, -1, -1, 0, physicsClientId=self.client)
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


def collect_picking(seed, split):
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
        sim = _PickingSim(seed, split)
        try:
            if branch == 0:
                for _ in range(1 + seed % 4):
                    f0, goal = sim.observe()
                    prefix.append(menu(f0, sim.role, rng, 1, fine=True)[0])
                    (observed, factual_edge, _), _ = record(sim, prefix[-1])
                x, goal = sim.observe()
                role = sim.role.copy()
                geom_obj = sim.geom_obj.copy()
                parts_obj = sim.parts_obj.copy()
                part_mask_obj = sim.part_mask_obj.copy()
                actions = menu(x, role, rng, PROTOCOL['branches'], fine=True)
            else:
                for act in prefix:
                    sim.execute(act)
                if not np.allclose(sim.observe()[0], x, atol=1e-5):
                    raise RuntimeError(f'picking {seed}: factual replay diverged')
            branches.append(record(sim, actions[branch]))
        finally:
            sim.close()

    coarse, traces = zip(*branches)
    traj, contact, rewards = map(np.stack, zip(*coarse))
    native_pose, native_edge, native_reward = zip(*(zip(*ticks) for ticks in traces))
    native_pose = np.asarray(native_pose, np.float32)
    native_edge = np.asarray(native_edge, np.float32)
    native_reward = np.asarray(native_reward, np.float32)

    rng_pair = np.random.default_rng(seed ^ 39107)
    i, j = np.tril_indices(N, -1)
    valid = (j == 0) & role[i].any(-1)
    touched = native_edge[:, :, i, j].any(1)
    weight = (1 + 4 * touched.any(0) + 6 * (touched.any(0) != touched.all(0))) * valid
    pair = int(rng_pair.choice(len(i), p=weight / weight.sum()))

    edited = []
    for action in actions:
        sim = _PickingSim(seed, split)
        try:
            for act in prefix:
                sim.execute(act)
            sim.disable_object_contact((int(i[pair]), int(j[pair])))
            ticks = []
            sim.execute(action, on_tick=lambda y, e, r: ticks.append(y))
            edited.append(np.asarray(ticks, np.float32))
        finally:
            sim.close()

    native_off = (native_pose[..., :3] - np.asarray(edited, np.float32)[..., :3])[:, None]
    return dict(
        seed=seed, x=x, a=actions, role=role, goal=goal, fa=prefix[-1],
        fact=np.concatenate([f0[None], observed]), fe=factual_edge.max(0),
        traj=traj, contact=contact, rewards=rewards,
        geom_obj=geom_obj, parts_obj=parts_obj, part_mask_obj=part_mask_obj,
        native_pose=native_pose, native_edge=native_edge,
        native_reward=native_reward, native_off=native_off, pair=pair,
    )


# =============================================================================
# 2. PyMunk MultiPush2D (multi-body non-convex planar pushing & cascades)
# =============================================================================
def _pose2d(x_px, y_px, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        (x_px - 256.0) / 100.0, (y_px - 256.0) / 100.0, 0.0,
        c, s, 0.0,
        -s, c, 0.0,
    ], dtype=np.float32)


class _MultiPush2DSim:
    """PyMunk 2D multi-body planar non-convex pushing & chain-collision environment (N=6, D=9, A=7):
      nodes 0..k-1: movable 2D bodies (node 0 = non-convex M=2 L-block; nodes 1..k-1 = bars & squares)
                    with unobserved random masses in {1, 2, 5}, friction in {0.3, 0.7}, damping shift 0.15/0.20 -> 0.25
      node 5:       circular actuated pusher (actor)
      k = 3 or 4 in train/val/test; k = 5 in OOD transfer!
    """

    def __init__(self, seed, split):
        import pymunk

        self.pymunk = pymunk
        spec = PROTOCOL['new_benchmarks']['multipush2d']
        rng = np.random.default_rng(seed)
        counts = spec['transfer_bodies'] if split == 'transfer' else spec['train_bodies']
        self.k = int(counts[seed % len(counts)])
        damps = spec['transfer_damping'] if split == 'transfer' else spec['train_damping']
        self.damping = float(damps[(seed // 2) % len(damps)])

        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = self.damping
        self.disabled_pair = None
        self.tick_edges = np.zeros((N, N), np.float32)

        # Register universal collision handler tracking ALL object-object & pusher-object contacts
        def _pre_solve(arbiter, space, data):
            a_id = arbiter.shapes[0].collision_type
            b_id = arbiter.shapes[1].collision_type
            if self.disabled_pair is not None:
                p0, p1 = self.disabled_pair
                if (a_id == p0 and b_id == p1) or (a_id == p1 and b_id == p0):
                    return False
            if 0 <= a_id < N and 0 <= b_id < N and a_id != b_id:
                self.tick_edges[a_id, b_id] = 1.0
                self.tick_edges[b_id, a_id] = 1.0
            return True

        handler = self.space.add_default_collision_handler()
        handler.pre_solve = _pre_solve

        # Arena boundary walls (static, collision_type = 99 -> non-node containment at [20, 492])
        wall_pts = [((20, 20), (492, 20)), ((492, 20), (492, 492)),
                    ((492, 492), (20, 492)), ((20, 492), (20, 20))]
        for p1, p2 in wall_pts:
            seg = pymunk.Segment(self.space.static_body, p1, p2, 4.0)
            seg.elasticity = 0.2
            seg.friction = 0.5
            seg.collision_type = 99
            self.space.add(seg)

        self.bodies = []
        self.geom_obj = np.zeros((N, 6), np.float32)
        self.parts_obj = np.zeros((N, 2, 6), np.float32)
        self.part_mask_obj = np.zeros((N, 2), np.float32)
        self.role = roles(list(range(self.k)), [5], [])

        # Place k movable bodies in an interactive central cluster
        centers = []
        for idx in range(self.k):
            mass = float(rng.choice(spec['masses']))
            fric = float(rng.choice([0.35, 0.75]))
            elast = float(rng.choice([0.15, 0.45]))
            ang = float(rng.uniform(-math.pi, math.pi))
            for _ in range(200):
                if idx == 0:
                    cx, cy = float(rng.uniform(210, 302)), float(rng.uniform(210, 302))
                else:
                    # Cluster near previous bodies to encourage multi-hop cascades!
                    ref = centers[rng.integers(len(centers))]
                    r_off = float(rng.uniform(62, 108))
                    th = float(rng.uniform(-math.pi, math.pi))
                    cx = float(np.clip(ref[0] + r_off * math.cos(th), 95, 417))
                    cy = float(np.clip(ref[1] + r_off * math.sin(th), 95, 417))
                if all(math.hypot(cx - ox, cy - oy) >= 64.0 for ox, oy in centers):
                    break
            centers.append((cx, cy))

            if idx == 0:
                # Non-convex M=2 L-block: two orthogonal rectangular bars in body frame!
                # Part 0: horizontal arm [-30, 30] x [-12, 12]; Part 1: vertical arm [-30, -6] x [12, 42]
                b0 = (-30.0, -12.0, 30.0, 12.0)
                b1 = (-30.0, 12.0, -6.0, 42.0)
                # Shift vertices so CoM is at local origin (area-weighted)
                a0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
                a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                com_x = (a0 * 0.5 * (b0[0] + b0[2]) + a1 * 0.5 * (b1[0] + b1[2])) / (a0 + a1)
                com_y = (a0 * 0.5 * (b0[1] + b0[3]) + a1 * 0.5 * (b1[1] + b1[3])) / (a0 + a1)
                rects = [
                    (b0[0] - com_x, b0[1] - com_y, b0[2] - com_x, b0[3] - com_y),
                    (b1[0] - com_x, b1[1] - com_y, b1[2] - com_x, b1[3] - com_y),
                ]
                verts_list = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for (x0, y0, x1, y1) in rects]
                m0, m1 = mass * a0 / (a0 + a1), mass * a1 / (a0 + a1)
                mom = pymunk.moment_for_poly(m0, verts_list[0]) + pymunk.moment_for_poly(m1, verts_list[1])
                body = pymunk.Body(mass, mom)
                body.position = (cx, cy)
                body.angle = ang
                self.space.add(body)
                for vs in verts_list:
                    sh = pymunk.Poly(body, vs)
                    sh.friction = fric
                    sh.elasticity = elast
                    sh.collision_type = idx
                    self.space.add(sh)
                for pi_k, (x0, y0, x1, y1) in enumerate(rects):
                    self.parts_obj[idx, pi_k] = [x0 / 100.0, y0 / 100.0, -0.10, x1 / 100.0, y1 / 100.0, 0.10]
                    self.part_mask_obj[idx, pi_k] = 1.0
                self.geom_obj[idx] = [
                    min(rects[0][0], rects[1][0]) / 100.0, min(rects[0][1], rects[1][1]) / 100.0, -0.10,
                    max(rects[0][2], rects[1][2]) / 100.0, max(rects[0][3], rects[1][3]) / 100.0, 0.10,
                ]
            else:
                # Single-convex box or bar with varied aspect ratio
                if idx % 2 == 1:
                    w, h = float(rng.uniform(46, 62)), float(rng.uniform(22, 32))  # bar
                else:
                    s = float(rng.uniform(34, 46))
                    w, h = s, s  # square block
                mom = pymunk.moment_for_box(mass, (w, h))
                body = pymunk.Body(mass, mom)
                body.position = (cx, cy)
                body.angle = ang
                sh = pymunk.Poly.create_box(body, (w, h))
                sh.friction = fric
                sh.elasticity = elast
                sh.collision_type = idx
                self.space.add(body, sh)
                box6 = [-0.5 * w / 100.0, -0.5 * h / 100.0, -0.10, 0.5 * w / 100.0, 0.5 * h / 100.0, 0.10]
                self.geom_obj[idx] = box6
                self.parts_obj[idx, 0] = box6
                self.part_mask_obj[idx, 0] = 1.0
            self.bodies.append(body)

        # Node 5: circular kinematic/velocity-controlled pusher (radius 15px, exact Push-T style!)
        ang_p = float(rng.uniform(-math.pi, math.pi))
        px = float(np.clip(centers[0][0] + 85.0 * math.cos(ang_p), 50, 462))
        py = float(np.clip(centers[0][1] + 85.0 * math.sin(ang_p), 50, 462))
        self.pusher = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.pusher.position = (px, py)
        psh = pymunk.Circle(self.pusher, 15.0)
        psh.friction = 0.5
        psh.elasticity = 0.25
        psh.collision_type = 5
        self.space.add(self.pusher, psh)
        pbox = [-0.15, -0.15, -0.10, 0.15, 0.15, 0.10]
        self.geom_obj[5] = pbox
        self.parts_obj[5, 0] = pbox
        self.part_mask_obj[5, 0] = 1.0

        # Goal pose for node 0 (fixed per scene, used for universal reward readout)
        gx, gy = float(rng.uniform(130, 382)), float(rng.uniform(130, 382))
        self.goal = _pose2d(gx, gy, float(rng.uniform(-math.pi, math.pi)))

    def observe(self):
        x = np.zeros((N, D), np.float32)
        for idx, b in enumerate(self.bodies):
            x[idx] = _pose2d(b.position.x, b.position.y, b.angle)
        x[5] = _pose2d(self.pusher.position.x, self.pusher.position.y, 0.0)
        return x, self.goal.copy()

    def disable_object_contact(self, pair):
        self.disabled_pair = (int(pair[0]), int(pair[1]))

    def execute(self, action, on_tick=None):
        x0, _ = self.observe()
        node = int(action[:, 0].argmax())
        planned = x0[node, :3].copy()
        all_edges = np.zeros((N, N), np.float32)
        dt_sub = 1.0 / 100.0
        for d in (action[node, 1:4], action[node, 4:7]):
            waypoint = x0[node, :3] + d
            seg = planned.copy()
            for tick in range(4):
                planned = seg + (waypoint - seg) * ((tick + 1) / 4)
                tx = float(np.clip(planned[0] * 100.0 + 256.0, 36.0, 476.0))
                ty = float(np.clip(planned[1] * 100.0 + 256.0, 36.0, 476.0))
                self.tick_edges.fill(0.0)
                # 10 PyMunk substeps per tick (0.1s per tick, proportional PD tracking like Push-T!)
                for _ in range(10):
                    vx = (tx - self.pusher.position.x) * 14.0
                    vy = (ty - self.pusher.position.y) * 14.0
                    spd = math.hypot(vx, vy)
                    if spd > 420.0:
                        vx, vy = vx * 420.0 / spd, vy * 420.0 / spd
                    self.pusher.velocity = (vx, vy)
                    self.space.step(dt_sub)
                self.pusher.velocity = (0.0, 0.0)
                edge = self.tick_edges.copy()
                np.maximum(all_edges, edge, out=all_edges)
                obs, _ = self.observe()
                dist_goal = float(np.linalg.norm(obs[0, :2] - self.goal[:2]))
                r = float(np.exp(-0.5 * dist_goal))
                if on_tick is not None:
                    on_tick(obs, edge, r)
        return self.observe()[0], all_edges


def _multipush_actions(x, role, rng, count):
    """Sample diverse 2-waypoint pushing strokes aimed toward & through movable bodies in the cluster."""
    mov_ids = np.flatnonzero(role[:, 0] > 0.5)
    act_id = int(np.flatnonzero(role[:, 1] > 0.5)[0])
    p0 = x[act_id, :3]
    out = np.zeros((count, N, 7), np.float32)
    for b_i in range(count):
        target_id = int(rng.choice(mov_ids))
        tp = x[target_id, :3]
        to_obj = tp - p0
        dist = float(np.linalg.norm(to_obj[:2])) + 1e-6
        u = np.array([to_obj[0] / dist, to_obj[1] / dist, 0.0], np.float32)
        perp = np.array([-u[1], u[0], 0.0], np.float32)
        # Waypoint 1: approach & contact target body with small lateral offset for varied torque/deflection
        lat1 = float(rng.uniform(-0.35, 0.35))
        w1 = to_obj + lat1 * perp + float(rng.uniform(-0.15, 0.45)) * u
        # Waypoint 2: drive through in varied direction to trigger multi-body cascades!
        ang2 = float(rng.uniform(-1.1, 1.1))
        c2, s2 = math.cos(ang2), math.sin(ang2)
        dir2 = np.array([c2 * u[0] - s2 * u[1], s2 * u[0] + c2 * u[1], 0.0], np.float32)
        w2 = w1 + float(rng.uniform(0.75, 1.85)) * dir2
        w1[2] = 0.0
        w2[2] = 0.0
        out[b_i, act_id, 0] = 1.0
        out[b_i, act_id, 1:4] = np.clip(w1, -2.5, 2.5)
        out[b_i, act_id, 4:7] = np.clip(w2, -2.5, 2.5)
    return out


def collect_multipush2d(seed, split):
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
        sim = _MultiPush2DSim(seed, split)
        if branch == 0:
            for _ in range(1 + seed % 2):
                f0, goal = sim.observe()
                prefix.append(_multipush_actions(f0, sim.role, rng, 1)[0])
                (observed, factual_edge, _), _ = record(sim, prefix[-1])
            x, goal = sim.observe()
            role = sim.role.copy()
            geom_obj = sim.geom_obj.copy()
            parts_obj = sim.parts_obj.copy()
            part_mask_obj = sim.part_mask_obj.copy()
            actions = _multipush_actions(x, role, rng, PROTOCOL['branches'])
        else:
            for act in prefix:
                sim.execute(act)
            if not np.allclose(sim.observe()[0], x, atol=1e-4):
                raise RuntimeError(f'multipush2d {seed}: factual replay diverged')
        branches.append(record(sim, actions[branch]))

    coarse, traces = zip(*branches)
    traj, contact, rewards = map(np.stack, zip(*coarse))
    native_pose, native_edge, native_reward = zip(*(zip(*ticks) for ticks in traces))
    native_pose = np.asarray(native_pose, np.float32)
    native_edge = np.asarray(native_edge, np.float32)
    native_reward = np.asarray(native_reward, np.float32)

    rng_pair = np.random.default_rng(seed ^ 39207)
    i, j = np.tril_indices(N, -1)
    valid = (role[i].any(-1) & role[j].any(-1)) & ((role[i, 0] > 0.5) | (role[j, 0] > 0.5))
    touched = native_edge[:, :, i, j].any(1)
    weight = (1 + 4 * touched.any(0) + 6 * (touched.any(0) != touched.all(0))) * valid
    pair = int(rng_pair.choice(len(i), p=weight / weight.sum()))

    edited = []
    for action in actions:
        sim = _MultiPush2DSim(seed, split)
        for act in prefix:
            sim.execute(act)
        sim.disable_object_contact((int(i[pair]), int(j[pair])))
        ticks = []
        sim.execute(action, on_tick=lambda y, e, r: ticks.append(y))
        edited.append(np.asarray(ticks, np.float32))

    native_off = (native_pose[..., :3] - np.asarray(edited, np.float32)[..., :3])[:, None]
    return dict(
        seed=seed, x=x, a=actions, role=role, goal=goal, fa=prefix[-1],
        fact=np.concatenate([f0[None], observed]), fe=factual_edge.max(0),
        traj=traj, contact=contact, rewards=rewards,
        geom_obj=geom_obj, parts_obj=parts_obj, part_mask_obj=part_mask_obj,
        native_pose=native_pose, native_edge=native_edge,
        native_reward=native_reward, native_off=native_off, pair=pair,
    )


def _worker(item):
    domain, seed, split = item
    return collect_picking(seed, split) if domain == 'picking' else collect_multipush2d(seed, split)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('domain', choices=('picking', 'multipush2d'))
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--splits', nargs='+', default=['train', 'val', 'test', 'transfer'])
    args = p.parse_args()

    DATA_S9.mkdir(parents=True, exist_ok=True)
    NATIVE_S9.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        spec = PROTOCOL['splits'][split]
        n = spec[args.domain]
        base = spec['base'] + (10000 if args.domain == 'multipush2d' else 0)
        items = [(args.domain, base + k, split) for k in range(n)]
        with mp.Pool(args.workers, maxtasksperchild=24) as pool:
            rows = pool.map(_worker, items, chunksize=2)

        main_fields = ['seed', 'x', 'a', 'role', 'goal', 'fa', 'fact', 'fe', 'traj', 'contact',
                       'rewards', 'geom_obj', 'parts_obj', 'part_mask_obj']
        nat_fields = ['seed', 'native_pose', 'native_edge', 'native_reward', 'native_off', 'pair']
        np.savez_compressed(DATA_S9 / f'{args.domain}-{split}.npz',
                            **{k: np.asarray([r[k] for r in rows]) for k in main_fields})
        np.savez_compressed(NATIVE_S9 / f'{args.domain}-{split}.npz',
                            **{k: np.asarray([r[k] for r in rows]) for k in nat_fields})
        c_rate = float(np.mean([r['contact'].max() > 0 for r in rows]))
        e_mag = float(np.sqrt(np.mean([np.square(r['native_off']).mean() for r in rows])))
        print(f'suite9 {args.domain:12s} {split:8s} n={len(rows)} contact_rate={c_rate:.3f} edit_rms={e_mag:.4f}', flush=True)


if __name__ == '__main__':
    main()
