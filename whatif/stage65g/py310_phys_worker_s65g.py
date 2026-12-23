"""Stage 65g Py3.10 Worker with Persistent Episode-Level Physics Overrides (CausalWorld + PushT).

Fixes BOTH critical subtle physics requirements cleanly without modifying any Stage 63/65e files:
  1. CausalWorld (`cw_pushing`, `cw_picking`, `cw_stacking2`): updates passive block `mass`,
     explicit proportional `localInertiaDiagonal = orig_inertia * mass_scale`, and block + floor
     `lateralFriction = orig_fric * friction_scale`. Verified preserved across PyBullet `saveState`/`restoreState`.
  2. PushT (`pusht`): updates `block.mass`, `block.moment = orig_moment * mass_scale * moment_ratio`,
     and `shape.friction = pusht_friction` on block & agent shapes, AND overrides `restore()` so that
     after `super().restore()` rebuilds the Pymunk space, the active episode's PushT physics override
     is IMMEDIATELY re-applied — guaranteeing 100% persistence across factual & counterfactual sibling branches!
"""
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.stage54.official_py310_worker_s54 import _read_exact, _to_plain
from whatif.stage63.official_py310_worker_s63 import OfficialPy310InstanceS63


class OfficialPy310PhysInstanceS65G(OfficialPy310InstanceS63):
    def __init__(self):
        super().__init__()
        self._orig_phys = None
        self._active_override = None

    def reset(self, domain, seed, frameskip=5):
        self._active_override = None
        res = super().reset(domain, seed, frameskip=frameskip)
        self._capture_orig_phys()
        return res

    def _capture_orig_phys(self):
        if self.env is None:
            self._orig_phys = None
            return
        if self.domain == 'pusht':
            self._orig_phys = dict(
                mass=float(self.env.block.mass),
                moment=float(self.env.block.moment),
                damping=float(self.env.space.damping),
                block_fric=float(list(self.env.block.shapes)[0].friction),
                agent_fric=float(list(self.env.agent.shapes)[0].friction),
            )
        elif self.domain.startswith('cw_'):
            import pybullet as p
            from causal_world.configs.world_constants import WorldConstants
            cid = self.env._pybullet_client_full_id
            bids = [int(o._block_ids[0]) for o in self.env._stage._rigid_objects.values()]
            b_dyn = {}
            for bid in bids:
                info = p.getDynamicsInfo(bid, -1, physicsClientId=cid)
                b_dyn[bid] = dict(
                    mass=float(info[0]),
                    fric=float(info[1]),
                    inertia=[float(v) for v in info[2]],
                )
            floor_id = int(WorldConstants.FLOOR_ID)
            floor_info = p.getDynamicsInfo(floor_id, -1, physicsClientId=cid)
            self._orig_phys = dict(blocks=b_dyn, floor_id=floor_id, floor_fric=float(floor_info[1]))
        else:
            self._orig_phys = None

    def _apply_pusht_phys_inplace(self):
        if self.domain != 'pusht' or self._orig_phys is None or self._active_override is None:
            return
        ms, _fs, mom_ratio, pt_fric = self._active_override
        self.env.block.mass = float(self._orig_phys['mass'] * ms)
        self.env.block.moment = float(self._orig_phys['moment'] * ms * mom_ratio)
        for s in self.env.block.shapes:
            s.friction = float(pt_fric)
        for s in self.env.agent.shapes:
            s.friction = float(pt_fric)

    def restore(self, snap):
        super().restore(snap)
        # Critical fix: PushT `restore()` calls `_set_state()` -> `_setup()` which recreates Pymunk bodies/shapes!
        # Immediately re-apply active episode physics override so ALL sibling branches share identical physics!
        if self.domain == 'pusht' and self._active_override is not None:
            self._apply_pusht_phys_inplace()

    def set_physics_override(
        self,
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
        moment_ratio: float = 1.0,
        pusht_friction: float = 0.0,
    ):
        if self._orig_phys is None:
            self._capture_orig_phys()
        ms = float(mass_scale)
        fs = float(friction_scale)
        mr = float(moment_ratio)
        pf = float(pusht_friction)
        assert ms > 0.0 and fs > 0.0 and mr > 0.0 and pf >= 0.0, (
            f'Invalid physics override: ms={ms}, fs={fs}, mr={mr}, pf={pf}'
        )
        self._active_override = (ms, fs, mr, pf)

        if self.domain == 'pusht':
            self._apply_pusht_phys_inplace()
            return self.readback_physics()

        if self.domain.startswith('cw_'):
            import pybullet as p
            cid = self.env._pybullet_client_full_id
            floor_id = int(self._orig_phys['floor_id'])
            for bid, orig in self._orig_phys['blocks'].items():
                scaled_inertia = [float(v * ms) for v in orig['inertia']]
                p.changeDynamics(
                    bid, -1,
                    mass=float(orig['mass'] * ms),
                    localInertiaDiagonal=scaled_inertia,
                    lateralFriction=float(orig['fric'] * fs),
                    physicsClientId=cid,
                )
            p.changeDynamics(
                floor_id, -1,
                lateralFriction=float(self._orig_phys['floor_fric'] * fs),
                physicsClientId=cid,
            )
            return self.readback_physics()

        raise ValueError(f'Unsupported py310 domain={self.domain}')

    def readback_physics(self):
        if self.domain == 'pusht':
            return dict(
                domain='pusht',
                mass=float(self.env.block.mass),
                moment=float(self.env.block.moment),
                block_fric=float(list(self.env.block.shapes)[0].friction),
                agent_fric=float(list(self.env.agent.shapes)[0].friction),
                damping=float(self.env.space.damping),
            )
        if self.domain.startswith('cw_'):
            import pybullet as p
            cid = self.env._pybullet_client_full_id
            floor_id = int(self._orig_phys['floor_id'])
            rb_blocks = {}
            for bid in self._orig_phys['blocks']:
                rb = p.getDynamicsInfo(bid, -1, physicsClientId=cid)
                rb_blocks[int(bid)] = dict(
                    mass=float(rb[0]),
                    fric=float(rb[1]),
                    inertia=[float(v) for v in rb[2]],
                )
            rb_floor = p.getDynamicsInfo(floor_id, -1, physicsClientId=cid)
            return dict(
                domain=self.domain,
                floor_id=floor_id,
                blocks=rb_blocks,
                floor_fric=float(rb_floor[1]),
            )
        return {}


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310PhysInstanceS65G()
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
            inst.restore(msg[1])
            res = True
        elif cmd == 'set_physics_override':
            res = inst.set_physics_override(float(msg[1]), float(msg[2]), float(msg[3]), float(msg[4]))
        elif cmd == 'readback_physics':
            res = inst.readback_physics()
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
