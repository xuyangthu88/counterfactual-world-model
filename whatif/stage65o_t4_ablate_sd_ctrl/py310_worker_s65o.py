"""Stage 65o Py3.10 Worker (`py310_worker_s65o.py`).

Cleanly subclasses Stage 65m's `OfficialPy310InstanceS65M` (WITHOUT touching Stage 65m!) to add:
  - Authentic official PushT human demonstration state-setting (`pusht_set_state_wide`) & native 1-step
    stepping (`pusht_step_native1_wide`) WITH full wide-physics persistence AND bit-exact replay snapshot/restore
    (`pusht_demo_exact_replay`) so all 3 counterfactual sibling forks share the EXACT same Pymunk root state,
    Chipmunk contact solver cache, AND episode wide-physics parameters!
  - All existing Stage 65m CausalWorld official expert commands (`init_cw_official_grasping`,
    `cw_official_grasping_block`, `generate_cw_official_ppo2_ee_plan`, `reset_s65m`, `set_physics_override`).
"""
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.stage54.official_py310_worker_s54 import _read_exact, _to_plain
from whatif.stage57.official_py310_worker_s57 import pack_py310_pure_graph_nodes
from whatif.stage62.official_py310_worker_s62 import (
    _query_py310_gt_contact_s62,
    attach_pusht_agent_block_contact_hook,
)
from whatif.stage65m_seven.py310_cw_official_worker_s65m import OfficialPy310InstanceS65M


class OfficialPy310InstanceS65O(OfficialPy310InstanceS65M):
    """Extends Stage 65m Py3.10 worker with bit-exact official PushT demo replay + wide physics snapshot/restore."""

    def __init__(self):
        super().__init__()
        self._pusht_demo_mode = False
        self._pusht_demo_init_state = None
        self._pusht_demo_native_actions = []

    def reset(self, domain, seed, frameskip=5):
        self._pusht_demo_mode = False
        self._pusht_demo_init_state = None
        self._pusht_demo_native_actions = []
        return super().reset(domain, seed, frameskip=frameskip)

    def pusht_reset_demo_with_physics(self, state_5d, phys_tuple, frameskip=5):
        """Fresh `reset('pusht', seed=0)` -> `_set_state(state_5d)` -> apply wide physics -> ZERO cross-episode bleed!"""
        super().reset('pusht', seed=0, frameskip=int(frameskip))
        s5 = np.asarray(state_5d, dtype=np.float32).copy()
        self.env._set_state(s5)
        attach_pusht_agent_block_contact_hook(self.env)
        self._capture_orig_phys()
        ms, fs, mr, pf = [float(v) for v in phys_tuple]
        rb = self.set_physics_override(fs, ms, mr, pf)
        self._pusht_demo_mode = True
        self._pusht_demo_init_state = s5
        self._pusht_demo_native_actions = []
        self._pusht_init_override = (ms, fs, mr, pf)

        o = np.asarray(self.env._get_obs(), dtype=np.float32)
        ent = pack_py310_pure_graph_nodes('pusht', o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        self.step_count = 0
        return dict(obs=o, phys_readback=rb, **ent)

    def pusht_step_native1_wide(self, a_env_2d):
        """Step PushT by 1 native tick with official action in pixel space `[0, 512]` while recording exact replay log."""
        a_np = np.asarray(a_env_2d, dtype=np.float32).copy()
        self.env._s62_agent_block_contacts = 0
        self.env._s62_wall_contacts = 0
        o_raw, r, d, _inf = self.env.step(a_np)
        if self._pusht_demo_mode:
            self._pusht_demo_native_actions.append(a_np)
        o = np.asarray(o_raw, dtype=np.float32)
        ent = pack_py310_pure_graph_nodes('pusht', o, env=self.env)
        gt_c = _query_py310_gt_contact_s62('pusht', self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        return dict(obs=o, reward=float(r), done=bool(d), gt_contact=gt_c, **ent)

    def snapshot(self):
        if self.domain == 'pusht' and self._pusht_demo_mode:
            return dict(
                pusht_demo_exact_replay=True,
                frameskip=int(self.frameskip),
                init_state=self._pusht_demo_init_state.copy(),
                init_override=self._pusht_init_override,
                active_override=self._active_override,
                native_actions=[a.copy() for a in self._pusht_demo_native_actions],
                step_count=int(self.step_count),
            )
        return super().snapshot()

    def restore(self, snap):
        if isinstance(snap, dict) and snap.get('pusht_demo_exact_replay'):
            super().reset('pusht', seed=0, frameskip=int(snap['frameskip']))
            s5 = np.asarray(snap['init_state'], dtype=np.float32).copy()
            self.env._set_state(s5)
            attach_pusht_agent_block_contact_hook(self.env)
            self._capture_orig_phys()
            self._pusht_demo_mode = True
            self._pusht_demo_init_state = s5
            self._pusht_demo_native_actions = []
            self._pusht_init_override = snap['init_override']
            if snap['init_override'] is not None:
                ms, fs, mr, pf = snap['init_override']
                super().set_physics_override(fs, ms, mr, pf)
            for a_n in snap['native_actions']:
                self.env._s62_agent_block_contacts = 0
                self.env._s62_wall_contacts = 0
                o_raw, _, _, _ = self.env.step(a_n)
                self._pusht_demo_native_actions.append(a_n.copy())
            if snap['active_override'] is not None and snap['active_override'] != snap['init_override']:
                ms, fs, mr, pf = snap['active_override']
                super().set_physics_override(fs, ms, mr, pf)
            o = np.asarray(self.env._get_obs(), dtype=np.float32)
            ent = pack_py310_pure_graph_nodes('pusht', o, env=self.env)
            self._last_obs = o
            self._prev_x_pos = ent['x'][:, :3].copy()
            self.step_count = int(snap['step_count'])
            return
        super().restore(snap)


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS65O()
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
        elif cmd == 'pusht_reset_demo_with_physics':
            res = inst.pusht_reset_demo_with_physics(msg[1], msg[2], msg[3])
        elif cmd == 'pusht_step_native1_wide':
            res = inst.pusht_step_native1_wide(msg[1])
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
