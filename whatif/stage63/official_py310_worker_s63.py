"""Stage 63 Py3.10 Worker: Official PushT Exact State Replay + Wall-Free Contact Hook (`OfficialPy310InstanceS63`).

Subclasses Stage 62's `OfficialPy310InstanceS62` (wall-free `agent <-> block` contact hook on PushT +
official `CausalWorld(skip_frame=10)`) and adds `pusht_set_state` + `pusht_step_native1` so official
Diffusion Policy `pusht_cchi_v7_replay.zarr` demonstrations replay frame-by-frame to `< 3e-4 px` with
exact live Pymunk velocities before snapshot/fork!
"""
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.stage54.official_py310_worker_s54 import _read_exact, _to_plain
from whatif.stage57.official_py310_worker_s57 import N_SLOTS_S57, pack_py310_pure_graph_nodes
from whatif.stage62.official_py310_worker_s62 import (
    OfficialPy310InstanceS62,
    _query_py310_gt_contact_s62,
    attach_pusht_agent_block_contact_hook,
)


class OfficialPy310InstanceS63(OfficialPy310InstanceS62):
    def pusht_set_state(self, state_5d):
        if self.domain != 'pusht' or self.env is None:
            self.reset('pusht', seed=0, frameskip=5)
        self.env._set_state(np.asarray(state_5d, dtype=np.float32))
        attach_pusht_agent_block_contact_hook(self.env)
        o = np.asarray(self.env._get_obs(), dtype=np.float32)
        ent = pack_py310_pure_graph_nodes('pusht', o, env=self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        self.step_count = 0
        return dict(obs=o, **ent)

    def pusht_step_native1(self, a_env_2d):
        self.env._s62_agent_block_contacts = 0
        self.env._s62_wall_contacts = 0
        o_raw, r, d, _inf = self.env.step(np.asarray(a_env_2d, dtype=np.float32))
        o = np.asarray(o_raw, dtype=np.float32)
        ent = pack_py310_pure_graph_nodes('pusht', o, env=self.env)
        gt_c = _query_py310_gt_contact_s62('pusht', self.env)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        return dict(obs=o, reward=float(r), done=bool(d), gt_contact=gt_c, **ent)


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS63()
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
        elif cmd == 'pusht_set_state':
            res = inst.pusht_set_state(msg[1])
        elif cmd == 'pusht_step_native1':
            res = inst.pusht_step_native1(msg[1])
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
