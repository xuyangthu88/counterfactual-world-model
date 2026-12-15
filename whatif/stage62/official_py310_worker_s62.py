"""Stage 62 Fixed Py3.10 Worker — Exact Agent-Block Contact Filtering on PushT (Excludes Wall Collisions).

Fixes Audit Bug #1 cleanly without modifying Stage 59 files:
  - In upstream `diffusion_policy.env.pusht.pusht_env.PushTEnv`, `env.n_contact_points` increments on
    ANY collision between collision_type 0 shapes (including agent-wall and block-wall!).
  - This Stage 62 worker attaches a `post_solve` wrapper after EVERY `reset()` and `restore()` so
    `_s62_agent_block_contacts` counts ONLY `{env.agent, env.block}` collisions (wall hits excluded!).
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
from whatif.stage59.official_py310_worker_s59 import OfficialPy310InstanceS59, _query_py310_gt_contact


def attach_pusht_agent_block_contact_hook(env):
    """Attach non-intrusive post_solve wrapper counting ONLY `agent <-> block` contacts (excludes walls)."""
    orig_post_solve = env.collision_handeler.post_solve
    env._s62_agent_block_contacts = 0
    env._s62_wall_contacts = 0

    def _filtered_post_solve(arbiter, space, data):
        shapes = arbiter.shapes
        if len(shapes) >= 2:
            b0, b1 = shapes[0].body, shapes[1].body
            if (b0 is env.agent and b1 is env.block) or (b0 is env.block and b1 is env.agent):
                env._s62_agent_block_contacts += len(arbiter.contact_point_set.points)
            else:
                env._s62_wall_contacts += len(arbiter.contact_point_set.points)
        if orig_post_solve is not None:
            return orig_post_solve(arbiter, space, data)
        return True

    env.collision_handeler.post_solve = _filtered_post_solve


def _query_py310_gt_contact_s62(domain, env):
    """Exact simulator ground-truth undirected contact matrix `(7, 7)` (PushT wall hits excluded)."""
    if domain == 'pusht':
        cmat = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
        if int(getattr(env, '_s62_agent_block_contacts', 0)) > 0:
            cmat[0, 1] = 1.0
            cmat[1, 0] = 1.0
        return cmat
    return _query_py310_gt_contact(domain, env)


class OfficialPy310InstanceS62(OfficialPy310InstanceS59):
    """Stage 62 Py3.10 Worker: identical physics/observations/rewards to S59, exact agent-block PushT contacts."""

    def reset(self, domain, seed, frameskip=5):
        out = super().reset(domain, seed, frameskip=frameskip)
        if domain == 'pusht':
            attach_pusht_agent_block_contact_hook(self.env)
        return out

    def restore(self, snap):
        super().restore(snap)
        if self.domain == 'pusht':
            # `OfficialPy310InstanceS54.restore` calls `env._setup()`, which recreates `collision_handeler`!
            attach_pusht_agent_block_contact_hook(self.env)

    def _step_official_once(self, norm_action_block):
        if self.domain != 'pusht':
            return super()._step_official_once(norm_action_block)
        a_blk = self._unpack_block(norm_action_block)
        tot_r, last_frac, last_succ, sub_any_succ = 0.0, 0.0, 0.0, 0.0
        done_native = False
        exec_len = 0
        o = self._last_obs
        ent = None
        sub_xs = []
        gt_c = np.zeros((N_SLOTS_S57, N_SLOTS_S57), dtype=np.float32)
        for si in range(self.frameskip):
            a_n = a_blk[si]
            a_env = (a_n + 1.0) * 0.5 * 512.0
            self.env._s62_agent_block_contacts = 0
            self.env._s62_wall_contacts = 0
            o_raw, r, d, _inf = self.env.step(a_env)
            exec_len += 1
            o = np.asarray(o_raw, dtype=np.float32)
            tot_r += float(r)
            last_frac = float(r)
            last_succ = float(bool(d))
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
        return o, tot_r, done_native, last_frac, last_succ, sub_any_succ, exec_len, ent, np.stack(sub_xs, axis=0), gt_c


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS62()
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
        else:
            raise ValueError(f'Unknown cmd={cmd}')
        data = pickle.dumps(_to_plain(res), protocol=4)
        real_out.write(struct.pack('!I', len(data)))
        real_out.write(data)
        real_out.flush()
    real_out.close()


if __name__ == '__main__':
    main()
