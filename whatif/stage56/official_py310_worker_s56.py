"""Persistent Python-3.10 Official-API Worker for PushT & CausalWorld (Stage 56 True Multi-Action Blocks).

Upgrades Stage 54/55 worker cleanly without modifying `whatif/stage54/`:
  - Accepts full action blocks `(frameskip, act_dim)` (or flat `(frameskip * act_dim,)`) on every
    `step()` and `rollout_fork_trajectories()` call!
  - On `pusht` (`frameskip = 5, act_dim = 2 -> m = 10`): executes the 5 INDEPENDENT sequential 2D
    actions `[a_0, a_1, a_2, a_3, a_4]` inside the 5-step block (breaking immediately on `done=True`!),
    matching `galilai-group/stable-worldmodel@21446f1e/policy.py:517-527` & `arXiv:2611.28350` Tab. 1 (`m=10`)!
  - On `cw_*` (`skip_frame = 50, frameskip = 1, act_dim = 9 -> m = 9`): executes 1 single official
    `env.step(a_0)` per step (exact 1:1 parity with Stage 54/55).
"""
import os
import pickle
import struct
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from whatif.stage54.official_py310_worker_s54 import (
    N_SLOTS,
    STATE_DIM_S54,
    OfficialPy310InstanceS54,
    _read_exact,
    _to_plain,
)


class OfficialPy310InstanceS56(OfficialPy310InstanceS54):
    """Official PushT & CausalWorld instance executing true sequential `(frameskip, act_dim)` action blocks."""

    def _unpack_block(self, norm_action_block):
        adim = 2 if self.domain == 'pusht' else 9
        a = np.asarray(norm_action_block, dtype=np.float32)
        if a.ndim == 1:
            if a.size == self.frameskip * adim:
                a = a.reshape(self.frameskip, adim)
            else:
                raise ValueError(
                    f'Strict Stage 56 multi-action block required: expected flat size {self.frameskip * adim} '
                    f'for {self.domain} (F={self.frameskip}, d={adim}), got {a.shape}'
                )
        elif a.ndim == 2:
            assert a.shape == (self.frameskip, adim), f'Expected {(self.frameskip, adim)}, got {a.shape}'
        else:
            raise ValueError(f'Invalid action block ndim={a.ndim}')
        return np.clip(a, -1.0, 1.0)

    def _step_official_once(self, norm_action_block):
        a_blk = self._unpack_block(norm_action_block)  # (frameskip, act_dim)
        tot_r, last_r, last_frac, last_succ = 0.0, 0.0, 0.0, 0.0
        done_native = False
        o = self._last_obs
        for si in range(self.frameskip):
            a_n = a_blk[si]
            if self.domain == 'pusht':
                a_env = (a_n + 1.0) * 0.5 * 512.0
            else:
                a_env = a_n.astype(np.float64)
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
                if self.domain == 'pusht':
                    break
        ent = self._pusht_obs_to_entities(o) if self.domain == 'pusht' else self._cw_obs_to_entities(o)
        self._last_obs = o
        self._prev_x_pos = ent['x'][:, :3].copy()
        off_r = last_r if self.domain == 'pusht' else tot_r
        return o, off_r, done_native, last_frac, last_succ, ent

    def rollout_fork_trajectories(self, norm_seqs_khfa):
        """Exact deterministic multi-step counterfactual fork rollout `(K, H, F, act_dim)` from current state!"""
        snap = self.snapshot()
        seqs = np.asarray(norm_seqs_khfa, dtype=np.float32)
        k_cnt, h_len = seqs.shape[:2]
        obs_dim = len(self._last_obs)
        obs_out = np.zeros((k_cnt, h_len, obs_dim), dtype=np.float32)
        ent_out = np.zeros((k_cnt, h_len, N_SLOTS, STATE_DIM_S54), dtype=np.float32)
        rew_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        frac_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        succ_out = np.zeros((k_cnt, h_len), dtype=np.float32)
        for ki in range(k_cnt):
            self.restore(snap)
            for ti in range(h_len):
                o, off_r, _, frac, succ, ent = self._step_official_once(seqs[ki, ti])
                obs_out[ki, ti] = o
                ent_out[ki, ti] = ent['x']
                rew_out[ki, ti] = off_r
                frac_out[ki, ti] = frac
                succ_out[ki, ti] = succ
        self.restore(snap)
        return obs_out, ent_out, rew_out, frac_out, succ_out


def main():
    comm_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(comm_fd, 'wb')
    sys.stdout = sys.stderr
    inst = OfficialPy310InstanceS56()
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
