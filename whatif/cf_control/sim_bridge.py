"""PyTorch-side parallel real-simulator bridge spawning persistent /tmp/whatif-push-venv workers.

Provides a fast, clean VectorControlEnv supporting batched reset/step across ALL 9 benchmarks
and direct tensor packaging compatible with DirectedNeuralOpWhatIf, NeuralOpWhatIf, PETS, & CoPhyNet.
"""
import os
import pickle
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT

SIM_PYTHON = '/tmp/whatif-push-venv/bin/python'

# Exact world-model window timing templates (verified against load_9 across all 9 domains)
_ACT_TIMING = dict(
    widths=np.array([1.0, 1.0, 2.0, 2.0, 2.0], np.float32),
    native_widths=np.ones(8, np.float32),
    nominal_widths=np.array([1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], np.float32),
    end_idx=np.array([0, 1, 3, 5, 7], np.int64),
    window=np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1],
    ], dtype=bool),
)

_RETRO_TIMING = dict(
    widths=np.array([6.0, 6.0, 6.0, 6.0, 6.0], np.float32),
    native_widths=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 6.0, 6.0, 6.0], np.float32),
    nominal_widths=np.full(11, 6.0, np.float32),
    end_idx=np.array([5, 7, 8, 9, 10], np.int64),
    window=np.array([
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    ], dtype=bool),
)


def _send(proc, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    proc.stdin.write(struct.pack('!I', len(data)))
    proc.stdin.write(data)
    proc.stdin.flush()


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


def _recv(proc):
    hdr = _read_exact(proc.stdout, 4)
    if hdr is None:
        raise RuntimeError('Simulator worker exited unexpectedly.')
    n = struct.unpack('!I', hdr)[0]
    buf = _read_exact(proc.stdout, n)
    if buf is None:
        raise RuntimeError('Simulator worker truncated message.')
    return pickle.loads(buf)


class VectorControlEnv:
    """Persistent pool of real simulator workers with batched reset/step."""

    def __init__(self, num_envs=16):
        self.num_envs = int(num_envs)
        env = dict(
            os.environ,
            PYTHONPATH=f"{ROOT / 'work/stage7/upstream/pusht'}{os.pathsep}{ROOT}",
            OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',
            SDL_VIDEODRIVER='dummy',
            PYGAME_HIDE_SUPPORT_PROMPT='1',
        )
        self.procs = [
            subprocess.Popen(
                [SIM_PYTHON, '-u', '-m', 'whatif.cf_control.sim_worker'],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                cwd=str(ROOT),
            )
            for _ in range(self.num_envs)
        ]

    def reset_batch(self, domain, split, seeds):
        assert len(seeds) <= self.num_envs
        n = len(seeds)
        for i in range(n):
            _send(self.procs[i], ('reset', domain, split, int(seeds[i])))
        return [_recv(self.procs[i]) for i in range(n)]

    def step_batch(self, actions_np):
        n = len(actions_np)
        assert n <= self.num_envs
        for i in range(n):
            _send(self.procs[i], ('step', np.asarray(actions_np[i], dtype=np.float32).tolist()))
        return [_recv(self.procs[i]) for i in range(n)]

    def close(self):
        for p in self.procs:
            try:
                _send(p, ('quit',))
                p.wait(timeout=3)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self.procs = []


def pack_obs_batch(obs_list, device):
    """Stack list of obs dicts from VectorControlEnv into GPU tensors."""
    b = len(obs_list)
    is_retro = bool(obs_list[0]['is_retro'])
    tm = _RETRO_TIMING if is_retro else _ACT_TIMING

    def stk(key, dtype=torch.float32):
        return torch.as_tensor(np.stack([o[key] for o in obs_list], axis=0), device=device, dtype=dtype)

    out = dict(
        domain=obs_list[0]['domain'],
        is_retro=is_retro,
        x=stk('x'),                         # (B, N, 9)
        fact=stk('fact'),                   # (B, 6, N, 9)
        fa=stk('fa'),                       # (B, N, 7)
        role=stk('role'),                   # (B, N, 3)
        goal=stk('goal'),                   # (B, 9)
        geom=stk('geom'),                   # (B, N, 6)
        parts=stk('parts'),                 # (B, N, 2, 6)
        part_mask=stk('part_mask'),         # (B, N, 2)
        ctrl_mask=stk('ctrl_mask'),         # (B, N)
        coll_mask=stk('coll_mask'),         # (B, N)
        act_scale=stk('act_scale'),         # (B, 6)
        target_idx=torch.tensor([o['target_idx'] for o in obs_list], device=device, dtype=torch.long),
        init_dist=torch.tensor([o['init_dist'] for o in obs_list], device=device, dtype=torch.float32),
        widths=torch.as_tensor(tm['widths'], device=device)[None].expand(b, -1).contiguous(),
        native_widths=torch.as_tensor(tm['native_widths'], device=device)[None].expand(b, -1).contiguous(),
        nominal_widths=torch.as_tensor(tm['nominal_widths'], device=device)[None].expand(b, -1).contiguous(),
        end_idx=torch.as_tensor(tm['end_idx'], device=device, dtype=torch.long)[None].expand(b, -1).contiguous(),
        window=torch.as_tensor(tm['window'], device=device, dtype=torch.bool)[None].expand(b, -1, -1).contiguous(),
    )
    if is_retro:
        out['off'] = torch.zeros((b, 1), device=device)  # marks retrospective format for CoPhyNet
    return out


def make_wm_query(obs_batch, actions):
    """Build exact world-model input dictionary `d` for candidate actions `actions: (B, K, N, 7)`.

    Handles BOTH actuated domains (reset=0) and retrospective intervention domains
    (reset shifts perturbed object's x0 position by action[..., 1:4], matching data collection!).
    """
    b, k, n, _ = actions.shape
    reset = torch.zeros((b, k, n, 9), device=actions.device, dtype=actions.dtype)
    if obs_batch['is_retro']:
        active = (actions[..., 0] > 0.5).to(actions.dtype)[..., None]
        reset[..., :3] = active * actions[..., 1:4]
    d = dict(obs_batch, a=actions, reset=reset)
    return d


def universal_utility_torch(obs_batch, pred_end_pose):
    """Exact differentiable PyTorch mirror of `_universal_reward` for world-model scoring.

    obs_batch: dict from pack_obs_batch
    pred_end_pose: (B, K, N, 9) or (B, K, N, 3) predicted endpoint positions
    Returns:
      utility: (B, K), d_prev: (B, 1), d_next: (B, K), coll: (B, K)
    """
    b, k, n = pred_end_pose.shape[:3]
    row = torch.arange(b, device=pred_end_pose.device)
    t_idx = obs_batch['target_idx']
    ref_x = obs_batch['fact'][:, -1] if obs_batch['is_retro'] else obs_batch['x']  # (B, N, 9)
    prev_pos = ref_x[..., :3]                                                      # (B, N, 3)
    goal_pos = obs_batch['goal'][:, :3]                                            # (B, 3)

    d_prev = (prev_pos[row, t_idx] - goal_pos).norm(dim=-1, keepdim=True)          # (B, 1)
    pred_tgt = pred_end_pose[row[:, None], torch.arange(k, device=pred_end_pose.device)[None], t_idx[:, None], :3]
    d_next = (pred_tgt - goal_pos[:, None]).norm(dim=-1)                           # (B, K)
    progress = d_prev - d_next
    prox = 0.25 * torch.exp(-d_next)

    disp = (pred_end_pose[..., :3] - prev_pos[:, None]).norm(dim=-1)               # (B, K, N)
    coll = (disp * obs_batch['coll_mask'][:, None]).sum(dim=-1)                    # (B, K)
    util = progress + prox - 0.12 * coll
    return util, d_prev, d_next, coll
