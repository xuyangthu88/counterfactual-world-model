"""Stage 65m Unified Trainer, Pools, CUDA-Graph Engine, and Pre-Launch Verifier for Tasks 3, 4, 5, and 7.

Covers all world-model training arms (seed=6501, 20k primary budget, eff_bs=128):
  - **Task 3 Arms (Wide-Physics 5x, 327,680 roots = 40,960/domain x 8, 2-step history)**:
      * `t3_base_combo_wide5x_20k`  : Matched baseline (`b1_s65h_combo` unmodified on wide-5x, `L_abduct=0.0`).
      * `t3_actor_substep_abd_20k`  : Task 3 primary (`b1_s65h_combo` + actor-aware `use_graph_hist_abd=True`
                                      + temporally-ordered 5-substep action encoder + `L_abduct=1.0`).
  - **Task 4 Arm (Wide-Physics 5x, 327,680 roots, 6-step real history, CUDA Graph accelerated)**:
      * `t4_hist6_actor_abd_20k`    : Exact Task 3 + `hist_steps=6` (7 real frames + `hist_valid`) + CUDA Graph!
  - **Task 7 Arm (Wide-Physics 5x, 327,680 roots, 2-step history, exact Task 3 base + PWSB `d_p=8`)**:
      * `t7_pwsb_dp8_abd_20k`       : Exact Task 3 base + PWSB (`z_con_dim=8`, deduplicated causal episode prefixes,
                                      strictly unfrozen dynamic graph, `L_abduct=1.0`, NO unrelated modules!).
  - **Task 5 Four Single-Domain Arms (65,536 offline roots per domain = 1x total alignment, 20k steps)**:
      * `t5_single_cw_pushing_20k`
      * `t5_single_cw_picking_20k`
      * `t5_single_cw_stacking2_20k`
      * `t5_single_fetch_slide_20k`

Strict Guarantees:
  - `phys_params` NEVER enters any model batch (`assert 'phys_params' not in batch`).
  - Early stopping uses ONLY online prospective `val` (nominal) + `val_phys_id` (wide-physics ID) — ZERO `val_phys_ood`,
    `test*`, or `ExpB_v2` access!
  - Checkpoint & clean resume every 2,000 optimizer steps with full GPU UUID & ECC verification at start, checkpoints, and end.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _update_ema
from whatif.stage65m_seven.eval_seven_s65m import compute_decomposed_metrics_s65m
from whatif.stage65.train_and_eval_s65 import ensure_ref_init_sd_s65, load_split_all8_s65
from whatif.stage65.whatif_v92_s65 import BATCH_TRAIN_KEYS_S65
from whatif.stage65f.b1_ablations_s65f import _state_dict_sha256
from whatif.stage65g.collect_physrand_1m_s65g import raw_actions_to_node_torch_s65g
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    predict_whatif_prospective_strict_s65l,
    recompute_prior_g_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import resolve_and_assert_cuda_gpu_s65l
from whatif.stage65m_seven import (
    CKPT_DIR_S65M,
    DATA_S65M,
    HIST_FRAMES_6_S65M,
    HIST_STEPS_6_S65M,
    LOG_DIR_S65M,
    RES_S65M,
    SINGLE_DOMAINS_4_S65M,
)
from whatif.stage65m_seven.collect_wide_phys_6hist_s65m import (
    ROOTS_PER_SHARD_S65M,
    SHARDS_SINGLE_TOTAL_S65M,
    SHARDS_WIDE5X_PER_DOM_S65M,
)
from whatif.stage65m_seven.model_abduct_pwsb_s65m import (
    WhatIfS65M,
    build_base_combo_cfg_s65m,
    compute_total_loss_s65m,
)


def _build_arm_specs_s65m() -> dict:
    base_combo = build_base_combo_cfg_s65m(
        hist_steps=2, use_graph_hist_abd=False, use_actor_graph_hist=False,
        use_substep_act_seq=False, use_pwsb=False, z_con_dim=24,
    )
    t3_cfg = build_base_combo_cfg_s65m(
        hist_steps=2, use_graph_hist_abd=True, use_actor_graph_hist=True,
        use_substep_act_seq=True, use_pwsb=False, z_con_dim=24,
    )
    t4_cfg = build_base_combo_cfg_s65m(
        hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=True,
        use_substep_act_seq=True, use_pwsb=False, z_con_dim=24,
    )
    t7_cfg = build_base_combo_cfg_s65m(
        hist_steps=2, use_graph_hist_abd=True, use_actor_graph_hist=True,
        use_substep_act_seq=True, use_pwsb=True, z_con_dim=8, pwsb_prec_max=10.0,
    )

    arms = {
        't3_base_combo_wide5x_20k': dict(
            task='T3', model_cfg=base_combo, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=0.0, pwsb_prefix_xroot_weight=0.0,
        ),
        't3_actor_substep_abd_20k': dict(
            task='T3', model_cfg=t3_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.0,
        ),
        't4_hist6_actor_abd_20k': dict(
            task='T4', model_cfg=t4_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.0,
        ),
        't7_pwsb_dp8_abd_20k': dict(
            task='T7', model_cfg=t7_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.5,
        ),
    }
    for dom in SINGLE_DOMAINS_4_S65M:
        arms[f't5_single_{dom}_20k'] = dict(
            task='T5', model_cfg=dict(t3_cfg), data_mode='single_65k', domains=[dom],
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.0,
        )
    return arms


ARMS_S65M = _build_arm_specs_s65m()


def ckpt_path_s65m(arm_name: str, seed: int = 6501) -> Path:
    return CKPT_DIR_S65M / f'wm_s65m_{arm_name}_s{int(seed)}.pt'


def build_model_s65m(arm_name: str, seed: int, device, ref_scales: dict) -> Tuple[WhatIfS65M, dict]:
    assert arm_name in ARMS_S65M, f'Unknown Stage 65m arm: {arm_name}'
    spec = ARMS_S65M[arm_name]
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(spec['model_cfg'])
    m = WhatIfS65M(**cfg).to(device)
    m.load_scales_from_ref(ref_scales)
    assert m.dom_emb is None
    return m, cfg


def load_model_s65m(arm_name: str, device, seed: int = 6501) -> Tuple[WhatIfS65M, dict]:
    p = ckpt_path_s65m(arm_name, seed=seed)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = WhatIfS65M(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck


def load_stage65m_eval_split(split_name: str, domains=None) -> dict:
    assert split_name in ('val_phys_id', 'val_phys_ood', 'test_phys_id', 'test_phys_ood')
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    ev_dir = DATA_S65M / 'eval_splits'
    return {
        dom: torch.load(ev_dir / f'{dom}_{split_name}.pt', map_location='cpu', weights_only=False)
        for dom in dom_list
    }


def _slice_eval_split_hist(split_dict: dict, hist_steps: int) -> dict:
    want_f = int(hist_steps) + 1
    out = {}
    for dom, d in split_dict.items():
        cur_f = int(d['ent_hist'].shape[1])
        if cur_f == want_f:
            out[dom] = d
            continue
        assert cur_f >= want_f, f'{dom}: split has only {cur_f} frames, need {want_f}'
        d2 = dict(d)
        d2['ent_hist'] = d['ent_hist'][:, -want_f:]
        d2['pro_hist'] = d['pro_hist'][:, -want_f:]
        d2['act_hist_node'] = d['act_hist_node'][:, -int(hist_steps):]
        if 'hist_valid' in d:
            d2['hist_valid'] = d['hist_valid'][:, -want_f:]
        out[dom] = d2
    return out


class WideShardPoolS65M:
    """In-memory multi-shard compact pool supporting BOTH:
      - `wide5x_all8`: 327,680 roots (5 shards x 8,192 x 8 domains),
      - `single_65k`: 65,536 roots for a single domain (5 wide5x shards + 3 single_ext shards),
      - Standard random balanced batching (Tasks 3, 4, 5) AND Episode-Paired Ordered Causal Sampling (Task 7 PWSB)!
    Strictly NEVER exposes `phys_params` into any training batch!
    """

    def __init__(self, data_mode: str, domains: List[str], hist_steps: int = 2, need_ep_pairs: bool = False):
        assert data_mode in ('wide5x_all8', 'single_65k')
        self.data_mode = data_mode
        self.domains = list(domains)
        self.hist_steps = int(hist_steps)
        self.hist_frames = self.hist_steps + 1
        self.need_ep_pairs = bool(need_ep_pairs)
        self.dom_data = {}
        self.ep_groups = {}  # dom -> list of np.ndarray (sorted root indices per episode with >=2 roots)

        for dom in self.domains:
            shards = [
                torch.load(DATA_S65M / 'train_wide5x' / f'{dom}_shard{i}.pt', map_location='cpu', weights_only=False)
                for i in range(SHARDS_WIDE5X_PER_DOM_S65M)
            ]
            if data_mode == 'single_65k':
                shards.extend([
                    torch.load(DATA_S65M / 'train_single_ext' / f'{dom}_shard{i}.pt', map_location='cpu', weights_only=False)
                    for i in range(SHARDS_WIDE5X_PER_DOM_S65M, SHARDS_SINGLE_TOTAL_S65M)
                ])
            dom_n = int(sum(int(sh['n_roots']) for sh in shards))
            expected_dom_n = (SHARDS_SINGLE_TOTAL_S65M if data_mode == 'single_65k' else SHARDS_WIDE5X_PER_DOM_S65M) * ROOTS_PER_SHARD_S65M
            assert dom_n == expected_dom_n, f'{dom}: expected {expected_dom_n} roots, got {dom_n}!'

            d = {
                'domain': dom,
                'domain_id': int(shards[0]['domain_id']),
                'role': shards[0]['role'].float(),
                'parts': shards[0]['parts'].float(),
                'part_mask': shards[0]['part_mask'].float(),
                'n_roots': dom_n,
            }
            for k in ('ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid', 'a_raw_seq', 'ent_fut', 'pro_fut', 'valid_step_fut'):
                t = torch.cat([sh[k] for sh in shards], dim=0)
                if k in ('ent_hist', 'pro_hist', 'hist_valid'):
                    t = t[:, -self.hist_frames:].contiguous()
                elif k == 'act_hist_raw':
                    t = t[:, -self.hist_steps:].contiguous()
                d[k] = t
            d['ep_seed'] = torch.cat([sh['ep_seed'] for sh in shards], dim=0).numpy()
            d['ep_step'] = torch.cat([sh['ep_step'] for sh in shards], dim=0).numpy()
            self.dom_data[dom] = d

            if self.need_ep_pairs:
                by_ep = {}
                seeds_arr = d['ep_seed']
                steps_arr = d['ep_step']
                for idx_r in range(dom_n):
                    by_ep.setdefault(int(seeds_arr[idx_r]), []).append((int(steps_arr[idx_r]), idx_r))
                groups = []
                for pairs_list in by_ep.values():
                    if len(pairs_list) >= 2:
                        pairs_list.sort(key=lambda x: x[0])
                        groups.append(np.array([p[1] for p in pairs_list], dtype=np.int64))
                assert len(groups) > 0, f'{dom}: no multi-root episodes found for PWSB!'
                self.ep_groups[dom] = groups

    def total_roots(self) -> int:
        return int(sum(d['n_roots'] for d in self.dom_data.values()))

    def _gather_dom_indices(self, dom: str, idx: np.ndarray) -> dict:
        d = self.dom_data[dom]
        idx_t = torch.from_numpy(idx).long()
        bs_d = int(len(idx))
        ahr = d['act_hist_raw'][idx_t].float()
        ars = d['a_raw_seq'][idx_t].float()
        return dict(
            ent_hist=d['ent_hist'][idx_t].float(),
            pro_hist=d['pro_hist'][idx_t].float(),
            act_hist_node=raw_actions_to_node_torch_s65g(dom, ahr),
            hist_valid=d['hist_valid'][idx_t].float(),
            a_node_seq=raw_actions_to_node_torch_s65g(dom, ars),
            ent_fut=d['ent_fut'][idx_t].float(),
            pro_fut=d['pro_fut'][idx_t].float(),
            valid_step_fut=d['valid_step_fut'][idx_t].float(),
            role=d['role'][None].expand(bs_d, -1, -1),
            parts=d['parts'][None].expand(bs_d, -1, -1, -1),
            part_mask=d['part_mask'][None].expand(bs_d, -1, -1),
            domain_id=torch.full((bs_d,), int(d['domain_id']), dtype=torch.long),
        )

    def sample_batch(self, bs_per_dom: int, rng: np.random.Generator, device: torch.device) -> dict:
        parts = {k: [] for k in BATCH_TRAIN_KEYS_S65}
        dedup_w2_list = []
        pair_valid_list = []

        for dom in self.domains:
            d = self.dom_data[dom]
            if self.need_ep_pairs:
                assert bs_per_dom % 2 == 0, f'PWSB episode-pair sampling requires even bs_per_dom, got {bs_per_dom}'
                n_pairs = bs_per_dom // 2
                groups = self.ep_groups[dom]
                idx_list = []
                for _ in range(n_pairs):
                    g = groups[int(rng.integers(0, len(groups)))]
                    m = len(g)
                    # Sample 2 strictly ordered roots `pos1 < pos2` from the SAME episode!
                    p1 = int(rng.integers(0, m - 1))
                    p2 = int(rng.integers(p1 + 1, m))
                    i1, i2 = int(g[p1]), int(g[p2])
                    t1, t2 = int(d['ep_step'][i1]), int(d['ep_step'][i2])
                    assert t1 < t2 and int(d['ep_seed'][i1]) == int(d['ep_seed'][i2])
                    idx_list.extend([i1, i2])
                    # Exact deduplication weights for t2's `hist_steps` transitions ending at `[t2-(T-1), ..., t2]`:
                    # Transition `ti` covers `(t2 - T + ti) -> (t2 - T + ti + 1)`; it is NEW iff end_step > t1!
                    w2 = [1.0 if ((t2 - self.hist_steps + ti + 1) > t1) else 0.0 for ti in range(self.hist_steps)]
                    dedup_w2_list.append(w2)
                    pair_valid_list.append(1.0)
                idx = np.array(idx_list, dtype=np.int64)
            else:
                idx = rng.integers(0, d['n_roots'], size=int(bs_per_dom))

            sub = self._gather_dom_indices(dom, idx)
            for k in BATCH_TRAIN_KEYS_S65:
                parts[k].append(sub[k])

        batch = {k: torch.cat(parts[k], dim=0).to(device, non_blocking=True) for k in BATCH_TRAIN_KEYS_S65}
        if self.need_ep_pairs:
            batch['pwsb_dedup_w2'] = torch.tensor(dedup_w2_list, dtype=torch.float32, device=device)
            batch['pwsb_pair_valid'] = torch.tensor(pair_valid_list, dtype=torch.float32, device=device)
        assert 'phys_params' not in batch, 'SAFETY VIOLATION: phys_params must NEVER enter model batch!'
        return batch


def _apply_hist_drop_s65m(batch: dict, prob: float, rng: np.random.Generator, use_pwsb: bool = False):
    """Apply `train_hist_drop_prob` cleanly by zeroing `hist_valid[:, :-1]` (cold-start training; root frame stays valid!)."""
    if float(prob) <= 0.0:
        return batch
    b_sz = int(batch['hist_valid'].shape[0])
    drop = rng.random(size=b_sz) < float(prob)
    if not drop.any():
        return batch
    drop_t = torch.from_numpy(drop).to(batch['hist_valid'].device)
    hv = batch['hist_valid'].clone()
    hv[drop_t, :-1] = 0.0
    hv[:, -1] = 1.0
    batch['hist_valid'] = hv
    return batch


class CUDAGraphTrainerS65M:
    """Static-Shape `torch.cuda.CUDAGraph` Training Engine for Tasks 3, 4 (6-step!), 5, and 7 (PWSB!)."""

    def __init__(
        self,
        model: WhatIfS65M,
        sample_batch: dict,
        grad_accum: int = 4,
        huber_beta: float = 2.5,
        abduct_loss_weight: float = 1.0,
        pwsb_prefix_xroot_weight: float = 0.0,
        use_bf16: bool = True,
    ):
        self.model = model
        self.dev = next(model.parameters()).device
        self.grad_accum = int(grad_accum)
        self.huber_beta = float(huber_beta)
        self.abduct_loss_weight = float(abduct_loss_weight)
        self.pwsb_prefix_xroot_weight = float(pwsb_prefix_xroot_weight)
        self.use_bf16 = bool(use_bf16)
        self.tf_h_choices = (1, 2, 3)

        self.keys = list(BATCH_TRAIN_KEYS_S65) + (['pwsb_dedup_w2', 'pwsb_pair_valid'] if model.use_pwsb else [])
        self.static_batch = {k: sample_batch[k].detach().clone().to(self.dev) for k in self.keys}
        self.gate_soft_t = torch.tensor(0.25, device=self.dev, dtype=torch.float32)
        self.gate_warmup_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.sp_ramp_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.static_losses = {}
        self.graphs = {}

        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        self._grad_ptrs = {n: p.grad.data_ptr() for n, p in self.model.named_parameters() if p.requires_grad and p.grad is not None}
        self._capture_all()

    def _compute_loss(self, h_tf: int):
        return compute_total_loss_s65m(
            self.model, self.static_batch, self.gate_soft_t, self.gate_warmup_t, self.sp_ramp_t,
            tf_h=h_tf, huber_beta=self.huber_beta,
            abduct_loss_weight=self.abduct_loss_weight,
            pwsb_prefix_xroot_weight=self.pwsb_prefix_xroot_weight,
        ) / float(self.grad_accum)

    def _capture_all(self):
        self.model.train()
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for h_tf in self.tf_h_choices:
                for _ in range(3):
                    self.zero_grad()
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                        loss = self._compute_loss(h_tf)
                    loss.backward()
                    del loss
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        torch.cuda.synchronize(self.dev)
        if hasattr(torch.autograd.graph, 'set_override_stale_capture_stream'):
            torch.autograd.graph.set_override_stale_capture_stream(True)

        graph_pool = torch.cuda.graphs.graph_pool_handle()
        for h_tf in self.tf_h_choices:
            self.zero_grad()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                    loss_t = self._compute_loss(h_tf)
                loss_t.backward()
            self.graphs[h_tf] = g
            self.static_losses[h_tf] = loss_t
        self.zero_grad()
        torch.cuda.synchronize(self.dev)

    def zero_grad(self):
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.zero_()

    def micro_step(self, batch: dict, step: int, tf_h: int) -> float:
        self.model.train()
        for n, p in self.model.named_parameters():
            if n in self._grad_ptrs:
                assert p.grad is not None and p.grad.data_ptr() == self._grad_ptrs[n], (
                    f'CUDA Graph grad buffer pointer changed for {n} (never call zero_grad(set_to_none=True) after capture!)'
                )
        for k in self.keys:
            self.static_batch[k].copy_(batch[k])
        self.gate_warmup_t.fill_(0.0)
        self.gate_soft_t.fill_(0.25)
        sr = min(1.0, max(0.0, (float(step) - 600.0) / 1000.0))
        self.sp_ramp_t.fill_(sr)
        self.graphs[int(tf_h)].replay()
        return float(self.static_losses[int(tf_h)].item())


def _sha256_file_s65m_tr(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _sample_real_pwsb_val_pair_batch_s65m(val_nom: dict, dev: torch.device, rng: np.random.Generator) -> dict:
    """Build a GENUINE same-episode strictly-ascending root pair batch from `val_nom` for Task 7 PWSB verification."""
    parts = {k: [] for k in BATCH_TRAIN_KEYS_S65}
    dedup_w2_list = []
    pair_valid_list = []
    pair_meta = []
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_nom[dom]
        seeds = d['ep_seed'].cpu().numpy()
        steps = d['ep_step'].cpu().numpy()
        by_ep = {}
        for idx_r in range(len(seeds)):
            by_ep.setdefault(int(seeds[idx_r]), []).append((int(steps[idx_r]), idx_r))
        groups = [sorted(v, key=lambda x: x[0]) for v in by_ep.values() if len(v) >= 2]
        assert len(groups) > 0, f'{dom}: no multi-root episode found in val_nom!'
        g = groups[int(rng.integers(0, len(groups)))]
        t1, i1 = g[0]
        t2, i2 = g[-1]
        assert t1 < t2 and int(seeds[i1]) == int(seeds[i2])
        idx_t = torch.tensor([i1, i2], dtype=torch.long)
        for k in BATCH_TRAIN_KEYS_S65:
            parts[k].append(d[k][idx_t])
        w2 = [1.0 if ((t2 - 2 + ti + 1) > t1) else 0.0 for ti in range(2)]
        dedup_w2_list.append(w2)
        pair_valid_list.append(1.0)
        pair_meta.append(dict(domain=dom, ep_seed=int(seeds[i1]), t1=int(t1), t2=int(t2), w2=w2))
    batch = {k: torch.cat(parts[k], dim=0).to(dev) for k in BATCH_TRAIN_KEYS_S65}
    batch['pwsb_dedup_w2'] = torch.tensor(dedup_w2_list, dtype=torch.float32, device=dev)
    batch['pwsb_pair_valid'] = torch.tensor(pair_valid_list, dtype=torch.float32, device=dev)
    assert 'phys_params' not in batch
    return batch, pair_meta


def _load_real_causal_6step_batch_s65m(dev: torch.device) -> Tuple[dict, list]:
    """Load GENUINE causal 6-step roots directly from Stage 65m collector pilot/eval shards (ZERO future mixing!)."""
    pilot_dir = DATA_S65M / 'pilot_verify'
    eval_dir = DATA_S65M / 'eval_splits'
    parts = {k: [] for k in BATCH_TRAIN_KEYS_S65}
    used_doms = []
    for dom in OFFICIAL_DOMAINS_S54:
        p = eval_dir / f'{dom}_val_phys_id.pt'
        if not p.exists():
            p = pilot_dir / f'{dom}_pilot_ood.pt'
        if not p.exists():
            continue
        d = torch.load(p, map_location='cpu', weights_only=False)
        assert int(d['ent_hist'].shape[1]) == HIST_FRAMES_6_S65M
        idx_t = torch.tensor([0, 1], dtype=torch.long)
        for k in BATCH_TRAIN_KEYS_S65:
            parts[k].append(d[k][idx_t])
        used_doms.append(dom)
    assert len(used_doms) >= 4 and 'fetch_push' in used_doms, f'Need real 6-step pilot shards, found {used_doms}'
    batch = {k: torch.cat(parts[k], dim=0).to(dev) for k in BATCH_TRAIN_KEYS_S65}
    assert 'phys_params' not in batch
    # Verify real partial-history mask exists (Fetch naturally has leading `hist_valid == 0` slots!)
    assert bool((batch['hist_valid'][:, 0] == 0.0).any().item()), 'Expected real leading hist_valid=0 slots in Fetch!'
    return batch, used_doms


def verify_models_t3_t4_t7_s65m(arms_to_verify=None, device: str = 'cuda:0', seed: int = 6501, gpu_uuid: str = None) -> dict:
    """Comprehensive pre-training verification for Tasks 3, 4, and 7 covering EVERY Codex audit check:
      1. ZERO action-to-passive shortcut in abduction (`d(obs_con[OBJ]) / d(a_blk_node) == 0.0` identically!).
      2. NO sub-step action mean/norm compression (reversing 5 substeps `[0..4] -> [4..0]` with IDENTICAL mean & norm
         yields strictly non-zero difference on `z_kin[EE]` and `z_con[EE]`!).
      3. Actor-visibility through causal contact graph `M_contact` (perturbing nearby actor `EE` motion changes
         `z_con[OBJ]` > 1e-5, and drops to EXACT `0.0` when `m_contact` is zeroed!).
      4. Rollout zero-shortcut invariance (zeroing `edge_gate` yields EXACT `0.0` passive-object counterfactual diff
         across ALL branch pairs on BOTH prospective & post-hoc cross-branch paths!).
      5. Task 4 REAL causal 6-step history batch (loaded from real collector shards, ZERO future mixing; mutating
         real leading `hist_valid=0` slots yields EXACT `0.0` output diff!).
      6. Task 7 PWSB REAL same-episode ascending pair batch + exact invariants (`z_con_dim == 8`, no `mem_con_gru`,
         cold-start `hist_valid=0 => mu_0`, exact deduplication `w=0 => 0.0`, dynamic graph unfrozen).
      7. CUDA Graph vs Eager Numerical Parity across ALL 3 captured graphs (`tf_h in {1,2,3}` with interleaved
         random switching `1 -> 3 -> 2 -> 1`, comparing BOTH loss AND per-parameter max grad diff under IDENTICAL
         `contact_dropout=0.0`!), PLUS a real `opt.step()` + `_update_ema(ema_sd, model, decay)` smoke test!
    """
    dev = torch.device(device)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65M / f'ecc_anomaly_verify_models_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_p, context='verify_models_start')
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    val_nom = load_split_all8_s65('val')
    from whatif.stage63.train_and_eval_s63 import _sample_balanced_batch_s63
    b2, _ = _sample_balanced_batch_s63(val_nom, 2, np.random.default_rng(7), dev, keys=BATCH_TRAIN_KEYS_S65)
    b2_pwsb, pwsb_pair_meta = _sample_real_pwsb_val_pair_batch_s65m(val_nom, dev, np.random.default_rng(17))
    b6_real, hist6_doms = _load_real_causal_6step_batch_s65m(dev)

    target_arms = arms_to_verify if arms_to_verify else [
        't3_base_combo_wide5x_20k', 't3_actor_substep_abd_20k', 't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k',
    ]
    src_hashes = {
        rel: _sha256_file_s65m_tr(ROOT / rel)
        for rel in (
            'whatif/stage65m_seven/model_abduct_pwsb_s65m.py',
            'whatif/stage65m_seven/train_seven_s65m.py',
            'whatif/stage65m_seven/eval_seven_s65m.py',
        )
    }
    report = dict(
        seed=int(seed), verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        source_sha256=src_hashes, hist6_real_domains=hist6_doms, pwsb_real_pairs=pwsb_pair_meta, arms={},
    )

    for arm in target_arms:
        spec = ARMS_S65M[arm]
        m, cfg = build_model_s65m(arm, seed=seed, device=dev, ref_scales=ref_scales)
        m.eval()
        if cfg['hist_steps'] == 6:
            b_use = dict(b6_real)
        elif cfg['use_pwsb']:
            b_use = dict(b2_pwsb)
        else:
            b_use = dict(b2)
        b_sz = int(b_use['ent_hist'].shape[0])

        attr, valid = extract_attr_s57(b_use)
        role = b_use['role']
        is_obj = role[..., 0] > 0.5
        is_ee = role[..., 1] > 0.5
        arm_rep = dict(n_params=int(sum(p.numel() for p in m.parameters())), hist_steps=int(cfg['hist_steps']),
                       z_con_dim=int(m.z_con_dim), use_pwsb=bool(m.use_pwsb))

        # Check 1: Zero action-to-passive shortcut in abduction (`d(z_con[OBJ]) / d(a_hist_node) == 0.0`!)
        b_act_pert = dict(b_use)
        a_pert = (b_use['act_hist_node'] + 0.5 * torch.randn_like(b_use['act_hist_node'])) * (1.0 - is_obj[:, None, None, :, None].float())
        b_act_pert['act_hist_node'] = a_pert
        with torch.no_grad():
            c_orig = m.abduct_cached(b_use['ent_hist'], b_use['pro_hist'], b_use['act_hist_node'], attr, valid, b_use['domain_id'], hist_valid=b_use['hist_valid'])
            c_ap = m.abduct_cached(b_act_pert['ent_hist'], b_act_pert['pro_hist'], b_act_pert['act_hist_node'], attr, valid, b_act_pert['domain_id'], hist_valid=b_act_pert['hist_valid'])
            obj_act_leak = float((c_orig['z_con'][is_obj] - c_ap['z_con'][is_obj]).abs().max().item())
            assert obj_act_leak == 0.0, f'{arm}: ACTION SHORTCUT TO PASSIVE OBJ DETECTED: {obj_act_leak}!'
            arm_rep['obj_abduct_action_leak'] = obj_act_leak

        # Check 2: Sub-step temporal ordering sensitivity (reverse substeps 0..4 -> 4..0 keeps identical mean & norm!)
        if cfg['use_substep_act_seq']:
            ramp = torch.linspace(-0.5, 0.5, 5, device=dev).view(1, 1, 5, 1, 1)
            a_base_r = (b_use['act_hist_node'] + ramp) * is_ee[:, None, None, :, None].float()
            a_rev_r = torch.flip(a_base_r, dims=[2])
            assert float((a_base_r.mean(dim=2) - a_rev_r.mean(dim=2)).abs().max().item()) < 1e-6
            with torch.no_grad():
                c_r1 = m.abduct_cached(b_use['ent_hist'], b_use['pro_hist'], a_base_r, attr, valid, b_use['domain_id'], hist_valid=b_use['hist_valid'])
                c_r2 = m.abduct_cached(b_use['ent_hist'], b_use['pro_hist'], a_rev_r, attr, valid, b_use['domain_id'], hist_valid=b_use['hist_valid'])
                kin_ord_diff = float((c_r1['z_kin'][is_ee] - c_r2['z_kin'][is_ee]).abs().max().item())
                con_ord_diff = float((c_r1['z_con'][is_ee] - c_r2['z_con'][is_ee]).abs().max().item())
                assert kin_ord_diff > 1e-4 and con_ord_diff > 1e-5, f'{arm}: lost sub-step order! kin={kin_ord_diff} con={con_ord_diff}'
                arm_rep['substep_order_sensitivity_kin_ee'] = kin_ord_diff
                arm_rep['substep_order_sensitivity_con_ee'] = con_ord_diff

        # Check 3: Actor visibility on passive OBJ strictly through `m_contact`
        if cfg['use_actor_graph_hist']:
            eh_ee_pert = b_use['ent_hist'].clone()
            eh_ee_pert[:, -1][is_ee, 0:3] += 0.15
            eh_ee_pert[:, -1][is_ee, 9:12] += 0.50
            with torch.no_grad():
                c_ep = m.abduct_cached(eh_ee_pert, b_use['pro_hist'], b_use['act_hist_node'], attr, valid, b_use['domain_id'], hist_valid=b_use['hist_valid'])
                actor_vis_diff = float((c_orig['z_con'][is_obj] - c_ep['z_con'][is_obj]).abs().max().item())
                assert actor_vis_diff > 1e-5, f'{arm}: passive OBJ still blind to actor! diff={actor_vis_diff}'
                _, mc_zero_c1, _, _, _, _ = m._abduct_one_transition(
                    b_use['ent_hist'][:, -2], b_use['ent_hist'][:, -1], b_use['pro_hist'][:, -2], b_use['pro_hist'][:, -1],
                    b_use['act_hist_node'][:, -1], attr, valid, b_use['domain_id'], torch.zeros_like(c_orig['m_contact']),
                )
                _, mc_zero_c2, _, _, _, _ = m._abduct_one_transition(
                    b_use['ent_hist'][:, -2], eh_ee_pert[:, -1], b_use['pro_hist'][:, -2], b_use['pro_hist'][:, -1],
                    b_use['act_hist_node'][:, -1], attr, valid, b_use['domain_id'], torch.zeros_like(c_orig['m_contact']),
                )
                z1_mc0 = m.pwsb_posterior_mean(mc_zero_c1[0], mc_zero_c1[1], valid) if m.use_pwsb else m.z_con_head(mc_zero_c1)
                z2_mc0 = m.pwsb_posterior_mean(mc_zero_c2[0], mc_zero_c2[1], valid) if m.use_pwsb else m.z_con_head(mc_zero_c2)
                mc0_leak = float((z1_mc0[is_obj] - z2_mc0[is_obj]).abs().max().item())
                assert mc0_leak == 0.0, f'{arm}: actor bypassed m_contact! {mc0_leak}'
                arm_rep['actor_visibility_obj_diff'] = actor_vis_diff
                arm_rep['actor_bypass_mcontact_leak'] = mc0_leak

        # Check 4: `recompute_prior_g_s65l` parity + Rollout Zero-Shortcut on BOTH prospective & post-hoc cross-branch!
        with torch.no_grad():
            pg_re = recompute_prior_g_s65l(m, b_use['ent_hist'][:, -1], c_orig['h_con0'], c_orig['z_con'], attr, c_orig['dom_emb_bn'], c_orig['m_contact'])
            pg_err = float((pg_re - c_orig['prior_g']).abs().max().item())
            assert pg_err < 1e-6, f'{arm}: recompute_prior_g_s65l mismatch {pg_err}'

            eg_w, eg_b = m.edge_gate.weight.data.clone(), m.edge_gate.bias.data.clone()
            try:
                m.edge_gate.weight.data.zero_()
                m.edge_gate.bias.data.fill_(-1e6)
                # 4a. Prospective path across ALL 3 branch pairs `(0,1), (0,2), (1,2)`
                out_z0 = m.forward_batch(b_use, gate_soft=0.0)
                cf_prosp_z0 = 0.0
                for ba, bb in ((0, 1), (0, 2), (1, 2)):
                    pa, pb = out_z0['pose'][:, ba, :, :, :3], out_z0['pose'][:, bb, :, :, :3]
                    cf_prosp_z0 = max(cf_prosp_z0, float(((pa - pb).abs() * is_obj[:, None, :, None].float()).max().item()))
                assert cf_prosp_z0 == 0.0, f'{arm}: prospective zero-shortcut failed: {cf_prosp_z0}'

                # 4b. Post-hoc cross-branch path (`f=0 -> unobs b in {1, 2}`)
                c_f0 = m.abduct_posthoc_factual_cache_s65m(
                    b_use['ent_hist'][:, -1], b_use['pro_hist'][:, -1],
                    b_use['ent_fut'][:, 0, 0], b_use['pro_fut'][:, 0, 0], b_use['a_node_seq'][:, 0, 0],
                    b_use['valid_step_fut'][:, 0, 0], attr, valid, b_use['domain_id'], c_orig,
                )
                out_ph_z0 = m.rollout_from_cache(
                    b_use['ent_hist'][:, -1], b_use['pro_hist'][:, -1], b_use['a_node_seq'][:, [1, 2]],
                    attr, valid, b_use['domain_id'], c_f0, gate_soft=0.0, gate_warmup=False, return_inv=False,
                )
                cf_posthoc_z0 = float(((out_ph_z0['pose'][:, 0, :, :, :3] - out_ph_z0['pose'][:, 1, :, :, :3]).abs() * is_obj[:, None, :, None].float()).max().item())
                assert cf_posthoc_z0 == 0.0, f'{arm}: posthoc zero-shortcut failed: {cf_posthoc_z0}'
                arm_rep['rollout_zero_shortcut_prosp_cf_diff'] = cf_prosp_z0
                arm_rep['rollout_zero_shortcut_posthoc_cf_diff'] = cf_posthoc_z0
            finally:
                m.edge_gate.weight.data.copy_(eg_w)
                m.edge_gate.bias.data.copy_(eg_b)

        # Check 5: Task 4 real leading `hist_valid=0` invariance
        if cfg['hist_steps'] == 6:
            inv_slots = (b_use['hist_valid'] < 0.5)
            assert bool(inv_slots.any().item())
            eh_mut = b_use['ent_hist'].clone()
            eh_mut[inv_slots] += 99.0
            with torch.no_grad():
                c_mut = m.abduct_cached(eh_mut, b_use['pro_hist'], b_use['act_hist_node'], attr, valid, b_use['domain_id'], hist_valid=b_use['hist_valid'])
                mask_leak = float((c_orig['z_con'] - c_mut['z_con']).abs().max().item())
                assert mask_leak == 0.0, f'{arm}: hist_valid=0 leading slot leaked into z_con: {mask_leak}!'
                arm_rep['hist6_invalid_slot_leak'] = mask_leak

        # Check 6: Task 7 PWSB invariants (dp=8, no mem_con_gru, cold-start prior, deduplication, dynamic graph!)
        if cfg['use_pwsb']:
            assert m.z_con_dim == 8 and m.mem_con_gru is None and m.z_con_head is None
            with torch.no_grad():
                hv_zero = torch.zeros_like(b_use['hist_valid'])
                hv_zero[:, -1] = 1.0
                c_cold = m.abduct_cached(b_use['ent_hist'], b_use['pro_hist'], b_use['act_hist_node'], attr, valid, b_use['domain_id'], hist_valid=hv_zero)
                mu0_exp = m.pwsb_prior_mu.view(1, 1, 8).expand_as(c_cold['z_con']) * valid.unsqueeze(-1)
                cold_err = float((c_cold['z_con'] - mu0_exp).abs().max().item())
                assert cold_err < 1e-6, f'PWSB cold start did not match prior mu_0: {cold_err}'
                c_dedup = m.abduct_cached(
                    b_use['ent_hist'], b_use['pro_hist'], b_use['act_hist_node'], attr, valid, b_use['domain_id'],
                    hist_valid=b_use['hist_valid'], prev_pwsb=c_orig['pwsb'],
                    pwsb_step_weights=torch.zeros((b_sz, m.hist_steps), device=dev),
                )
                dedup_err = float((c_dedup['z_con'] - c_orig['z_con']).abs().max().item())
                assert dedup_err == 0.0, f'PWSB dedup w=0 mutated belief: {dedup_err}'
                x_rel_diff = b_use['ent_hist'][:, -1].clone()
                x_rel_diff[is_ee, 0:3] += 0.30
                x_rel_diff[is_ee, 9:12] += 0.50
                pg_same_z_diff_x = m._compute_prior_g(x_rel_diff, c_orig['h_con0'], c_orig['z_con'], role, c_orig['dom_emb_bn'], c_orig['m_contact'])
                dyn_g_diff = float((pg_same_z_diff_x - c_orig['prior_g']).abs().max().item())
                assert dyn_g_diff > 1e-4, f'PWSB dynamic graph frozen: {dyn_g_diff}'
                arm_rep['pwsb_audit'] = dict(
                    n_verified_same_ep_pairs=len(pwsb_pair_meta),
                    cold_start_err=cold_err, dedup_zero_err=dedup_err, dynamic_graph_diff=dyn_g_diff,
                )

        # Check 7: CUDA Graph vs Eager Parity Across ALL 3 Captured Graphs (`tf_h in {1, 2, 3}`, interleaved switching
        #          `1 -> 3 -> 2 -> 1`, per-parameter max grad diff, IDENTICAL `contact_dropout=0.0` timing!)
        #          + REAL Optimizer Step & `_update_ema(ema_sd, model, decay)` Smoke Check!
        m.train()
        cd_save = m.contact_dropout
        m.contact_dropout = 0.0
        gs, gw, sr = torch.tensor(0.25, device=dev), torch.tensor(0.0, device=dev), torch.tensor(0.5, device=dev)

        # Capture CUDA Graph trainer (captures all 3 graphs tf_h=1,2,3 in shared pool)
        cg = CUDAGraphTrainerS65M(
            m, b_use, grad_accum=4, huber_beta=2.5,
            abduct_loss_weight=spec['abduct_loss_weight'],
            pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
            use_bf16=True,
        )

        # Interleaved parity check over `1 -> 3 -> 2 -> 1` verifying ZERO shared-pool memory aliasing!
        # NOTE: MUST use in-place `cg.zero_grad()` (never `set_to_none=True`!) so `p.grad` buffer addresses stay pinned to captured graphs!
        per_tfh_audit = {}
        for step_idx, h_chk in enumerate((1, 3, 2, 1)):
            cg.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                l_eg = compute_total_loss_s65m(
                    m, b_use, gs, gw, sr, tf_h=h_chk, huber_beta=2.5,
                    abduct_loss_weight=spec['abduct_loss_weight'],
                    pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
                ) / 4.0
            l_eg.backward()
            l_eg_v = float(l_eg.item())
            eg_grads = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}

            cg.zero_grad()
            l_cg_v = cg.micro_step(b_use, step=1100, tf_h=h_chk)  # sr = (1100-600)/1000 = 0.5 exact!
            max_param_grad_diff = max(
                float((p.grad.detach().float() - eg_grads[n]).abs().max().item())
                for n, p in m.named_parameters() if n in eg_grads
            )
            loss_diff = abs(l_eg_v - l_cg_v)
            assert loss_diff < 1e-2 and max_param_grad_diff < 5e-2, (
                f'{arm} tf_h={h_chk}: CUDA Graph parity mismatch! loss_diff={loss_diff} max_g_diff={max_param_grad_diff}'
            )
            per_tfh_audit[f'step{step_idx}_tf_h_{h_chk}'] = dict(
                eager_loss=l_eg_v, cg_loss=l_cg_v, loss_abs_diff=loss_diff, max_param_grad_abs_diff=max_param_grad_diff,
            )

        # Matched-condition timing (`contact_dropout=0.0` for BOTH eager and CUDA Graph!)
        torch.cuda.synchronize(dev)
        t_e0 = time.perf_counter()
        for _ in range(5):
            cg.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                l_t = compute_total_loss_s65m(
                    m, b_use, gs, gw, sr, tf_h=2, huber_beta=2.5,
                    abduct_loss_weight=spec['abduct_loss_weight'],
                    pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
                ) / 4.0
            l_t.backward()
        torch.cuda.synchronize(dev)
        eager_ms = (time.perf_counter() - t_e0) * 1000.0 / 5.0

        torch.cuda.synchronize(dev)
        t_g0 = time.perf_counter()
        for _ in range(10):
            cg.zero_grad()
            cg.micro_step(b_use, step=1100, tf_h=2)
        torch.cuda.synchronize(dev)
        cg_ms = (time.perf_counter() - t_g0) * 1000.0 / 10.0

        # REAL Optimizer Step + `_update_ema(ema_sd, model, decay)` Verification (prevents train-loop crash!)
        m.contact_dropout = cd_save
        ema_sd_chk = {k: v.detach().clone() for k, v in m.state_dict().items()}
        ema_before_map = {k: v.detach().clone() for k, v in ema_sd_chk.items() if v.is_floating_point()}
        w_before_map = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
        opt_chk = torch.optim.AdamW(m.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))
        cg.zero_grad()
        l_step = cg.micro_step(b_use, step=1100, tf_h=2)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt_chk.step()
        _update_ema(ema_sd_chk, m, decay=0.994)
        w_delta = max(float((p.detach() - w_before_map[n]).abs().max().item()) for n, p in m.named_parameters() if n in w_before_map)
        ema_delta = max(float((ema_sd_chk[k] - ema_before_map[k]).abs().max().item()) for k in ema_before_map)
        assert math.isfinite(l_step) and w_delta > 0.0 and ema_delta > 0.0, (
            f'{arm}: optimizer/EMA smoke step failed! w_delta={w_delta} ema_delta={ema_delta}'
        )

        # For Task 7 PWSB, also verify `eval_pwsb_episode_persistence_and_probe_s65m` cleanly excludes non-velocity domains!
        if cfg['use_pwsb']:
            from whatif.stage65m_seven.eval_seven_s65m import eval_pwsb_episode_persistence_and_probe_s65m
            pilot_dir = DATA_S65M / 'pilot_verify'
            p_doms = ['fetch_push', 'pusht']
            p_sp = {dm: torch.load(pilot_dir / f'{dm}_pilot_ood.pt', map_location='cpu', weights_only=False) for dm in p_doms}
            pr_chk = eval_pwsb_episode_persistence_and_probe_s65m(m, p_sp, p_sp, dev, domains=p_doms)
            assert pr_chk['per_domain']['pusht']['has_vel'] is False
            assert pr_chk['per_domain']['pusht']['linear_probe_r2']['transient_v_root'] is None, (
                f'pusht must NOT report fake R^2=1.0 for missing velocity! got {pr_chk["per_domain"]["pusht"]}'
            )
            assert pr_chk['per_domain']['fetch_push']['has_vel'] is True
            assert pr_chk['summary']['probe_r2_transient_v_root_n_domains'] == 1
            arm_rep['pwsb_probe_vel_mask_audit'] = dict(
                pusht_transient_v_root=pr_chk['per_domain']['pusht']['linear_probe_r2']['transient_v_root'],
                pusht_transient_dp_root=pr_chk['per_domain']['pusht']['linear_probe_r2']['transient_dp_root'],
                fetch_push_transient_v_root=pr_chk['per_domain']['fetch_push']['linear_probe_r2']['transient_v_root'],
                n_valid_vel_domains=pr_chk['summary']['probe_r2_transient_v_root_n_domains'],
            )

        arm_rep['cudagraph_audit'] = dict(
            per_tfh_interleaved_1_3_2_1=per_tfh_audit,
            matched_contact_dropout=0.0,
            eager_ms_per_micro=eager_ms,
            cg_ms_per_micro=cg_ms,
            speedup_x=float(eager_ms / max(1e-3, cg_ms)),
            opt_and_ema_step_verified=True,
            opt_step_max_weight_delta=w_delta,
            ema_step_max_delta=ema_delta,
        )
        report['arms'][arm] = arm_rep
        print(
            f'[VERIFY-S65M] {arm:28s} | params={arm_rep["n_params"]:,} | obj_act_leak={arm_rep["obj_abduct_action_leak"]} '
            f'| max_g_diff={max(v["max_param_grad_abs_diff"] for v in per_tfh_audit.values()):.2e} '
            f'| opt+ema=OK | speedup={arm_rep["cudagraph_audit"]["speedup_x"]:.2f}x ({eager_ms:.1f}ms -> {cg_ms:.1f}ms)',
            flush=True,
        )
        del cg, m
        torch.cuda.empty_cache()

    resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
                                     anomaly_save_path=ecc_p, context='verify_models_end')
    report['ecc_trace'] = ecc_trace
    report['all_checks_pass'] = True
    out_p = RES_S65M / 'verify_models_t3_t4_t7_s65m.json'
    dump_strict_json(out_p, report)
    print(f'[VERIFY-MODELS-S65M] ALL PASS -> {out_p}', flush=True)
    return report


def train_arm_s65m(
    arm_name: str,
    seed: int = 6501,
    bs_per_dom: Optional[int] = None,
    grad_accum: int = 4,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    eval_every: int = 2000,
    steps_override: Optional[int] = None,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
):
    """Full 20k training loop with CUDA Graph acceleration, checkpoint/resume every 2k steps, and strict ECC guard."""
    assert arm_name in ARMS_S65M, f'Unknown arm_name={arm_name}'
    spec = ARMS_S65M[arm_name]
    doms = list(spec['domains'])
    n_doms_active = len(doms)
    steps = int(steps_override) if steps_override is not None else int(spec['steps'])
    if bs_per_dom is None:
        # Preserve exact eff_bs=128 across BOTH 8-domain (`4 x 8 x 4 = 128`) AND 1-domain (`32 x 1 x 4 = 128`)!
        bs_per_dom = 4 if n_doms_active == 8 else 32
    assert int(bs_per_dom) * n_doms_active * int(grad_accum) == 128, (
        f'eff_bs must equal 128 (got {bs_per_dom}*{n_doms_active}*{grad_accum})!'
    )

    CKPT_DIR_S65M.mkdir(parents=True, exist_ok=True)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    out_p = ckpt_path_s65m(arm_name, seed=seed)
    resume_p = out_p.with_suffix('.resume.pt')
    ecc_p = RES_S65M / f'ecc_trace_{arm_name}_s{int(seed)}.json'
    ecc_anom_p = RES_S65M / f'ecc_anomaly_{arm_name}_s{int(seed)}_pid{os.getpid()}.json'

    if out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps):
            print(f'[SKIP-EXISTS-S65M] {out_p} (steps={steps})', flush=True)
            return out_p

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ecc_trace = []
    ecc_s = resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_uuid, event='start', step=0, ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_anom_p, context=f'train_{arm_name}_start')
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    model, cfg = build_model_s65m(arm_name, seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())

    hist_steps = int(cfg['hist_steps'])
    pool = WideShardPoolS65M(spec['data_mode'], doms, hist_steps=hist_steps, need_ep_pairs=bool(cfg['use_pwsb']))
    val_pid_full = _slice_eval_split_hist(load_stage65m_eval_split('val_phys_id', domains=doms), hist_steps)
    # Nominal val only for 2-step models (legacy Stage 65 val has 2-step history)
    val_nom = ({d: load_split_all8_s65('val')[d] for d in doms} if hist_steps == 2 else None)

    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con))
    lr_min = 0.08 * lr
    warmup = 300
    rng_tr = np.random.default_rng(int(seed) + 65801)
    rng_hd = np.random.default_rng(int(seed) + 65901)

    start_step = 0
    best_score = -1e9
    best_step = 0
    best_sd = None
    best_src = 'ema'
    history = []

    if resume_p.exists():
        rk = torch.load(resume_p, map_location='cpu', weights_only=False)
        model.load_state_dict(rk['model_state'], strict=True)
        ema_sd = {k: v.to(dev) for k, v in rk['ema_state'].items()}
        opt.load_state_dict(rk['opt_state'])
        rng_tr.bit_generator.state = rk['rng_tr_state']
        rng_hd.bit_generator.state = rk['rng_hd_state']
        start_step = int(rk['step'])
        best_score = float(rk['best_score'])
        best_step = int(rk['best_step'])
        best_sd = rk['best_sd']
        best_src = rk.get('best_src', 'ema')
        history = list(rk.get('history', []))
        print(f'[RESUME-S65M] {arm_name} from step={start_step}/{steps} (best={best_score*100:.2f}% @{best_step})', flush=True)

    cg_trainer = None
    if use_cudagraph and dev.type == 'cuda':
        b_proto = pool.sample_batch(bs_per_dom, np.random.default_rng(7), dev)
        cg_trainer = CUDAGraphTrainerS65M(
            model, b_proto, grad_accum=grad_accum, huber_beta=huber_beta,
            abduct_loss_weight=float(spec['abduct_loss_weight']),
            pwsb_prefix_xroot_weight=float(spec['pwsb_prefix_xroot_weight']),
            use_bf16=True,
        )

    def _eval_prospective_val(eval_sd: dict) -> Tuple[float, dict]:
        orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(eval_sd, strict=True)
        model.eval()
        pm_id, _ = predict_whatif_prospective_strict_s65l(model, val_pid_full, dev, bs=64)
        met_id = compute_decomposed_metrics_s65m(arm_name, val_pid_full, pm_id)
        sc_id = (
            0.55 * met_id['summary']['H1']['Passive_PosEff_R2']
            + 0.35 * met_id['summary']['H5']['Passive_PosEff_R2']
            + 0.10 * met_id['summary']['H1']['Passive_PosDisp_R2']
        )
        rec = dict(val_phys_id_h1_pe=met_id['summary']['H1']['Passive_PosEff_R2'],
                   val_phys_id_h5_pe=met_id['summary']['H5']['Passive_PosEff_R2'])
        if val_nom is not None:
            pm_n, _ = predict_whatif_prospective_strict_s65l(model, val_nom, dev, bs=64)
            met_n = compute_decomposed_metrics_s65m(arm_name, val_nom, pm_n)
            sc_n = (
                0.55 * met_n['summary']['H1']['Passive_PosEff_R2']
                + 0.35 * met_n['summary']['H5']['Passive_PosEff_R2']
                + 0.10 * met_n['summary']['H1']['Passive_PosDisp_R2']
            )
            rec['val_nom_h1_pe'] = met_n['summary']['H1']['Passive_PosEff_R2']
            rec['val_nom_h5_pe'] = met_n['summary']['H5']['Passive_PosEff_R2']
            score = 0.5 * sc_id + 0.5 * sc_n
        else:
            score = sc_id
        model.load_state_dict(orig_sd, strict=True)
        return float(score), rec

    t0 = time.monotonic()
    hdrop_p = float(cfg.get('train_hist_drop_prob', 0.10))
    gs_t = torch.tensor(0.25, device=dev)
    gw_t = torch.tensor(0.0, device=dev)
    sr_t = torch.tensor(0.0, device=dev)
    loss_acc = 0.0
    loss_cnt = 0

    for st in range(start_step + 1, steps + 1):
        if st <= warmup:
            cur_lr = lr * float(st) / float(warmup)
        else:
            prog = float(st - warmup) / float(max(1, steps - warmup))
            cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        if cg_trainer is not None:
            cg_trainer.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(int(grad_accum)):
            tf_h = int(rng_tr.integers(1, 4))
            b = pool.sample_batch(bs_per_dom, rng_tr, dev)
            b = _apply_hist_drop_s65m(b, hdrop_p, rng_hd, use_pwsb=bool(cfg['use_pwsb']))
            if cg_trainer is not None:
                step_loss += cg_trainer.micro_step(b, st, tf_h)
            else:
                model.train()
                sr_t.fill_(min(1.0, max(0.0, (float(st) - 600.0) / 1000.0)))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    l_m = compute_total_loss_s65m(
                        model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta,
                        abduct_loss_weight=float(spec['abduct_loss_weight']),
                        pwsb_prefix_xroot_weight=float(spec['pwsb_prefix_xroot_weight']),
                    ) / float(grad_accum)
                l_m.backward()
                step_loss += float(l_m.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        _update_ema(ema_sd, model, decay=ema_decay)
        loss_acc += step_loss
        loss_cnt += 1

        if st % 500 == 0 or st == steps:
            elapsed = time.monotonic() - t0
            steps_done = max(1, st - start_step)
            eta_m = (elapsed / steps_done) * (steps - st) / 60.0
            print(
                f'[{arm_name} @{st:5d}/{steps}] loss={loss_acc/max(1,loss_cnt):.4f} '
                f'lr={cur_lr:.2e} ({elapsed/60:.1f}m, eta={eta_m:.1f}m)',
                flush=True,
            )
            loss_acc, loss_cnt = 0.0, 0

        if st % int(eval_every) == 0 or st == steps:
            resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_anom_p, context=f'train_{arm_name}_st{st}')
            sc_ema, rec_ema = _eval_prospective_val(ema_sd)
            sc_raw, rec_raw = _eval_prospective_val(model.state_dict())
            pick_ema = sc_ema >= sc_raw
            sc_cur = sc_ema if pick_ema else sc_raw
            src_cur = 'ema' if pick_ema else 'raw'
            rec_cur = rec_ema if pick_ema else rec_raw
            if sc_cur > best_score:
                best_score = sc_cur
                best_step = st
                best_src = src_cur
                best_sd = {k: v.detach().cpu().clone() for k, v in (ema_sd if pick_ema else model.state_dict()).items()}
            history.append(dict(step=st, sc_ema=sc_ema, sc_raw=sc_raw, best_score=best_score, best_step=best_step, **rec_cur))
            print(
                f'  [VAL-S65M {arm_name} @{st:5d}] ema={sc_ema*100:+5.2f}% raw={sc_raw*100:+5.2f}% '
                f'val_pid_H1={rec_cur["val_phys_id_h1_pe"]*100:+5.2f}% best={best_score*100:+5.2f}% (@{best_step},{best_src})',
                flush=True,
            )
            # Atomic checkpoint resume save!
            tmp_r = resume_p.with_name(f'{resume_p.name}.pid{os.getpid()}.tmp')
            torch.save(dict(
                arm_name=arm_name, step=st, best_score=best_score, best_step=best_step, best_src=best_src,
                best_sd=best_sd, model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                ema_state={k: v.detach().cpu() for k, v in ema_sd.items()},
                opt_state=opt.state_dict(), rng_tr_state=rng_tr.bit_generator.state,
                rng_hd_state=rng_hd.bit_generator.state, history=history,
            ), tmp_r)
            os.replace(tmp_r, resume_p)
            dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=st, ecc_trace=ecc_trace))

    resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='end', step=steps, ecc_trace=ecc_trace,
                                     anomaly_save_path=ecc_anom_p, context=f'train_{arm_name}_end')
    dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=steps, ecc_trace=ecc_trace))

    final_sd = best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    payload = dict(
        arm_name=arm_name,
        spec=spec,
        model_cfg=cfg,
        seed=int(seed),
        n_train_roots=int(pool.total_roots()),
        steps=int(steps),
        actual_optimizer_updates=int(steps),
        best_step=int(best_step),
        best_score=float(best_score),
        best_src=best_src,
        init_sha256=init_sha,
        trained_sha256=_state_dict_sha256(final_sd),
        state_dict=final_sd,
        history=history,
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
        wall_sec=float(time.monotonic() - t0),
    )
    tmp_o = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    torch.save(payload, tmp_o)
    os.replace(tmp_o, out_p)
    print(f'[DONE-TRAIN-S65M] {arm_name} -> {out_p} (best={best_score*100:.2f}% @{best_step}, {payload["wall_sec"]/3600:.2f}h)', flush=True)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'train'])
    ap.add_argument('--arm', default='t3_actor_substep_abd_20k')
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--bs-per-dom', type=int, default=None)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()
    if args.cmd == 'verify':
        verify_models_t3_t4_t7_s65m(arms_to_verify=args.arms, device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'train':
        train_arm_s65m(
            args.arm, seed=args.seed, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
            steps_override=args.steps, eval_every=args.eval_every,
            device=args.device, gpu_uuid=args.gpu_uuid, use_cudagraph=(not args.no_cudagraph),
        )


if __name__ == '__main__':
    main()
