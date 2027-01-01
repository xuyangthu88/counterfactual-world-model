"""Stage 65o Unified World Model Trainer (`train_wm_s65o.py`) for Theme 3 (T4_hist6 4-Switch Ablations)
& Theme 4b (Single-Domain 196,608-Root Wide-Physics WMs: PushT 100% official demos eps 0..179;
CW3 Stage 65m episode-level mix 70% official GraspingPolicy/PPO2 replay + 30% contact_play, root mix disclosed in shard meta).

Strict Uniformity & Scientific Guarantees:
  - ALL 9 arms use the EXACT SAME unified trainer, micro-batch `B=16`, `grad_accum=8` (`eff_bs=128`),
    `hist_steps=6` (7 real frames + explicit `hist_valid` mask, ZERO frame duplication), `train_hist_drop_prob=0.10`,
    `lr=1.2e-3` cosine, `wd=1e-3`, `ema_decay=0.994`, `steps=20,000`, `seed=6501`, `val_phys_id` selection metric,
    and genuine `torch.cuda.CUDAGraph` acceleration (`CUDAGraphTrainerS65N`)!
  - Theme 3 (5 arms on Stage 65m wide-5x `327,680` roots = 8 domains x 40,960, `bs_per_dom=2`):
      1. `s65o_t4_anchor_all4_20k`   : Unified-trainer T4 all-4-switches-ON anchor (eliminates 65m vs 65o trainer confounding!).
      2. `s65o_t4_no_graph_hist_20k` : Switch 1 OFF (`use_graph_hist_abd=False`; conditional dependency: `use_actor_graph_hist` also inactive).
      3. `s65o_t4_no_actor_hist_20k` : Switch 2 OFF ONLY (`use_graph_hist_abd=True, use_actor_graph_hist=False`).
      4. `s65o_t4_no_substep_seq_20k`: Switch 3 OFF ONLY (`use_substep_act_seq=False`).
      5. `s65o_t4_no_abduct_loss_20k`: Switch 4 OFF ONLY (`abduct_loss_weight=0.0`).
  - Theme 4b (4 single-domain arms on Stage 65o `sd196k` `196,608` roots/dom = 24 shards x 8,192, `bs_per_dom=16`,
    exact `T4_hist6` architecture `hist_steps=6` all 4 switches ON, `init_mode='from_scratch_t4_hist6_arch'` explicitly disclosed):
      6. `s65o_sd196k_pusht_20k`
      7. `s65o_sd196k_cw_pushing_20k`
      8. `s65o_sd196k_cw_picking_20k`
      9. `s65o_sd196k_cw_stacking2_20k`
  - Atomic `.resume.pt` checkpoint/resume (full model/EMA/optimizer/CPU+CUDA+NumPy RNG/step/best_sd/ECC trace),
    per-arm `fcntl` file lock preventing double-writes, live ECC health (`gpu_health_s65o.py`, NO static GPU-8 ban!).
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _update_ema
from whatif.stage65.train_and_eval_s65 import ensure_ref_init_sd_s65
from whatif.stage65f.b1_ablations_s65f import _state_dict_sha256
from whatif.stage65g.collect_physrand_1m_s65g import raw_actions_to_node_torch_s65g
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import predict_whatif_prospective_strict_s65l
from whatif.stage65m_seven import DATA_S65M
from whatif.stage65m_seven.collect_wide_phys_6hist_s65m import (
    ROOTS_PER_SHARD_S65M,
    SHARDS_WIDE5X_PER_DOM_S65M,
)
from whatif.stage65m_seven.eval_seven_s65m import compute_decomposed_metrics_s65m
from whatif.stage65m_seven.train_seven_s65m import _slice_eval_split_hist, load_stage65m_eval_split
from whatif.stage65n_hist6_pwsb_ctrl.model_s65n import WhatIfS65N, build_cfg_s65n, compute_total_loss_s65n
from whatif.stage65n_hist6_pwsb_ctrl.train_s65n import _apply_hist_drop_s65n
from whatif.stage65o_t4_ablate_sd_ctrl import (
    CKPT_DIR_S65O,
    DATA_S65O,
    HIST_FRAMES_6_S65O,
    HIST_STEPS_6_S65O,
    RES_S65O,
    ROOTS_PER_SHARD_S65O,
    SHARDS_SD196K_PER_DOM_S65O,
    SINGLE_DOMAINS_S65O,
)
from whatif.stage65o_t4_ablate_sd_ctrl.cuda_graph_s65o import (
    CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
    CUDAGraphBackwardEngineS65O,
    CUDAGraphOptimizerStepS65O,
    export_portable_opt_state_s65o,
    prepare_capturable_adamw_s65o,
)
from whatif.stage65o_t4_ablate_sd_ctrl.gpu_health_s65o import (
    ecc_trace_valid_s65o,
    resolve_and_assert_cuda_gpu_s65o,
)

# Frozen Codex G_WM R4 approved `train_wm_s65o.py` SHA-256 (enables lossless exact-step resume &
# completed-checkpoint reuse across the pure CUDA Graph engineering upgrade with ZERO scientific drift!)
LEGACY_APPROVED_TRAIN_SHA256_S65O = '69d05caa7bbf56893ea9a186b01528d3e2674baa6d06c0daae153f43bc039bfc'


def _build_arm_specs_s65o() -> dict:
    t4_all4 = build_cfg_s65n(
        hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=True, use_substep_act_seq=True,
        use_pwsb=False, z_kin_dim=24, z_con_dim=24, allow_kin_to_passive=False,
    )
    arms = {
        's65o_t4_anchor_all4_20k': dict(
            theme='Theme3_T4_4switch_ablation',
            role='Unified-trainer T4_hist6 all-4-switches-ON anchor',
            init_mode='from_scratch_t4_hist6_arch',
            model_cfg=dict(t4_all4),
            data_mode='wide5x_all8',
            domains=list(OFFICIAL_DOMAINS_S54),
            bs_per_dom=2,
            grad_accum=8,
            steps=20000,
            abduct_loss_weight=1.0,
            dependency_note='All 4 switches active.',
        ),
        's65o_t4_no_graph_hist_20k': dict(
            theme='Theme3_T4_4switch_ablation',
            role='Switch 1 OFF: use_graph_hist_abd=False (actor_graph_hist conditionally deactivated)',
            init_mode='from_scratch_t4_hist6_arch',
            model_cfg=build_cfg_s65n(
                hist_steps=6, use_graph_hist_abd=False, use_actor_graph_hist=False, use_substep_act_seq=True,
                use_pwsb=False, z_kin_dim=24, z_con_dim=24, allow_kin_to_passive=False,
            ),
            data_mode='wide5x_all8',
            domains=list(OFFICIAL_DOMAINS_S54),
            bs_per_dom=2,
            grad_accum=8,
            steps=20000,
            abduct_loss_weight=1.0,
            dependency_note='use_actor_graph_hist requires use_graph_hist_abd=True in WhatIfS65M, so disabling graph_hist conditionally deactivates actor_graph_hist.',
        ),
        's65o_t4_no_actor_hist_20k': dict(
            theme='Theme3_T4_4switch_ablation',
            role='Switch 2 OFF ONLY: use_graph_hist_abd=True, use_actor_graph_hist=False (25D non-actor graph hist)',
            init_mode='from_scratch_t4_hist6_arch',
            model_cfg=build_cfg_s65n(
                hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=False, use_substep_act_seq=True,
                use_pwsb=False, z_kin_dim=24, z_con_dim=24, allow_kin_to_passive=False,
            ),
            data_mode='wide5x_all8',
            domains=list(OFFICIAL_DOMAINS_S54),
            bs_per_dom=2,
            grad_accum=8,
            steps=20000,
            abduct_loss_weight=1.0,
            dependency_note='Isolates actor-aware 80D contact-history graph vs non-actor 25D contact-history graph.',
        ),
        's65o_t4_no_substep_seq_20k': dict(
            theme='Theme3_T4_4switch_ablation',
            role='Switch 3 OFF ONLY: use_substep_act_seq=False (reverts ordered 5-substep action encoder to mean/norm)',
            init_mode='from_scratch_t4_hist6_arch',
            model_cfg=build_cfg_s65n(
                hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=True, use_substep_act_seq=False,
                use_pwsb=False, z_kin_dim=24, z_con_dim=24, allow_kin_to_passive=False,
            ),
            data_mode='wide5x_all8',
            domains=list(OFFICIAL_DOMAINS_S54),
            bs_per_dom=2,
            grad_accum=8,
            steps=20000,
            abduct_loss_weight=1.0,
            dependency_note='Isolates temporally-ordered 5-substep action sequence encoder.',
        ),
        's65o_t4_no_abduct_loss_20k': dict(
            theme='Theme3_T4_4switch_ablation',
            role='Switch 4 OFF ONLY: abduct_loss_weight=0.0 (cross-branch L_abduct disabled)',
            init_mode='from_scratch_t4_hist6_arch',
            model_cfg=dict(t4_all4),
            data_mode='wide5x_all8',
            domains=list(OFFICIAL_DOMAINS_S54),
            bs_per_dom=2,
            grad_accum=8,
            steps=20000,
            abduct_loss_weight=0.0,
            dependency_note='Isolates cross-branch factual-conditioned abduction loss L_abduct=0 vs 1.0.',
        ),
    }

    for dom in SINGLE_DOMAINS_S65O:
        src_desc = (
            '100% official Diffusion Policy demos (eps 0..179, wide physics)'
            if dom == 'pusht'
            else 'Stage 65m wide-physics CW_EPISODE_MIX_S65M (episode-level sampling mix: 70% official GraspingPolicy/PPO2 replay + 30% contact_play; exact root counts in shard mode_root_counts)'
        )
        arms[f's65o_sd196k_{dom}_20k'] = dict(
            theme='Theme4_single_domain_196k_wm',
            role=f'Single-domain T4_hist6 WM trained from scratch on 196,608 wide-physics roots ({dom}: {src_desc})',
            init_mode='from_scratch_t4_hist6_arch',
            model_cfg=dict(t4_all4),
            data_mode='sd196k_single',
            domains=[dom],
            bs_per_dom=16,
            grad_accum=8,
            steps=20000,
            abduct_loss_weight=1.0,
            dependency_note=(
                f'Pure single-domain from-scratch training on exact T4_hist6 architecture (no multi-domain weight warm-start); '
                f'data source={src_desc}.'
            ),
        )
    return arms


ARMS_S65O = _build_arm_specs_s65o()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def ckpt_path_s65o(arm_name: str, seed: int = 6501, steps_override: Optional[int] = None) -> Path:
    spec_steps = int(ARMS_S65O[arm_name]['steps'])
    if steps_override is not None and int(steps_override) != spec_steps:
        sd = CKPT_DIR_S65O / 'short_runs'
        sd.mkdir(parents=True, exist_ok=True)
        return sd / f'wm_s65o_{arm_name}_steps{int(steps_override)}_s{int(seed)}.pt'
    return CKPT_DIR_S65O / f'wm_s65o_{arm_name}_s{int(seed)}.pt'


def _shard_paths_for_mode_s65o(data_mode: str, domains: List[str]) -> Dict[str, List[Path]]:
    out = {}
    for dom in domains:
        if data_mode == 'wide5x_all8':
            out[dom] = [DATA_S65M / 'train_wide5x' / f'{dom}_shard{i}.pt' for i in range(SHARDS_WIDE5X_PER_DOM_S65M)]
        elif data_mode == 'sd196k_single':
            out[dom] = [DATA_S65O / dom / f'{dom}_shard{i}.pt' for i in range(SHARDS_SD196K_PER_DOM_S65O)]
        else:
            raise ValueError(f'Unknown data_mode={data_mode!r}')
    return out


def _shards_manifest_sha256_s65o(data_mode: str, domains: List[str]) -> str:
    h = hashlib.sha256()
    sp = _shard_paths_for_mode_s65o(data_mode, domains)
    for dom in sorted(domains):
        for p in sp[dom]:
            st = p.stat()
            h.update(f'{dom}:{p.name}:{st.st_size}:{int(st.st_mtime)}'.encode('utf-8'))
    return h.hexdigest()


class ShardPoolS65O:
    """In-memory multi-shard compact pool supporting BOTH `wide5x_all8` (327,680 roots) and `sd196k_single` (196,608 roots).
    Strictly NEVER leaks `phys_params` into any training batch!"""

    def __init__(self, data_mode: str, domains: List[str], hist_steps: int = HIST_STEPS_6_S65O):
        assert data_mode in ('wide5x_all8', 'sd196k_single')
        self.data_mode = data_mode
        self.domains = list(domains)
        self.hist_steps = int(hist_steps)
        self.hist_frames = self.hist_steps + 1
        self.dom_data = {}
        sp = _shard_paths_for_mode_s65o(data_mode, self.domains)

        for dom in self.domains:
            expected_n_shards = SHARDS_WIDE5X_PER_DOM_S65M if data_mode == 'wide5x_all8' else SHARDS_SD196K_PER_DOM_S65O
            expected_per_shard = ROOTS_PER_SHARD_S65M if data_mode == 'wide5x_all8' else ROOTS_PER_SHARD_S65O
            assert len(sp[dom]) == expected_n_shards, f'{dom}: expected {expected_n_shards} shards, got {len(sp[dom])}'
            shards = [torch.load(p, map_location='cpu', weights_only=False) for p in sp[dom]]
            # Strict per-shard structural validation across ALL 13 per-root compact tensors + exact 7-frame / 6-step history!
            # Kept strictly separate from `train_load_keys` so `phys_params` NEVER enters any training batch!
            all13_shard_root_keys = (
                'ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid',
                'a_raw_seq', 'ent_fut', 'pro_fut', 'valid_step_fut',
                'gt_contact_fut', 'ep_seed', 'ep_step', 'phys_params', 'ep_mode_id',
            )
            train_load_keys = (
                'ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid',
                'a_raw_seq', 'ent_fut', 'pro_fut', 'valid_step_fut',
            )
            def _assert_exact_nonbool_int(sh_d: dict, key: str, expected_val: int, tag: str):
                assert key in sh_d, f'{tag}: missing metadata key {key!r}'
                raw_v = sh_d[key]
                assert (not isinstance(raw_v, bool)) and isinstance(raw_v, int) and raw_v == expected_val, (
                    f'{tag}: {key}={raw_v!r} ({type(raw_v).__name__}) != exact int {expected_val}'
                )

            for sh_idx, sh in enumerate(shards):
                sh_tag = f'{dom} sh{sh_idx}'
                assert str(sh.get('domain')) == dom, f'{sh_tag}: domain mismatch {sh.get("domain")!r}'
                assert int(sh.get('domain_id', -1)) == int(DOMAIN_TO_ID[dom]), f'{sh_tag}: domain_id mismatch'
                _assert_exact_nonbool_int(sh, 'n_roots', int(expected_per_shard), sh_tag)
                _assert_exact_nonbool_int(sh, 'hist_frames', int(HIST_FRAMES_6_S65O), sh_tag)
                _assert_exact_nonbool_int(sh, 'hist_steps', int(HIST_STEPS_6_S65O), sh_tag)
                for rk in all13_shard_root_keys:
                    assert rk in sh and int(sh[rk].shape[0]) == int(expected_per_shard), (
                        f'{sh_tag}: tensor {rk} missing or dim0 != {expected_per_shard}'
                    )
                assert int(sh['ent_hist'].shape[1]) == HIST_FRAMES_6_S65O, f'{sh_tag}: ent_hist frames != 7'
                assert int(sh['pro_hist'].shape[1]) == HIST_FRAMES_6_S65O, f'{sh_tag}: pro_hist frames != 7'
                assert int(sh['hist_valid'].shape[1]) == HIST_FRAMES_6_S65O, f'{sh_tag}: hist_valid frames != 7'
                assert int(sh['act_hist_raw'].shape[1]) == HIST_STEPS_6_S65O, f'{sh_tag}: act_hist_raw steps != 6'
            dom_n = int(sum(int(sh['n_roots']) for sh in shards))
            expected_n = expected_n_shards * expected_per_shard
            assert dom_n == expected_n, f'{dom} ({data_mode}): expected {expected_n} roots, got {dom_n}'
            d = dict(
                domain=dom,
                domain_id=int(shards[0]['domain_id']),
                role=shards[0]['role'].float(),
                parts=shards[0]['parts'].float(),
                part_mask=shards[0]['part_mask'].float(),
                n_roots=dom_n,
            )
            for k in train_load_keys:
                t = torch.cat([sh[k] for sh in shards], dim=0)
                if k in ('ent_hist', 'pro_hist', 'hist_valid'):
                    t = t[:, -self.hist_frames:].contiguous()
                elif k == 'act_hist_raw':
                    t = t[:, -self.hist_steps:].contiguous()
                d[k] = t
            self.dom_data[dom] = d

    def total_roots(self) -> int:
        return int(sum(d['n_roots'] for d in self.dom_data.values()))

    def sample_batch(self, bs_per_dom: int, rng: np.random.Generator, device: torch.device) -> dict:
        parts = []
        for dom in self.domains:
            d = self.dom_data[dom]
            idx = rng.integers(0, d['n_roots'], size=int(bs_per_dom))
            idx_t = torch.from_numpy(idx).long()
            bs_d = int(len(idx))
            ahr = d['act_hist_raw'][idx_t].float()
            ars = d['a_raw_seq'][idx_t].float()
            parts.append(dict(
                ent_hist=d['ent_hist'][idx_t].float(),
                pro_hist=d['pro_hist'][idx_t].float(),
                act_hist_node=raw_actions_to_node_torch_s65g(dom, ahr),
                hist_valid=d['hist_valid'][idx_t].float(),
                a_node_seq=raw_actions_to_node_torch_s65g(dom, ars),
                ent_fut=d['ent_fut'][idx_t].float(),
                pro_fut=d['pro_fut'][idx_t].float(),
                valid_step_fut=d['valid_step_fut'][idx_t].float(),
                role=d['role'][None].expand(bs_d, -1, -1).contiguous(),
                parts=d['parts'][None].expand(bs_d, -1, -1, -1).contiguous(),
                part_mask=d['part_mask'][None].expand(bs_d, -1, -1).contiguous(),
                domain_id=torch.full((bs_d,), d['domain_id'], dtype=torch.long),
            ))
        batch = {k: torch.cat([p[k] for p in parts], dim=0).to(device, non_blocking=True) for k in parts[0].keys()}
        assert 'phys_params' not in batch
        return batch


def build_model_s65o(arm_name: str, seed: int, device, ref_scales: dict) -> Tuple[WhatIfS65N, dict]:
    spec = ARMS_S65O[arm_name]
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(spec['model_cfg'])
    m = WhatIfS65N(**cfg).to(device)
    m.load_scales_from_ref(ref_scales)
    assert m.dom_emb is None
    return m, cfg


def expected_train_fingerprint_s65o(
    arm_name: str, seed: int, steps: int, lr: float, wd_kin: float, wd_con: float,
    huber_beta: float, ema_decay: float,
) -> dict:
    spec = ARMS_S65O[arm_name]
    return dict(
        arm_name=arm_name,
        seed=int(seed),
        steps=int(steps),
        bs_per_dom=int(spec['bs_per_dom']),
        grad_accum=int(spec['grad_accum']),
        lr=float(lr),
        wd_kin=float(wd_kin),
        wd_con=float(wd_con),
        huber_beta=float(huber_beta),
        ema_decay=float(ema_decay),
        abduct_loss_weight=float(spec['abduct_loss_weight']),
        data_mode=spec['data_mode'],
        domains=list(spec['domains']),
        model_cfg=dict(spec['model_cfg']),
        train_shards_sha256=_shards_manifest_sha256_s65o(spec['data_mode'], spec['domains']),
        source_sha256=_sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py'),
        cuda_graph_source_sha256=_sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py'),
    )


def _train_fingerprint_compatible_s65o(saved_fp: Optional[dict], cur_fp: dict) -> Tuple[bool, str]:
    """Strict fingerprint validation supporting BOTH exact match AND approved Codex-R4 legacy upgrade
    (where EVERY scientific/data/hyperparam/model_cfg/shards key matches 100% identically and only
    `source_sha256` equals `LEGACY_APPROVED_TRAIN_SHA256_S65O` prior to adding `cuda_graph_source_sha256`)."""
    if not isinstance(saved_fp, dict):
        return False, 'not_a_dict'
    if saved_fp == cur_fp:
        return True, 'exact'
    legacy_keys = set(cur_fp.keys()) - {'cuda_graph_source_sha256'}
    if set(saved_fp.keys()) != legacy_keys:
        return False, 'key_set_mismatch'
    if saved_fp.get('source_sha256') != LEGACY_APPROVED_TRAIN_SHA256_S65O:
        return False, 'unapproved_source_sha256'
    for k in legacy_keys - {'source_sha256'}:
        if saved_fp.get(k) != cur_fp.get(k):
            return False, f'scientific_field_mismatch:{k}'
    return True, 'legacy_r4_cudagraph_upgrade'


def _validate_resume_opt_state_s65o(
    opt_state: dict,
    expected_param_groups: List[dict],
    expected_step: int,
) -> None:
    """Strictly verify resumed AdamW `opt_state` hyperparameters & step counters BEFORE `load_state_dict()`:
    prevents silent acceptance of tampered `weight_decay`, `betas`, `eps`, `amsgrad`, group param counts,
    or mismatched/non-integer/bool optimizer `step` values even when `resume_fingerprint` is untouched."""
    if not isinstance(opt_state, dict):
        raise RuntimeError('Resume opt_state must be a dict')
    saved_pgs = opt_state.get('param_groups')
    saved_st = opt_state.get('state')
    if not isinstance(saved_pgs, list) or not isinstance(saved_st, dict):
        raise RuntimeError('Resume opt_state missing param_groups list or state dict')
    if len(saved_pgs) != len(expected_param_groups):
        raise RuntimeError(f'Resume opt_state param_groups len mismatch: {len(saved_pgs)} != {len(expected_param_groups)}')
    all_pids = []
    for idx, (spg, epg) in enumerate(zip(saved_pgs, expected_param_groups)):
        if not isinstance(spg, dict):
            raise RuntimeError(f'Resume opt_state param_groups[{idx}] is not a dict')
        pg_pids = spg.get('params')
        if not isinstance(pg_pids, list) or len(pg_pids) != len(epg.get('params', [])):
            raise RuntimeError(
                f'Resume opt_state group[{idx}] param count mismatch: '
                f'{len(pg_pids) if isinstance(pg_pids, list) else type(pg_pids).__name__} != {len(epg.get("params", []))}'
            )
        for p_id in pg_pids:
            if isinstance(p_id, bool) or not isinstance(p_id, int) or p_id < 0:
                raise RuntimeError(f'Resume opt_state group[{idx}] invalid param id {p_id!r}')
            all_pids.append(p_id)
        for hk in ('weight_decay', 'eps', 'amsgrad'):
            sv = spg.get(hk)
            ev = epg.get(hk)
            if isinstance(ev, bool):
                if sv is not ev:
                    raise RuntimeError(f'Resume opt_state group[{idx}] {hk}={sv!r} != {ev!r}')
            else:
                if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)) or float(sv) != float(ev):
                    raise RuntimeError(f'Resume opt_state group[{idx}] {hk}={sv!r} != {ev!r}')
        sb = spg.get('betas')
        eb = epg.get('betas')
        if not isinstance(sb, (tuple, list)) or len(sb) != len(eb):
            raise RuntimeError(f'Resume opt_state group[{idx}] betas={sb!r} != {eb!r}')
        for b_i, (bsv, bev) in enumerate(zip(sb, eb)):
            if isinstance(bsv, bool) or not isinstance(bsv, (int, float)) or not math.isfinite(float(bsv)) or float(bsv) != float(bev):
                raise RuntimeError(f'Resume opt_state group[{idx}] betas[{b_i}]={bsv!r} != {bev!r}')

    pid_set = set(all_pids)
    if len(pid_set) != len(all_pids):
        raise RuntimeError(f'Resume opt_state duplicate param ids across param_groups ({len(pid_set)} unique vs {len(all_pids)} total)')
    expected_pid_set = set(range(len(all_pids)))
    if pid_set != expected_pid_set:
        raise RuntimeError(f'Resume opt_state param id coverage mismatch: expected 0..{len(all_pids)-1}')
    if int(expected_step) > 0:
        st_keys = set(saved_st.keys())
        if st_keys != pid_set:
            missing_k = sorted(pid_set - st_keys)[:5]
            extra_k = sorted(st_keys - pid_set)[:5]
            raise RuntimeError(
                f'Resume opt_state.state key set mismatch: missing={missing_k} ({len(pid_set - st_keys)}), '
                f'extra={extra_k} ({len(st_keys - pid_set)})'
            )
    for pid_k, pst in saved_st.items():
        if not isinstance(pst, dict) or 'step' not in pst:
            raise RuntimeError(f'Resume opt_state param[{pid_k}] missing step')
        if 'exp_avg' not in pst or 'exp_avg_sq' not in pst:
            raise RuntimeError(f'Resume opt_state param[{pid_k}] missing AdamW momentum buffers')
        sv = pst['step']
        if isinstance(sv, bool):
            raise RuntimeError(f'Resume opt_state param[{pid_k}] bool step={sv!r}')
        if torch.is_tensor(sv):
            if sv.ndim != 0 or sv.dtype == torch.bool:
                raise RuntimeError(f'Resume opt_state param[{pid_k}] invalid step tensor')
            val = sv.item()
            if isinstance(val, bool):
                raise RuntimeError(f'Resume opt_state param[{pid_k}] bool step scalar')
        elif isinstance(sv, (int, float)):
            val = sv
        else:
            raise RuntimeError(f'Resume opt_state param[{pid_k}] unsupported step type {type(sv).__name__}')
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer() or int(round(fv)) != int(expected_step):
            raise RuntimeError(f'Resume opt_state param[{pid_k}] step={sv!r} != expected_step={expected_step}')


def _validate_completed_ckpt_skip_s65o(
    ck_ex: dict,
    fp: dict,
    arm_name: str,
    seed: int,
    steps: int,
) -> Tuple[bool, str]:
    """Strict integrity verification before skipping an already-completed checkpoint:
    cross-checks fingerprint compatibility, top-level arm/seed/steps/updates/model_cfg/spec,
    live weight `state_dict` SHA-256 vs saved `trained_sha256`, and full ECC trace validity."""
    if not isinstance(ck_ex, dict):
        return False, 'not_a_dict'
    fp_ok, fp_mode = _train_fingerprint_compatible_s65o(ck_ex.get('resume_fingerprint'), fp)
    if not fp_ok:
        return False, f'fp:{fp_mode}'
    if str(ck_ex.get('arm_name')) != str(arm_name):
        return False, 'arm_name_mismatch'
    if isinstance(ck_ex.get('seed'), bool) or ck_ex.get('seed') != int(seed):
        return False, 'seed_mismatch'
    if isinstance(ck_ex.get('steps'), bool) or ck_ex.get('steps') != int(steps):
        return False, 'steps_mismatch'
    if isinstance(ck_ex.get('actual_optimizer_updates'), bool) or ck_ex.get('actual_optimizer_updates') != int(steps):
        return False, 'actual_updates_mismatch'
    if ck_ex.get('model_cfg') != fp['model_cfg']:
        return False, 'model_cfg_mismatch'
    sp_ex = ck_ex.get('spec')
    sp_ref = ARMS_S65O[arm_name]
    if not isinstance(sp_ex, dict):
        return False, 'missing_spec'
    if sp_ex != sp_ref:
        diff_keys = sorted((set(sp_ex.keys()) ^ set(sp_ref.keys())) | {k for k in sp_ref if sp_ex.get(k) != sp_ref.get(k)})
        return False, f'spec_mismatch:{",".join(diff_keys)}'
    sd_ex = ck_ex.get('state_dict')
    tr_sha = ck_ex.get('trained_sha256')
    if not isinstance(sd_ex, dict) or not isinstance(tr_sha, str) or _state_dict_sha256(sd_ex) != tr_sha:
        return False, 'state_dict_sha256_mismatch'
    if not ecc_trace_valid_s65o(ck_ex.get('ecc_trace'), expected_final_uuid=ck_ex.get('gpu_ref')):
        return False, 'ecc_trace_invalid'
    return True, fp_mode


def train_arm_s65o(
    arm_name: str,
    seed: int = 6501,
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
    allow_skip_existing: bool = True,
) -> Path:
    assert arm_name in ARMS_S65O, f'Unknown arm_name={arm_name}'
    spec = ARMS_S65O[arm_name]
    doms = list(spec['domains'])
    bs_per_dom = int(spec['bs_per_dom'])
    grad_accum = int(spec['grad_accum'])
    steps = int(steps_override) if steps_override is not None else int(spec['steps'])
    assert bs_per_dom * len(doms) * grad_accum == 128, 'Unified eff_bs MUST be 128!'

    CKPT_DIR_S65O.mkdir(parents=True, exist_ok=True)
    RES_S65O.mkdir(parents=True, exist_ok=True)
    lock_p = CKPT_DIR_S65O / f'.lock_{arm_name}_s{int(seed)}'
    lock_fd = open(lock_p, 'w')
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fd.close()
        raise RuntimeError(f'Another process already holds training lock for {arm_name}: {lock_p}')

    try:
        out_p = ckpt_path_s65o(arm_name, seed=seed, steps_override=steps_override)
        resume_p = out_p.with_suffix('.resume.pt')
        ecc_p = RES_S65O / f'ecc_trace_{arm_name}_st{steps}_s{int(seed)}.json'
        ecc_anom_p = RES_S65O / f'ecc_anomaly_{arm_name}_st{steps}_s{int(seed)}_pid{os.getpid()}.json'

        fp = expected_train_fingerprint_s65o(arm_name, seed, steps, lr, wd_kin, wd_con, huber_beta, ema_decay)
        if allow_skip_existing and out_p.exists():
            ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
            skip_ok, skip_mode = _validate_completed_ckpt_skip_s65o(ck_ex, fp, arm_name, seed, steps)
            if skip_ok:
                print(f'[SKIP-EXISTS-S65O] {out_p} (verified full ckpt+weights+ECC[{skip_mode}], updates={steps})', flush=True)
                return out_p

        dev = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        ecc_trace = []
        ecc_s = resolve_and_assert_cuda_gpu_s65o(
            dev, gpu_uuid=gpu_uuid, event='start', step=0, ecc_trace=ecc_trace,
            anomaly_save_path=ecc_anom_p, context=f'train_s65o_{arm_name}_start',
        )
        gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

        ref_scales = ensure_ref_init_sd_s65(seed=6501)
        model, cfg = build_model_s65o(arm_name, seed=seed, device=dev, ref_scales=ref_scales)
        init_sha = _state_dict_sha256(model.state_dict())

        pool = ShardPoolS65O(spec['data_mode'], doms, hist_steps=HIST_STEPS_6_S65O)
        val_pid_full = _slice_eval_split_hist(load_stage65m_eval_split('val_phys_id', domains=doms), HIST_STEPS_6_S65O)

        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        use_cg_cuda = bool(use_cudagraph and dev.type == 'cuda')
        opt = torch.optim.AdamW(
            model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con),
            capturable=use_cg_cuda,
            foreach=use_cg_cuda,
        )
        lr_min = 0.08 * lr
        warmup = 300
        rng_tr = np.random.default_rng(int(seed) + 65801)
        rng_hd = np.random.default_rng(int(seed) + 65901)

        start_step = 0
        actual_updates = 0
        prior_wall_sec = 0.0
        best_score = -1e9
        best_step = 0
        best_sd = None
        best_src = 'ema'
        history = []
        cg_history = []
        resume_migration_audit = None
        deferred_cpu_rng = None
        deferred_cuda_rng = None

        if resume_p.exists():
            rk = torch.load(resume_p, map_location='cpu', weights_only=False)
            fp_ok_r, fp_mode_r = _train_fingerprint_compatible_s65o(rk.get('resume_fingerprint'), fp)
            if not fp_ok_r:
                raise RuntimeError(f'Incompatible resume checkpoint {resume_p}: fingerprint mismatch ({fp_mode_r})!')
            if str(rk.get('arm_name')) != str(arm_name):
                raise RuntimeError(f'Incompatible resume checkpoint {resume_p}: arm_name={rk.get("arm_name")!r} != {arm_name!r}')
            r_step = int(rk['step'])
            r_upd = int(rk['actual_optimizer_updates'])
            assert 0 < r_step < steps and r_step == r_upd, f'Invalid resume step {r_step}/{r_upd} for target {steps}'
            _validate_resume_opt_state_s65o(rk.get('opt_state'), opt.param_groups, expected_step=r_step)
            model.load_state_dict(rk['model_state'], strict=True)
            ema_sd = {k: v.to(dev) for k, v in rk['ema_state'].items()}
            opt.load_state_dict(rk['opt_state'])
            rng_tr.bit_generator.state = rk['rng_tr_state']
            rng_hd.bit_generator.state = rk['rng_hd_state']
            deferred_cpu_rng = rk['torch_cpu_rng_state']
            deferred_cuda_rng = rk.get('torch_cuda_rng_state')
            start_step = r_step
            actual_updates = r_upd
            prior_wall_sec = float(rk.get('cumulative_wall_sec', 0.0))
            best_score = float(rk['best_score'])
            best_step = int(rk['best_step'])
            best_sd = rk['best_sd']
            best_src = rk.get('best_src', 'ema')
            history = list(rk.get('history', []))
            ecc_trace = list(rk['ecc_trace']) + ecc_trace
            cg_history = list(rk.get('cudagraph_history', []))
            if fp_mode_r == 'legacy_r4_cudagraph_upgrade':
                resume_migration_audit = dict(
                    mode=fp_mode_r,
                    migrated_at_step=int(start_step),
                    from_source_sha256=rk['resume_fingerprint']['source_sha256'],
                    to_source_sha256=fp['source_sha256'],
                    cuda_graph_source_sha256=fp['cuda_graph_source_sha256'],
                    scientific_fields_identical=True,
                )
            elif rk.get('resume_migration_audit') is not None:
                resume_migration_audit = rk.get('resume_migration_audit')
            print(
                f'[RESUME-S65O] {arm_name} from step={start_step}/{steps} '
                f'(fp={fp_mode_r}, best={best_score*100:.2f}% @{best_step})',
                flush=True,
            )

        cg_err_p = RES_S65O / f'cudagraph_error_{arm_name}_st{steps}_s{int(seed)}_pid{os.getpid()}.json'
        bw_cg: Optional[CUDAGraphBackwardEngineS65O] = None
        opt_cg: Optional[CUDAGraphOptimizerStepS65O] = None
        lr_t: Optional[torch.Tensor] = None
        win500_min_history: List[dict] = []
        cg_meta = dict(
            segment_start_step=start_step,
            requested=bool(use_cudagraph),
            strict_cudagraph=bool(use_cg_cuda),
            active=False,
            backward_active=False,
            optimizer_active=False,
            outside_pool_outputs=True,
            fallback_reason=None,
            fallback_step=None,
            capture_wall_sec=0.0,
            n_cg_micro_steps=0,
            n_eager_micro_steps=0,
            backward_stats=None,
            optimizer_stats=None,
            win500_min_history=win500_min_history,
            boundary_disclosure=CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
        )

        if use_cg_cuda and start_step < steps:
            model.train()
            # Ensure capturable=True + GPU lr_t + CUDA `step` tensors EVEN when resuming from legacy capturable=False `.resume.pt`!
            lr_t = prepare_capturable_adamw_s65o(opt, dev, init_lr=lr)
            b_proto = pool.sample_batch(bs_per_dom, np.random.default_rng(7), dev)
            # Strict zero-silent-fallback: both backward AND optimizer/EMA CUDA Graphs MUST capture cleanly!
            bw_cg = CUDAGraphBackwardEngineS65O(
                model, b_proto, grad_accum=grad_accum, huber_beta=huber_beta,
                abduct_loss_weight=float(spec['abduct_loss_weight']),
                pwsb_prefix_xroot_weight=0.0,
                use_bf16=True,
                strict_cudagraph=True,
                max_capture_retries=3,
                error_save_path=cg_err_p,
            )
            opt_cg = CUDAGraphOptimizerStepS65O(
                model, ema_sd, opt, lr_t, ema_decay=ema_decay, max_grad_norm=2.0,
                step_loss_acc_t=bw_cg.static_step_loss_acc,
                last_step_loss_t=bw_cg.static_last_step_loss,
                error_save_path=cg_err_p,
            )
            bw_cg.zero_grad()
            bw_cg.reset_step_loss_acc()
            cg_meta['backward_active'] = bool(bw_cg.captured_ok)
            cg_meta['optimizer_active'] = bool(opt_cg.captured_ok)
            cg_meta['active'] = bool(bw_cg.captured_ok and opt_cg.captured_ok)
            cg_meta['capture_wall_sec'] = float(bw_cg.capture_wall_sec + opt_cg.capture_wall_sec)
            cg_meta['backward_stats'] = bw_cg.stats()
            cg_meta['optimizer_stats'] = opt_cg.stats()
            print(
                f'[CUDAGRAPH-S65O] {arm_name}: CAPTURED OK '
                f'(bw={bw_cg.capture_wall_sec:.2f}s [cap={bw_cg.n_captures}], '
                f'opt_ema={opt_cg.capture_wall_sec:.2f}s [cap={opt_cg.n_captures}])',
                flush=True,
            )

        def _sync_cg_meta():
            if bw_cg is not None:
                cg_meta['backward_stats'] = bw_cg.stats()
                cg_meta['n_cg_micro_steps'] = int(bw_cg.n_replays)
                cg_meta['n_eager_micro_steps'] = int(bw_cg.n_fallbacks)
                cg_meta['backward_active'] = bool(bw_cg.captured_ok)
            if opt_cg is not None:
                cg_meta['optimizer_stats'] = opt_cg.stats()
                cg_meta['optimizer_active'] = bool(opt_cg.captured_ok)
            if bw_cg is not None and opt_cg is not None:
                cg_meta['active'] = bool(bw_cg.captured_ok and opt_cg.captured_ok)
            cg_meta['win500_min_history'] = list(win500_min_history)

        def _save_resume_ckpt_atomic(step_cur: int):
            _sync_cg_meta()
            cum_wall = prior_wall_sec + float(time.monotonic() - t0)
            tmp_r = resume_p.with_name(f'{resume_p.name}.pid{os.getpid()}.tmp')
            torch.save(dict(
                arm_name=arm_name,
                resume_fingerprint=fp,
                resume_migration_audit=resume_migration_audit,
                step=int(step_cur),
                actual_optimizer_updates=int(actual_updates),
                cumulative_wall_sec=cum_wall,
                best_score=best_score,
                best_step=best_step,
                best_src=best_src,
                best_sd=best_sd,
                model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                ema_state={k: v.detach().cpu() for k, v in ema_sd.items()},
                opt_state=export_portable_opt_state_s65o(opt),
                rng_tr_state=rng_tr.bit_generator.state,
                rng_hd_state=rng_hd.bit_generator.state,
                torch_cpu_rng_state=torch.get_rng_state(),
                torch_cuda_rng_state=(torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None),
                history=history,
                ecc_trace=list(ecc_trace),
                cudagraph_history=cg_history + [dict(cg_meta)],
            ), tmp_r)
            os.replace(tmp_r, resume_p)

        if deferred_cpu_rng is not None:
            torch.set_rng_state(deferred_cpu_rng)
        if dev.type == 'cuda' and deferred_cuda_rng is not None:
            torch.cuda.set_rng_state(deferred_cuda_rng, device=dev)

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
            rec = dict(
                val_phys_id_h1_pe=met_id['summary']['H1']['Passive_PosEff_R2'],
                val_phys_id_h5_pe=met_id['summary']['H5']['Passive_PosEff_R2'],
            )
            model.load_state_dict(orig_sd, strict=True)
            model.train()
            return float(sc_id), rec

        graceful_stop = {'flag': False}
        prev_sigusr1 = signal.getsignal(signal.SIGUSR1)

        def _on_sigusr1(_signum, _frame):
            graceful_stop['flag'] = True

        signal.signal(signal.SIGUSR1, _on_sigusr1)

        t0 = time.monotonic()
        t_win = t0
        hdrop_p = float(cfg.get('train_hist_drop_prob', 0.10))
        gs_t = torch.tensor(0.25, device=dev)
        gw_t = torch.tensor(0.0, device=dev)
        sr_t = torch.tensor(0.0, device=dev)
        loss_window_acc_t = torch.zeros((), device=dev, dtype=torch.float32)
        loss_acc = 0.0
        loss_cnt = 0

        try:
            for st in range(start_step + 1, steps + 1):
                model.train()
                if st <= warmup:
                    cur_lr = lr * float(st) / float(warmup)
                else:
                    prog = float(st - warmup) / float(max(1, steps - warmup))
                    cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))

                if bw_cg is not None and opt_cg is not None:
                    bw_cg.reset_step_loss_acc()
                    for _ in range(grad_accum):
                        tf_h = int(rng_tr.integers(1, 4))
                        b = pool.sample_batch(bs_per_dom, rng_tr, dev)
                        b = _apply_hist_drop_s65n(b, hdrop_p, rng_hd, use_pwsb=False)
                        bw_cg.micro_step_async(b, st, tf_h)
                    opt_cg.step(cur_lr)
                    actual_updates += 1
                    loss_window_acc_t.add_(bw_cg.static_last_step_loss)
                    loss_cnt += 1
                else:
                    for pg in opt.param_groups:
                        pg['lr'] = cur_lr
                    opt.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    sr_t.fill_(min(1.0, max(0.0, (float(st) - 600.0) / 1000.0)))
                    for _ in range(grad_accum):
                        tf_h = int(rng_tr.integers(1, 4))
                        b = pool.sample_batch(bs_per_dom, rng_tr, dev)
                        b = _apply_hist_drop_s65n(b, hdrop_p, rng_hd, use_pwsb=False)
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                            l_t = compute_total_loss_s65n(
                                model, b, gs_t, gw_t, sr_t, tf_h=tf_h,
                                huber_beta=huber_beta,
                                abduct_loss_weight=float(spec['abduct_loss_weight']),
                                pwsb_prefix_xroot_weight=0.0,
                            ) / float(grad_accum)
                        l_t.backward()
                        step_loss += float(l_t.item())
                        cg_meta['n_eager_micro_steps'] += 1
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    actual_updates += 1
                    _update_ema(ema_sd, model, decay=ema_decay)
                    loss_acc += step_loss
                    loss_cnt += 1

                if st % 500 == 0 or st == steps:
                    if bw_cg is not None and opt_cg is not None:
                        avg_loss = float(loss_window_acc_t.item()) / max(1, loss_cnt)
                        loss_window_acc_t.zero_()
                    else:
                        avg_loss = loss_acc / max(1, loss_cnt)
                        loss_acc = 0.0
                    if not math.isfinite(avg_loss):
                        raise RuntimeError(f'{arm_name} @{st}: non-finite average loss {avg_loss}!')
                    now_m = time.monotonic()
                    win_m = float((now_m - t_win) / 60.0)
                    t_win = now_m
                    win500_min_history.append(dict(step=int(st), n_steps=int(loss_cnt), wall_min=win_m))
                    loss_cnt = 0
                    elapsed = now_m - t0
                    steps_done = max(1, st - start_step)
                    eta_m = (elapsed / steps_done) * (steps - st) / 60.0
                    _sync_cg_meta()
                    bw_c = bw_cg.n_captures if bw_cg is not None else 0
                    opt_c = opt_cg.n_captures if opt_cg is not None else 0
                    bw_r = bw_cg.n_replays if bw_cg is not None else 0
                    opt_r = opt_cg.n_replays if opt_cg is not None else 0
                    bw_f = bw_cg.n_fallbacks if bw_cg is not None else int(cg_meta['n_eager_micro_steps'])
                    opt_f = opt_cg.n_fallbacks if opt_cg is not None else int(steps_done)
                    print(
                        f'[{arm_name} @{st:5d}/{steps}] loss={avg_loss:.4f} '
                        f'lr={cur_lr:.2e} cg={cg_meta["active"]} cg_bw={cg_meta["backward_active"]} cg_opt={cg_meta["optimizer_active"]} '
                        f'cap=({bw_c},{opt_c}) rep=({bw_r},{opt_r}) fb=({bw_f},{opt_f}) win500={win_m:.2f}m '
                        f'({elapsed/60:.1f}m, eta={eta_m:.1f}m)',
                        flush=True,
                    )

                saved_this_step = False
                if st % int(eval_every) == 0 or st == steps:
                    resolve_and_assert_cuda_gpu_s65o(
                        dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                        anomaly_save_path=ecc_anom_p, context=f'train_s65o_{arm_name}_st{st}',
                    )
                    sc_ema, rec_ema = _eval_prospective_val(ema_sd)
                    sc_raw, rec_raw = _eval_prospective_val(model.state_dict())
                    if bw_cg is not None and opt_cg is not None:
                        bw_cg.assert_pointers_invariant()
                        opt_cg.assert_pointers_invariant()
                        bw_cg.zero_grad()
                        bw_cg.reset_step_loss_acc()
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
                        f'  [VAL-S65O {arm_name} @{st:5d}] ema={sc_ema*100:+5.2f}% raw={sc_raw*100:+5.2f}% '
                        f'val_pid_H1={rec_cur["val_phys_id_h1_pe"]*100:+5.2f}% best={best_score*100:+5.2f}% (@{best_step},{best_src})',
                        flush=True,
                    )
                    if st < steps:
                        _save_resume_ckpt_atomic(st)
                        saved_this_step = True
                    dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=st, ecc_trace=ecc_trace))

                if graceful_stop['flag'] and st < steps:
                    if not saved_this_step:
                        resolve_and_assert_cuda_gpu_s65o(
                            dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                            anomaly_save_path=ecc_anom_p, context=f'train_s65o_{arm_name}_sigusr1_st{st}',
                        )
                        _save_resume_ckpt_atomic(st)
                        dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=st, ecc_trace=ecc_trace))
                    print(f'[GRACEFUL-SIGUSR1-S65O] {arm_name} saved exact step={st}/{steps} -> {resume_p}', flush=True)
                    if opt_cg is not None:
                        opt_cg.release()
                    if bw_cg is not None:
                        bw_cg.release()
                    sys.exit(75)
        finally:
            signal.signal(signal.SIGUSR1, prev_sigusr1)

        _sync_cg_meta()
        if opt_cg is not None:
            opt_cg.release()
        if bw_cg is not None:
            bw_cg.release()
        assert actual_updates == int(steps)
        resolve_and_assert_cuda_gpu_s65o(
            dev, gpu_uuid=gpu_ref, event='end', step=steps, ecc_trace=ecc_trace,
            anomaly_save_path=ecc_anom_p, context=f'train_s65o_{arm_name}_end',
        )
        dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=steps, ecc_trace=ecc_trace))

        final_sd = best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
        total_wall = prior_wall_sec + float(time.monotonic() - t0)
        payload = dict(
            arm_name=arm_name,
            spec=spec,
            model_cfg=cfg,
            seed=int(seed),
            n_train_roots=int(pool.total_roots()),
            steps=int(steps),
            actual_optimizer_updates=int(actual_updates),
            best_step=int(best_step),
            best_score=float(best_score),
            best_src=best_src,
            init_sha256=init_sha,
            trained_sha256=_state_dict_sha256(final_sd),
            resume_fingerprint=fp,
            resume_migration_audit=resume_migration_audit,
            state_dict=final_sd,
            history=history,
            cudagraph_meta=cg_meta,
            cudagraph_history=cg_history + [dict(cg_meta)],
            gpu_ref=gpu_ref,
            ecc_trace=ecc_trace,
            wall_sec=total_wall,
        )
        tmp_o = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
        torch.save(payload, tmp_o)
        os.replace(tmp_o, out_p)
        if resume_p.exists():
            resume_p.unlink(missing_ok=True)
        print(f'[DONE-TRAIN-S65O] {arm_name} -> {out_p} (best={best_score*100:.2f}% @{best_step}, {total_wall/3600:.2f}h)', flush=True)
        return out_p
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


def verify_wm_s65o(device: str = 'cuda:0', gpu_uuid: Optional[str] = None, seed: int = 6501) -> dict:
    """Fast pre-launch verification across ALL 5 Theme-3 switch configs (param count, active switch isolation,
    CUDA Graph capture + eager parity + speedup, and atomic checkpoint/resume step continuity)."""
    dev = torch.device(device)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_verify_wm_s65o_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_wm_s65o_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid
    ref_scales = ensure_ref_init_sd_s65(seed=6501)

    # 1. Verify exact switch isolation, backward+optimizer CUDA Graph parity, pointer invariance, and speedup
    # across ALL 5 Theme-3 arms + 1 Theme-4b single-domain arm (`s65o_sd196k_pusht_20k`)!
    verified_arms = [
        's65o_t4_anchor_all4_20k',
        's65o_t4_no_graph_hist_20k',
        's65o_t4_no_actor_hist_20k',
        's65o_t4_no_substep_seq_20k',
        's65o_t4_no_abduct_loss_20k',
        's65o_sd196k_pusht_20k',
    ]
    arm_checks = {}
    val_pid_1dom = _slice_eval_split_hist(load_stage65m_eval_split('val_phys_id', domains=['fetch_push', 'pusht']), 6)
    b_syn = {
        k: torch.cat([val_pid_1dom['fetch_push'][k][:8], val_pid_1dom['pusht'][k][:8]], dim=0).to(dev)
        for k in ('ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut', 'role', 'parts', 'part_mask', 'domain_id')
    }
    b_syn_sd = {
        k: val_pid_1dom['pusht'][k][:16].to(dev)
        for k in ('ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut', 'role', 'parts', 'part_mask', 'domain_id')
    }
    gs_t = torch.tensor(0.25, device=dev)
    gw_t = torch.tensor(0.0, device=dev)
    sr_t = torch.tensor(0.0, device=dev)

    for an in verified_arms:
        b_use = b_syn_sd if ARMS_S65O[an]['data_mode'] == 'sd196k_single' else b_syn
        m, cfg = build_model_s65o(an, seed=seed, device=dev, ref_scales=ref_scales)
        n_p = int(sum(p.numel() for p in m.parameters()))
        assert m.use_graph_hist_abd == bool(cfg['use_graph_hist_abd'])
        assert m.use_actor_graph_hist == bool(cfg['use_actor_graph_hist'] and cfg['use_graph_hist_abd'])
        assert m.use_substep_act_seq == bool(cfg['use_substep_act_seq'])
        assert m.hist_steps == 6

        # (a) Exact Backward + Optimizer/EMA CUDA Graph numerical parity vs eager (contact_dropout=0.0)
        orig_cd = m.contact_dropout
        m.contact_dropout = 0.0
        m_eg = copy.deepcopy(m)
        ema_cg = {k: v.detach().clone() for k, v in m.state_dict().items()}
        ema_eg = {k: v.detach().clone() for k, v in m_eg.state_dict().items()}
        opt_eg = torch.optim.AdamW(m_eg.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))
        opt_cg = torch.optim.AdamW(m.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3), capturable=True, foreach=True)
        lr_t = prepare_capturable_adamw_s65o(opt_cg, dev, init_lr=1.2e-3)

        bw_cg = CUDAGraphBackwardEngineS65O(
            m, b_use, grad_accum=8, huber_beta=2.5,
            abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']),
            pwsb_prefix_xroot_weight=0.0, use_bf16=True, strict_cudagraph=True,
        )
        opt_step_cg = CUDAGraphOptimizerStepS65O(
            m, ema_cg, opt_cg, lr_t, ema_decay=0.994, max_grad_norm=2.0,
            step_loss_acc_t=bw_cg.static_step_loss_acc, last_step_loss_t=bw_cg.static_last_step_loss,
        )
        # Verify pointer invariance across eval-style in-place load_state_dict round-trip
        sd_tmp = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(ema_cg, strict=True)
        m.load_state_dict(sd_tmp, strict=True)
        bw_cg.assert_pointers_invariant()
        opt_step_cg.assert_pointers_invariant()
        bw_cg.zero_grad()
        bw_cg.reset_step_loss_acc()

        tf_seq = (1, 2, 3, 1, 2, 3, 2, 1)
        lr_test = 9.5e-4
        for pg in opt_eg.param_groups:
            pg['lr'] = lr_test
        opt_eg.zero_grad(set_to_none=True)
        sr_t.fill_(min(1.0, max(0.0, (700.0 - 600.0) / 1000.0)))
        l_eg_tot = 0.0
        for h_tf in tf_seq:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                l_eg = compute_total_loss_s65n(
                    m_eg, b_use, gs_t, gw_t, sr_t, tf_h=h_tf, huber_beta=2.5,
                    abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']), pwsb_prefix_xroot_weight=0.0,
                ) / 8.0
            l_eg.backward()
            l_eg_tot += float(l_eg.item())
            bw_cg.micro_step_async(b_use, step=700, tf_h=h_tf)
        torch.cuda.synchronize(dev)
        max_g_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for p1, p2 in zip(m_eg.parameters(), m.parameters()) if p1.grad is not None
        )
        torch.nn.utils.clip_grad_norm_(m_eg.parameters(), 2.0)
        opt_eg.step()
        _update_ema(ema_eg, m_eg, decay=0.994)
        opt_step_cg.step(lr_test)
        torch.cuda.synchronize(dev)
        l_cg_tot = float(bw_cg.static_last_step_loss.item())
        l_diff = abs(l_eg_tot - l_cg_tot)
        max_p_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(m_eg.parameters(), m.parameters()))
        max_e_diff = max(float((ema_eg[k] - ema_cg[k]).abs().max().item()) for k in ema_eg)
        assert math.isfinite(l_cg_tot) and l_diff < 1e-3 and max_g_diff < 1e-2, f'{an}: CG bw diff loss={l_diff}, grad={max_g_diff}'
        assert max_p_diff < 1e-4 and max_e_diff < 1e-4, f'{an}: CG opt/EMA diff param={max_p_diff}, ema={max_e_diff}'

        bw_cg.release()
        opt_step_cg.release()
        del m_eg, ema_eg, opt_eg, opt_cg, ema_cg
        torch.cuda.empty_cache()

        # (b) Production speedup benchmark with real contact_dropout restored (2 full 8-microbatch steps -> min/500 steps)
        m.contact_dropout = orig_cd
        ema_b = {k: v.detach().clone() for k, v in m.state_dict().items()}
        opt_b = torch.optim.AdamW(m.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3), capturable=True, foreach=True)
        lr_b = prepare_capturable_adamw_s65o(opt_b, dev, init_lr=1.2e-3)
        torch.cuda.synchronize(dev)
        t_eg0 = time.perf_counter()
        for _ in range(2):
            opt_b.zero_grad(set_to_none=True)
            for h_tf in tf_seq:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                    loss_b = compute_total_loss_s65n(
                        m, b_use, gs_t, gw_t, sr_t, tf_h=h_tf, huber_beta=2.5,
                        abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']), pwsb_prefix_xroot_weight=0.0,
                    ) / 8.0
                loss_b.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt_b.step()
            _update_ema(ema_b, m, decay=0.994)
        torch.cuda.synchronize(dev)
        dt_eg_step = (time.perf_counter() - t_eg0) / 2.0
        torch.cuda.empty_cache()

        bw_b = CUDAGraphBackwardEngineS65O(
            m, b_use, grad_accum=8, huber_beta=2.5,
            abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']),
            pwsb_prefix_xroot_weight=0.0, use_bf16=True, strict_cudagraph=True,
        )
        opt_g_b = CUDAGraphOptimizerStepS65O(
            m, ema_b, opt_b, lr_b, ema_decay=0.994, max_grad_norm=2.0,
            step_loss_acc_t=bw_b.static_step_loss_acc, last_step_loss_t=bw_b.static_last_step_loss,
        )
        torch.cuda.synchronize(dev)
        t_cg0 = time.perf_counter()
        for st_b in range(2):
            for h_tf in tf_seq:
                bw_b.micro_step_async(b_use, step=1000 + st_b, tf_h=h_tf)
            opt_g_b.step(1.0e-3)
        torch.cuda.synchronize(dev)
        dt_cg_step = (time.perf_counter() - t_cg0) / 2.0
        sp_x = float(dt_eg_step / max(1e-6, dt_cg_step))
        assert sp_x > 1.0, f'{an}: CUDA Graph full-step speedup {sp_x:.3f}x <= 1.0!'
        bw_st = bw_b.stats()
        opt_st = opt_g_b.stats()
        assert bw_st['n_captures'] == 3 and bw_st['n_replays'] == 16 and bw_st['n_fallbacks'] == 0
        assert opt_st['n_captures'] == 1 and opt_st['n_replays'] == 2 and opt_st['n_fallbacks'] == 0
        opt_g_b.release()
        bw_b.release()

        arm_checks[an] = dict(
            n_params=n_p,
            data_mode=ARMS_S65O[an]['data_mode'],
            use_graph_hist_abd=m.use_graph_hist_abd,
            use_actor_graph_hist=m.use_actor_graph_hist,
            use_substep_act_seq=m.use_substep_act_seq,
            abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']),
            cg_loss_diff=l_diff,
            cg_max_grad_diff=max_g_diff,
            cg_opt_max_param_diff=max_p_diff,
            cg_opt_max_ema_diff=max_e_diff,
            pointer_invariance_after_eval_restore=True,
            eager_min_per_500_steps=float(dt_eg_step * 500.0 / 60.0),
            graph_min_per_500_steps=float(dt_cg_step * 500.0 / 60.0),
            timing_scope='2-step GPU compute benchmark linearly extrapolated to 500 steps (live continuous 500-step wall times reported separately in training logs)',
            cg_speedup_x=sp_x,
            backward_stats=bw_st,
            optimizer_stats=opt_st,
        )
        del m, ema_b, opt_b
        torch.cuda.empty_cache()

    # Check exact structural parameter differences between switches
    assert arm_checks['s65o_t4_anchor_all4_20k']['n_params'] == arm_checks['s65o_t4_no_abduct_loss_20k']['n_params']
    assert arm_checks['s65o_t4_anchor_all4_20k']['n_params'] == arm_checks['s65o_sd196k_pusht_20k']['n_params']
    assert arm_checks['s65o_t4_no_graph_hist_20k']['n_params'] < arm_checks['s65o_t4_no_actor_hist_20k']['n_params'] < arm_checks['s65o_t4_anchor_all4_20k']['n_params']
    assert arm_checks['s65o_t4_no_substep_seq_20k']['n_params'] < arm_checks['s65o_t4_anchor_all4_20k']['n_params']

    # 1b. Verify legacy Codex-R4 `.resume.pt` compatibility, B1 strict opt_state & completed-ckpt cross-checks,
    # AND B2 true portable optimizer reload round-trip + true `.resume.pt` save/load/RNG/continue parity!
    cur_fp_ref = expected_train_fingerprint_s65o('s65o_t4_no_actor_hist_20k', seed, 20000, 1.2e-3, 1e-3, 1e-3, 2.5, 0.994)
    assert _train_fingerprint_compatible_s65o(cur_fp_ref, cur_fp_ref) == (True, 'exact')
    legacy_fp_ok = {k: v for k, v in cur_fp_ref.items() if k != 'cuda_graph_source_sha256'}
    legacy_fp_ok['source_sha256'] = LEGACY_APPROVED_TRAIN_SHA256_S65O
    assert _train_fingerprint_compatible_s65o(legacy_fp_ok, cur_fp_ref) == (True, 'legacy_r4_cudagraph_upgrade')
    fp_tamper_rejections = {}
    for bad_tag, bad_fp in [
        ('unknown_source_sha', dict(legacy_fp_ok, source_sha256='0' * 64)),
        ('tampered_seed', dict(legacy_fp_ok, seed=9999)),
        ('tampered_abduct_weight', dict(legacy_fp_ok, abduct_loss_weight=0.0)),
        ('tampered_shards', dict(legacy_fp_ok, train_shards_sha256='f' * 64)),
        ('extra_unexpected_key', dict(legacy_fp_ok, extra_key=1)),
    ]:
        ok_b, rsn_b = _train_fingerprint_compatible_s65o(bad_fp, cur_fp_ref)
        assert not ok_b, f'Legacy fingerprint validator failed to reject {bad_tag}!'
        fp_tamper_rejections[bad_tag] = dict(rejected=True, reason=rsn_b)

    # Verify legacy `capturable=False` CPU-step AdamW state upgrades cleanly into `CUDAGraphOptimizerStepS65O`,
    # B1 rejects tampered opt_state hyperparams/steps & tampered completed ckpts, AND B2 performs a REAL
    # portable reload into a fresh optimizer + step-3 CUDA Graph update with parity against continuous eager!
    m_leg, _ = build_model_s65o('s65o_t4_no_actor_hist_20k', seed=seed, device=dev, ref_scales=ref_scales)
    opt_leg_src = torch.optim.AdamW(m_leg.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3), capturable=False)
    for p in m_leg.parameters():
        p.grad = torch.full_like(p, 1e-3)
    opt_leg_src.step()
    opt_leg_sd = copy.deepcopy(opt_leg_src.state_dict())

    # B1a: Strict opt_state validator acceptance & negative rejection matrix
    _validate_resume_opt_state_s65o(opt_leg_sd, opt_leg_src.param_groups, expected_step=1)
    opt_state_rejections = {}
    bad_opt_cases = []
    bad_wd = copy.deepcopy(opt_leg_sd)
    bad_wd['param_groups'][0]['weight_decay'] = 0.05
    bad_opt_cases.append(('tampered_weight_decay', bad_wd, 1))
    bad_beta = copy.deepcopy(opt_leg_sd)
    bad_beta['param_groups'][0]['betas'] = (0.5, 0.999)
    bad_opt_cases.append(('tampered_betas', bad_beta, 1))
    bad_eps = copy.deepcopy(opt_leg_sd)
    bad_eps['param_groups'][0]['eps'] = 1e-5
    bad_opt_cases.append(('tampered_eps', bad_eps, 1))
    bad_step_val = copy.deepcopy(opt_leg_sd)
    bad_step_val['state'][0]['step'] = torch.tensor(99.0)
    bad_opt_cases.append(('mismatched_step_val', bad_step_val, 1))
    bad_step_frac = copy.deepcopy(opt_leg_sd)
    bad_step_frac['state'][0]['step'] = torch.tensor(1.5)
    bad_opt_cases.append(('non_integer_step', bad_step_frac, 1))
    bad_step_bool = copy.deepcopy(opt_leg_sd)
    bad_step_bool['state'][0]['step'] = True
    bad_opt_cases.append(('bool_step', bad_step_bool, 1))
    bad_missing_one = copy.deepcopy(opt_leg_sd)
    del bad_missing_one['state'][0]
    bad_opt_cases.append(('missing_single_param_state', bad_missing_one, 1))
    bad_extra_key = copy.deepcopy(opt_leg_sd)
    bad_extra_key['state'][999999] = copy.deepcopy(opt_leg_sd['state'][0])
    bad_opt_cases.append(('extra_stray_param_state', bad_extra_key, 1))
    bad_dup_pid = copy.deepcopy(opt_leg_sd)
    bad_dup_pid['param_groups'][0]['params'][-1] = bad_dup_pid['param_groups'][0]['params'][0]
    bad_opt_cases.append(('duplicate_param_id_in_groups', bad_dup_pid, 1))
    for b_tag, b_osd, exp_st in bad_opt_cases:
        try:
            _validate_resume_opt_state_s65o(b_osd, opt_leg_src.param_groups, expected_step=exp_st)
            raise AssertionError(f'B1a failed to reject {b_tag}!')
        except RuntimeError as exc:
            opt_state_rejections[b_tag] = dict(rejected=True, message=str(exc))

    # B1b: Strict completed-ckpt skip cross-check acceptance & negative rejection matrix
    sd_leg_cpu = {k: v.detach().cpu().clone() for k, v in m_leg.state_dict().items()}
    sd_leg_sha = _state_dict_sha256(sd_leg_cpu)
    valid_ck_skip = dict(
        arm_name='s65o_t4_no_actor_hist_20k',
        spec=ARMS_S65O['s65o_t4_no_actor_hist_20k'],
        model_cfg=dict(cur_fp_ref['model_cfg']),
        seed=int(seed),
        steps=20000,
        actual_optimizer_updates=20000,
        trained_sha256=sd_leg_sha,
        resume_fingerprint=legacy_fp_ok,
        state_dict=sd_leg_cpu,
        gpu_ref=gpu_ref,
        ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='end')],
    )
    assert _validate_completed_ckpt_skip_s65o(valid_ck_skip, cur_fp_ref, 's65o_t4_no_actor_hist_20k', seed, 20000) == (True, 'legacy_r4_cudagraph_upgrade')
    ckpt_skip_rejections = {}
    bad_sd_cpu = {k: v.clone() for k, v in sd_leg_cpu.items()}
    first_fp_k = next(k for k, v in bad_sd_cpu.items() if v.is_floating_point())
    bad_sd_cpu[first_fp_k] = bad_sd_cpu[first_fp_k] + 0.1
    for b_tag, b_ck in [
        ('tampered_top_seed', dict(valid_ck_skip, seed=9999)),
        ('tampered_top_model_cfg', dict(valid_ck_skip, model_cfg=dict(cur_fp_ref['model_cfg'], use_actor_graph_hist=True))),
        ('tampered_top_spec_abduct', dict(valid_ck_skip, spec=dict(ARMS_S65O['s65o_t4_no_actor_hist_20k'], abduct_loss_weight=0.0))),
        ('tampered_top_spec_steps', dict(valid_ck_skip, spec=dict(ARMS_S65O['s65o_t4_no_actor_hist_20k'], steps=10000))),
        ('tampered_top_spec_init_mode', dict(valid_ck_skip, spec=dict(ARMS_S65O['s65o_t4_no_actor_hist_20k'], init_mode='pretrained_warmstart'))),
        ('tampered_state_dict_weights', dict(valid_ck_skip, state_dict=bad_sd_cpu)),
        ('invalid_ecc_trace', dict(valid_ck_skip, ecc_trace=[dict(ecc_s, event='start', ecc_uncorr_volatile=1), dict(ecc_s, event='end')])),
    ]:
        ok_sk, rsn_sk = _validate_completed_ckpt_skip_s65o(b_ck, cur_fp_ref, 's65o_t4_no_actor_hist_20k', seed, 20000)
        assert not ok_sk, f'B1b failed to reject {b_tag}!'
        ckpt_skip_rejections[b_tag] = dict(rejected=True, reason=rsn_sk)

    # Step 2: Legacy `capturable=False` -> `CUDAGraphOptimizerStepS65O` upgrade parity
    m_leg_eg = copy.deepcopy(m_leg)
    m_leg_cg = copy.deepcopy(m_leg)
    ema_leg_eg = {k: v.detach().clone() for k, v in m_leg_eg.state_dict().items()}
    ema_leg_cg = {k: v.detach().clone() for k, v in m_leg_cg.state_dict().items()}
    opt_leg_eg = torch.optim.AdamW(m_leg_eg.get_param_groups(lr=7.5e-4, wd_kin=1e-3, wd_con=1e-3), capturable=False)
    opt_leg_eg.load_state_dict(copy.deepcopy(opt_leg_sd))
    for pg in opt_leg_eg.param_groups:
        pg['lr'] = 7.5e-4
    opt_leg_cg = torch.optim.AdamW(m_leg_cg.get_param_groups(lr=7.5e-4, wd_kin=1e-3, wd_con=1e-3), capturable=True, foreach=True)
    opt_leg_cg.load_state_dict(copy.deepcopy(opt_leg_sd))
    lr_leg_t = prepare_capturable_adamw_s65o(opt_leg_cg, dev, init_lr=7.5e-4)
    opt_leg_g = CUDAGraphOptimizerStepS65O(m_leg_cg, ema_leg_cg, opt_leg_cg, lr_leg_t, ema_decay=0.994, max_grad_norm=2.0)
    for p1, p2 in zip(m_leg_eg.parameters(), m_leg_cg.parameters()):
        g_fix = torch.full_like(p1, 2e-3)
        p1.grad = g_fix.clone()
        p2.grad.copy_(g_fix)
    torch.nn.utils.clip_grad_norm_(m_leg_eg.parameters(), 2.0)
    opt_leg_eg.step()
    _update_ema(ema_leg_eg, m_leg_eg, decay=0.994)
    opt_leg_g.step(7.5e-4)
    torch.cuda.synchronize(dev)
    leg_p_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(m_leg_eg.parameters(), m_leg_cg.parameters()))
    leg_e_diff = max(float((ema_leg_eg[k] - ema_leg_cg[k]).abs().max().item()) for k in ema_leg_eg)
    assert leg_p_diff < 1e-6 and leg_e_diff < 1e-6, f'Legacy opt resume CG diff: param={leg_p_diff}, ema={leg_e_diff}'

    # B2: TRUE portable export -> disk `.resume.pt` save -> fresh load -> re-capture -> step-3 continuation + RNG continuity!
    port_sd = export_portable_opt_state_s65o(opt_leg_cg)
    assert all(isinstance(pg['lr'], float) for pg in port_sd['param_groups'])
    assert all(st['step'].device.type == 'cpu' and float(st['step'].item()) == 2.0 for st in port_sd['state'].values())
    _validate_resume_opt_state_s65o(port_sd, opt_leg_src.param_groups, expected_step=2)

    tmp_rt_p = RES_S65O / f'_verify_wm_resume_rt_pid{os.getpid()}.resume.pt'
    try:
        torch.manual_seed(12345)
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(12345)
        rng_tr_rt = np.random.default_rng(777)
        _ = rng_tr_rt.integers(0, 100, size=4)
        cpu_rng_saved = torch.get_rng_state()
        cuda_rng_saved = torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None
        np_rng_saved = copy.deepcopy(rng_tr_rt.bit_generator.state)
        ref_cpu_draw = torch.randn(8)
        ref_cuda_draw = torch.randn(8, device=dev)
        ref_np_draw = rng_tr_rt.integers(0, 1000, size=8)

        torch.save(dict(
            arm_name='s65o_t4_no_actor_hist_20k',
            resume_fingerprint=cur_fp_ref,
            step=2,
            actual_optimizer_updates=2,
            model_state={k: v.detach().cpu() for k, v in m_leg_cg.state_dict().items()},
            ema_state={k: v.detach().cpu() for k, v in ema_leg_cg.items()},
            opt_state=port_sd,
            rng_tr_state=np_rng_saved,
            torch_cpu_rng_state=cpu_rng_saved,
            torch_cuda_rng_state=cuda_rng_saved,
        ), tmp_rt_p)

        rk_rt = torch.load(tmp_rt_p, map_location='cpu', weights_only=False)
        assert _train_fingerprint_compatible_s65o(rk_rt['resume_fingerprint'], cur_fp_ref) == (True, 'exact')
        m_rt, _ = build_model_s65o('s65o_t4_no_actor_hist_20k', seed=seed + 1, device=dev, ref_scales=ref_scales)
        opt_rt = torch.optim.AdamW(m_rt.get_param_groups(lr=6.1e-4, wd_kin=1e-3, wd_con=1e-3), capturable=True, foreach=True)
        _validate_resume_opt_state_s65o(rk_rt['opt_state'], opt_rt.param_groups, expected_step=2)
        m_rt.load_state_dict(rk_rt['model_state'], strict=True)
        ema_rt = {k: v.to(dev) for k, v in rk_rt['ema_state'].items()}
        opt_rt.load_state_dict(rk_rt['opt_state'])
        lr_rt_t = prepare_capturable_adamw_s65o(opt_rt, dev, init_lr=6.1e-4)
        opt_rt_g = CUDAGraphOptimizerStepS65O(m_rt, ema_rt, opt_rt, lr_rt_t, ema_decay=0.994, max_grad_norm=2.0)

        # Deferred RNG restoration AFTER CUDA Graph capture must match reference draws bit-exactly!
        torch.set_rng_state(rk_rt['torch_cpu_rng_state'])
        if dev.type == 'cuda' and rk_rt['torch_cuda_rng_state'] is not None:
            torch.cuda.set_rng_state(rk_rt['torch_cuda_rng_state'], device=dev)
        rng_tr_rt2 = np.random.default_rng(1)
        rng_tr_rt2.bit_generator.state = rk_rt['rng_tr_state']
        assert torch.equal(torch.randn(8), ref_cpu_draw)
        assert torch.equal(torch.randn(8, device=dev), ref_cuda_draw)
        assert np.array_equal(rng_tr_rt2.integers(0, 1000, size=8), ref_np_draw)

        # Step 3 continuation parity: resumed CUDA Graph vs continuous eager!
        for pg in opt_leg_eg.param_groups:
            pg['lr'] = 6.1e-4
        for p1, p2 in zip(m_leg_eg.parameters(), m_rt.parameters()):
            g_fix3 = torch.full_like(p1, -1.5e-3)
            p1.grad = g_fix3.clone()
            p2.grad.copy_(g_fix3)
        torch.nn.utils.clip_grad_norm_(m_leg_eg.parameters(), 2.0)
        opt_leg_eg.step()
        _update_ema(ema_leg_eg, m_leg_eg, decay=0.994)
        opt_rt_g.step(6.1e-4)
        torch.cuda.synchronize(dev)
        rt_step3_p_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(m_leg_eg.parameters(), m_rt.parameters()))
        rt_step3_e_diff = max(float((ema_leg_eg[k] - ema_rt[k]).abs().max().item()) for k in ema_leg_eg)
        port_sd3 = export_portable_opt_state_s65o(opt_rt)
        _validate_resume_opt_state_s65o(port_sd3, opt_rt.param_groups, expected_step=3)
        assert rt_step3_p_diff < 1e-6 and rt_step3_e_diff < 1e-6, f'Portable reload step-3 diff: p={rt_step3_p_diff}, e={rt_step3_e_diff}'
        opt_rt_g.release()
    finally:
        tmp_rt_p.unlink(missing_ok=True)

    opt_leg_g.release()
    del m_leg, m_leg_eg, m_leg_cg, m_rt, opt_leg_src, opt_leg_eg, opt_leg_cg, opt_rt, ema_leg_eg, ema_leg_cg, ema_rt
    torch.cuda.empty_cache()

    # End-to-end smoke execution of eval_wm_s65o pipeline (Full/Ego/Passive R2+RMSE H1&H5, H1_mean Contact AP&AUROC,
    # M-ID, Protocol 1A, Protocol 1B offline + strict causal-past-only) guaranteeing ZERO None/KeyError/TypeError!
    from whatif.stage65m_seven.eval_abduct_deconfounded_s65m import (
        PHYS_TWIN_EVAL_PATH_S65M,
        eval_kin_matched_donor_decomp_s65m,
        eval_same_root_phys_twin_s65m,
    )
    from whatif.stage65n_hist6_pwsb_ctrl.eval_s65n import (
        build_mid_repr_map_s65n,
        compute_mid_probes_s65n,
        compute_unified_contact_and_kin2passive_s65n,
    )
    from whatif.stage65o_t4_ablate_sd_ctrl.eval_wm_s65o import (
        _extract_headline_s65o,
        _select_strict_past_only_donor_pair_s65o,
        compute_ego_and_full_rmse_s65o,
        eval_protocol_1b_strict_past_only_s65o,
    )
    m_ev, _ = build_model_s65o('s65o_t4_anchor_all4_20k', seed=seed, device=dev, ref_scales=ref_scales)
    m_ev.eval()
    smoke_doms_ev = ['fetch_push', 'pusht']
    ev_ood_raw = load_stage65m_eval_split('test_phys_ood', domains=smoke_doms_ev)
    ev_ood_al = _slice_eval_split_hist(ev_ood_raw, 6)
    ev_sub = {
        d: {k: (v[:64] if torch.is_tensor(v) and int(v.shape[0]) > 64 else v) for k, v in ev_ood_al[d].items()}
        for d in smoke_doms_ev
    }
    pm_ev, _ = predict_whatif_prospective_strict_s65l(m_ev, ev_sub, dev, bs=32)
    met_ev = compute_decomposed_metrics_s65m('smoke_eval', ev_sub, pm_ev)
    rmse_ev = compute_ego_and_full_rmse_s65o(ev_sub, pm_ev)
    uc_ev = compute_unified_contact_and_kin2passive_s65n(m_ev, ev_sub, dev, smoke_doms_ev, gate_soft=0.25)
    mid_ev = compute_mid_probes_s65n(ev_sub, build_mid_repr_map_s65n(ev_sub, pm_ev, dev, smoke_doms_ev), smoke_doms_ev)
    twin_full = torch.load(PHYS_TWIN_EVAL_PATH_S65M, map_location='cpu', weights_only=False)
    r1a_ev = eval_same_root_phys_twin_s65m(m_ev, twin_full, dev, bs=32, domains=smoke_doms_ev)
    r1b_ev = eval_kin_matched_donor_decomp_s65m(m_ev, ev_ood_raw, dev, bs=32, domains=smoke_doms_ev)
    r1b_strict_ev = eval_protocol_1b_strict_past_only_s65o(m_ev, ev_ood_raw, dev, bs=32, domains=smoke_doms_ev)

    # Perturbation-invariance proof for strict causal-past-only Protocol 1B matching (ZERO direct OR indirect future info!):
    # Corrupt target future tensors (ent_fut, pro_fut, gt_contact_fut) AND corrupt all later same-ep roots (> step_ref)
    # and assert matched donor pair (same_idx, diff_idx, valid_mask) is BIT-EXACTLY UNCHANGED!
    d_fp = ev_ood_raw['fetch_push']
    si_0, di_0, pa_0 = _select_strict_past_only_donor_pair_s65o(d_fp, 'fetch_push')
    vm_0 = pa_0['valid_mask']
    valid_idxs = [int(k) for k in torch.nonzero(vm_0, as_tuple=False).flatten().tolist()]
    assert len(valid_idxs) > 0, 'Expected valid strict past-only matches on fetch_push!'
    i_ref = valid_idxs[0]
    seed_ref = int(d_fp['ep_seed'][i_ref].item())
    step_ref = int(d_fp['ep_step'][i_ref].item())
    d_pert = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d_fp.items()}
    # Aggressively corrupt target root's future tensors AND all same-ep future roots (`step > step_ref`)!
    d_pert['ent_fut'][i_ref] = 999.0
    d_pert['pro_fut'][i_ref] = -999.0
    if 'gt_contact_fut' in d_pert:
        d_pert['gt_contact_fut'][i_ref] = 1 - d_pert['gt_contact_fut'][i_ref]
    n_later_corrupted = 0
    for j_k in range(int(len(d_pert['ep_seed']))):
        if int(d_pert['ep_seed'][j_k].item()) == seed_ref and int(d_pert['ep_step'][j_k].item()) > step_ref:
            d_pert['ent_hist'][j_k] = d_pert['ent_hist'][j_k] + 50.0
            n_later_corrupted += 1
    si_1, di_1, pa_1 = _select_strict_past_only_donor_pair_s65o(d_pert, 'fetch_push')
    assert bool(pa_1['valid_mask'][i_ref].item()) == bool(vm_0[i_ref].item())
    assert int(si_1[i_ref].item()) == int(si_0[i_ref].item())
    assert int(di_1[i_ref].item()) == int(di_0[i_ref].item())
    assert float(pa_0['max_matched_same_phys_linf']) <= 1e-6

    hl_smoke = _extract_headline_s65o(
        met_ev, rmse_ev, uc_ev, mid_ev,
        met_ev, rmse_ev, uc_ev, mid_ev,
        met_ev, rmse_ev, uc_ev, mid_ev,
        r1a_ev, r1b_ev, r1b_strict_ev,
    )
    assert hl_smoke['abduction']['p1b_ood_offline_net_phys_delta'] is not None
    assert hl_smoke['abduction']['p1b_ood_causal_past_net_phys_delta'] is not None
    assert hl_smoke['abduction']['p1b_ood_causal_past_total_pairs'] > 0
    assert r1b_strict_ev['zero_target_future_in_matching'] is True

    # Verify abduction integrity validator rejects None when n_domains_valid > 0, rejects invalid/missing raw types
    # (True, False, 1.9, -1, '2', missing) on BOTH offline 1B and strict 1B, and accepts legal None when == 0!
    bad_p1b_cases = [
        dict(summary=dict(H1=dict(n_domains_valid=2, net_pure_phys_gap_eff_r2=None)), total_valid_matched_pairs=0, per_domain={}),
        dict(summary=dict(H1=dict(n_domains_valid=True, net_pure_phys_gap_eff_r2=0.01)), total_valid_matched_pairs=1, per_domain={}),
        dict(summary=dict(H1=dict(n_domains_valid=False, net_pure_phys_gap_eff_r2=None)), total_valid_matched_pairs=0, per_domain={}),
        dict(summary=dict(H1=dict(n_domains_valid=1.9, net_pure_phys_gap_eff_r2=0.01)), total_valid_matched_pairs=1, per_domain={}),
        dict(summary=dict(H1=dict(n_domains_valid=-1, net_pure_phys_gap_eff_r2=None)), total_valid_matched_pairs=0, per_domain={}),
        dict(summary=dict(H1=dict(n_domains_valid='2', net_pure_phys_gap_eff_r2=0.01)), total_valid_matched_pairs=1, per_domain={}),
        dict(summary=dict(H1=dict(net_pure_phys_gap_eff_r2=0.01)), total_valid_matched_pairs=1, per_domain={}),
    ]
    n_invalid_abd_rejected = 0
    for bad_case in bad_p1b_cases:
        for slot in ('offline', 'strict'):
            threw = False
            try:
                _extract_headline_s65o(
                    met_ev, rmse_ev, uc_ev, mid_ev, met_ev, rmse_ev, uc_ev, mid_ev, met_ev, rmse_ev, uc_ev, mid_ev,
                    r1a_ev, (bad_case if slot == 'offline' else r1b_ev), (bad_case if slot == 'strict' else r1b_strict_ev),
                )
            except ValueError:
                threw = True
            assert threw, f'Expected ValueError for invalid {slot} p1b case: {bad_case}'
            n_invalid_abd_rejected += 1
    r1b_zero = dict(summary=dict(H1=dict(n_domains_valid=0, net_pure_phys_gap_eff_r2=None)), total_valid_matched_pairs=0, per_domain={})
    hl_zero = _extract_headline_s65o(met_ev, rmse_ev, uc_ev, mid_ev, met_ev, rmse_ev, uc_ev, mid_ev, met_ev, rmse_ev, uc_ev, mid_ev, r1a_ev, r1b_zero, r1b_zero)
    assert hl_zero['abduction']['p1b_ood_offline_net_phys_delta'] is None
    assert hl_zero['abduction']['p1b_ood_causal_past_net_phys_delta'] is None

    del m_ev
    torch.cuda.empty_cache()

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_wm_s65o_end',
    )
    ver = dict(
        all_passed=True,
        arm_checks=arm_checks,
        cudagraph_upgrade_checks=dict(
            legacy_r4_fingerprint_accepted=True,
            legacy_r4_tampered_cases_rejected=len(fp_tamper_rejections),
            legacy_r4_tampered_cases=fp_tamper_rejections,
            b1_opt_state_tampered_cases_rejected=len(opt_state_rejections),
            b1_opt_state_tampered_cases=opt_state_rejections,
            b1_completed_ckpt_skip_tampered_cases_rejected=len(ckpt_skip_rejections),
            b1_completed_ckpt_skip_tampered_cases=ckpt_skip_rejections,
            legacy_capturable_adamw_upgrade_param_diff=leg_p_diff,
            legacy_capturable_adamw_upgrade_ema_diff=leg_e_diff,
            portable_opt_state_disk_reload_step3_param_diff=rt_step3_p_diff,
            portable_opt_state_disk_reload_step3_ema_diff=rt_step3_e_diff,
            deferred_rng_bit_exact_after_recapture=True,
            portable_opt_state_roundtrip_ok=True,
            boundary_disclosure=CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
        ),
        eval_pipeline_smoke_headline=dict(
            H1_ego_disp_r2=hl_smoke['wide_phys_ood']['H1_ego_disp_r2'],
            H1_ego_eff_rmse=hl_smoke['wide_phys_ood']['H1_ego_eff_rmse'],
            H5_ego_eff_rmse=hl_smoke['wide_phys_ood']['H5_ego_eff_rmse'],
            H1_full_eff_rmse=hl_smoke['wide_phys_ood']['H1_full_eff_rmse'],
            H1_passive_eff_rmse=hl_smoke['wide_phys_ood']['H1_passive_eff_rmse'],
            contact_H1_mean_ap=hl_smoke['wide_phys_ood']['contact_H1_mean_ap'],
            contact_H1_mean_auroc=hl_smoke['wide_phys_ood']['contact_H1_mean_auroc'],
            abduction=hl_smoke['abduction'],
            strict_past_only_future_perturbation_invariant=True,
            strict_past_only_n_later_roots_corrupted=n_later_corrupted,
            abduction_missing_field_rejected=True,
            abduction_invalid_cases_rejected_count=n_invalid_abd_rejected,
            abduction_zero_domain_legal_none_accepted=True,
        ),
        source_sha256={
            'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/eval_wm_s65o.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/eval_wm_s65o.py'),
        },
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
    )
    dump_strict_json(RES_S65O / 'verify_wm_s65o.json', ver)
    print('[VERIFY-WM-S65O] ALL 5 SWITCH ARMS + SD196K + FULL BACKWARD/OPT CUDA GRAPH PARITY & SPEEDUP PASSED!', flush=True)
    return ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['verify', 'train'], required=True)
    ap.add_argument('--arm', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    ap.add_argument('--no-skip-existing', action='store_true')
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_wm_s65o(device=args.device, gpu_uuid=args.gpu_uuid, seed=args.seed)
    else:
        assert args.arm in ARMS_S65O, f'Specify --arm in {sorted(ARMS_S65O)}'
        train_arm_s65o(
            arm_name=args.arm,
            seed=args.seed,
            steps_override=args.steps,
            device=args.device,
            gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph),
            allow_skip_existing=(not args.no_skip_existing),
        )


if __name__ == '__main__':
    main()
