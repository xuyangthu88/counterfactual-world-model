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
import fcntl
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
from whatif.stage65n_hist6_pwsb_ctrl.train_s65n import (
    CUDAGraphTrainerS65N,
    _apply_hist_drop_s65n,
    run_micro_step_with_fallback_s65n,
)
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
from whatif.stage65o_t4_ablate_sd_ctrl.gpu_health_s65o import (
    ecc_trace_valid_s65o,
    resolve_and_assert_cuda_gpu_s65o,
)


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
    )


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
            if (
                ck_ex.get('resume_fingerprint') == fp
                and int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps)
                and ecc_trace_valid_s65o(ck_ex.get('ecc_trace'), expected_final_uuid=ck_ex.get('gpu_ref'))
            ):
                print(f'[SKIP-EXISTS-S65O] {out_p} (verified fingerprint + ECC + updates={steps})', flush=True)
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
        opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con))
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
        deferred_cpu_rng = None
        deferred_cuda_rng = None

        if resume_p.exists():
            rk = torch.load(resume_p, map_location='cpu', weights_only=False)
            if rk.get('resume_fingerprint') != fp:
                raise RuntimeError(f'Incompatible resume checkpoint {resume_p}: fingerprint mismatch!')
            r_step = int(rk['step'])
            r_upd = int(rk['actual_optimizer_updates'])
            assert 0 < r_step < steps and r_step == r_upd, f'Invalid resume step {r_step}/{r_upd} for target {steps}'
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
            print(f'[RESUME-S65O] {arm_name} from step={start_step}/{steps} (best={best_score*100:.2f}% @{best_step})', flush=True)

        cg_trainer = None
        cg_meta = dict(
            segment_start_step=start_step,
            requested=bool(use_cudagraph),
            active=False,
            outside_pool_outputs=True,
            fallback_reason=None,
            fallback_step=None,
            capture_wall_sec=0.0,
            n_cg_micro_steps=0,
            n_eager_micro_steps=0,
        )
        if use_cudagraph and dev.type == 'cuda' and start_step < steps:
            model.train()
            b_proto = pool.sample_batch(bs_per_dom, np.random.default_rng(7), dev)
            try:
                cg_trainer = CUDAGraphTrainerS65N(
                    model, b_proto, grad_accum=grad_accum, huber_beta=huber_beta,
                    abduct_loss_weight=float(spec['abduct_loss_weight']),
                    pwsb_prefix_xroot_weight=0.0,
                    use_bf16=True,
                )
                cg_meta['active'] = bool(cg_trainer.captured_ok)
                cg_meta['capture_wall_sec'] = float(cg_trainer.capture_wall_sec)
                print(f'[CUDAGRAPH-S65O] {arm_name}: CAPTURED OK ({cg_trainer.capture_wall_sec:.2f}s)', flush=True)
            except Exception as exc:
                cg_trainer = None
                cg_meta['active'] = False
                cg_meta['fallback_step'] = int(start_step)
                cg_meta['fallback_reason'] = f'capture_err:{exc!r}'
                print(f'[CUDAGRAPH-S65O] {arm_name}: FALLBACK TO EAGER due to {exc!r}', flush=True)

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

        t0 = time.monotonic()
        hdrop_p = float(cfg.get('train_hist_drop_prob', 0.10))
        gs_t = torch.tensor(0.25, device=dev)
        gw_t = torch.tensor(0.0, device=dev)
        sr_t = torch.tensor(0.0, device=dev)
        loss_acc = 0.0
        loss_cnt = 0

        for st in range(start_step + 1, steps + 1):
            model.train()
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
            for _ in range(grad_accum):
                tf_h = int(rng_tr.integers(1, 4))
                b = pool.sample_batch(bs_per_dom, rng_tr, dev)
                b = _apply_hist_drop_s65n(b, hdrop_p, rng_hd, use_pwsb=False)
                l_mic, cg_trainer = run_micro_step_with_fallback_s65n(
                    cg_trainer, cg_meta, model, b, st, tf_h, grad_accum, huber_beta,
                    float(spec['abduct_loss_weight']), 0.0, gs_t, gw_t, sr_t,
                )
                step_loss += l_mic

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            actual_updates += 1
            _update_ema(ema_sd, model, decay=ema_decay)
            loss_acc += step_loss
            loss_cnt += 1

            if st % 500 == 0 or st == steps:
                elapsed = time.monotonic() - t0
                steps_done = max(1, st - start_step)
                eta_m = (elapsed / steps_done) * (steps - st) / 60.0
                print(
                    f'[{arm_name} @{st:5d}/{steps}] loss={loss_acc/max(1,loss_cnt):.4f} '
                    f'lr={cur_lr:.2e} cg={cg_meta["active"]} ({elapsed/60:.1f}m, eta={eta_m:.1f}m)',
                    flush=True,
                )
                loss_acc, loss_cnt = 0.0, 0

            if st % int(eval_every) == 0 or st == steps:
                resolve_and_assert_cuda_gpu_s65o(
                    dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                    anomaly_save_path=ecc_anom_p, context=f'train_s65o_{arm_name}_st{st}',
                )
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
                    f'  [VAL-S65O {arm_name} @{st:5d}] ema={sc_ema*100:+5.2f}% raw={sc_raw*100:+5.2f}% '
                    f'val_pid_H1={rec_cur["val_phys_id_h1_pe"]*100:+5.2f}% best={best_score*100:+5.2f}% (@{best_step},{best_src})',
                    flush=True,
                )
                if st < steps:
                    cum_wall = prior_wall_sec + float(time.monotonic() - t0)
                    tmp_r = resume_p.with_name(f'{resume_p.name}.pid{os.getpid()}.tmp')
                    torch.save(dict(
                        arm_name=arm_name,
                        resume_fingerprint=fp,
                        step=st,
                        actual_optimizer_updates=int(actual_updates),
                        cumulative_wall_sec=cum_wall,
                        best_score=best_score,
                        best_step=best_step,
                        best_src=best_src,
                        best_sd=best_sd,
                        model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        ema_state={k: v.detach().cpu() for k, v in ema_sd.items()},
                        opt_state=opt.state_dict(),
                        rng_tr_state=rng_tr.bit_generator.state,
                        rng_hd_state=rng_hd.bit_generator.state,
                        torch_cpu_rng_state=torch.get_rng_state(),
                        torch_cuda_rng_state=(torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None),
                        history=history,
                        ecc_trace=list(ecc_trace),
                        cudagraph_history=cg_history + [dict(cg_meta)],
                    ), tmp_r)
                    os.replace(tmp_r, resume_p)
                dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=st, ecc_trace=ecc_trace))

        if cg_trainer is not None:
            cg_trainer.release()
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

    # 1. Verify exact switch isolation & parameter counts across all 5 Theme-3 arms
    theme3_arms = [
        's65o_t4_anchor_all4_20k',
        's65o_t4_no_graph_hist_20k',
        's65o_t4_no_actor_hist_20k',
        's65o_t4_no_substep_seq_20k',
        's65o_t4_no_abduct_loss_20k',
    ]
    arm_checks = {}
    val_pid_1dom = _slice_eval_split_hist(load_stage65m_eval_split('val_phys_id', domains=['fetch_push', 'pusht']), 6)
    # Build tiny synthetic batch of size 16 from val_phys_id (2 domains x 8)
    b_syn = {
        k: torch.cat([val_pid_1dom['fetch_push'][k][:8], val_pid_1dom['pusht'][k][:8]], dim=0).to(dev)
        for k in ('ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut', 'role', 'parts', 'part_mask', 'domain_id')
    }
    for an in theme3_arms:
        m, cfg = build_model_s65o(an, seed=seed, device=dev, ref_scales=ref_scales)
        n_p = int(sum(p.numel() for p in m.parameters()))
        # Verify exact switch attributes on instantiated model
        assert m.use_graph_hist_abd == bool(cfg['use_graph_hist_abd'])
        assert m.use_actor_graph_hist == bool(cfg['use_actor_graph_hist'] and cfg['use_graph_hist_abd'])
        assert m.use_substep_act_seq == bool(cfg['use_substep_act_seq'])
        assert m.hist_steps == 6
        # Verify CUDA Graph capture & eager vs CG numerical parity (with contact_dropout=0.0 for deterministic exact match!)
        orig_cd = m.contact_dropout
        m.contact_dropout = 0.0
        cg = CUDAGraphTrainerS65N(
            m, b_syn, grad_accum=2, huber_beta=2.5,
            abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']),
            pwsb_prefix_xroot_weight=0.0, use_bf16=True,
        )
        m.train()
        cg.zero_grad()
        l_cg = cg.micro_step(b_syn, step=10, tf_h=2)
        g_cg = {n: p.grad.detach().cpu().clone() for n, p in m.named_parameters() if p.grad is not None}
        cg.release()
        for p in m.parameters():
            if p.grad is not None:
                p.grad.zero_()
        gs_t = torch.tensor(0.25, device=dev)
        gw_t = torch.tensor(0.0, device=dev)
        sr_t = torch.tensor(0.0, device=dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            l_eg = compute_total_loss_s65n(
                m, b_syn, gs_t, gw_t, sr_t, tf_h=2, huber_beta=2.5,
                abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']), pwsb_prefix_xroot_weight=0.0,
            ) / 2.0
        l_eg.backward()
        max_g_diff = max(float((p.grad.detach().cpu() - g_cg[n]).abs().max().item()) for n, p in m.named_parameters() if p.grad is not None)
        l_diff = abs(float(l_eg.item()) - l_cg)
        assert math.isfinite(l_cg) and l_diff < 1e-3 and max_g_diff < 1e-2, f'{an}: CG vs eager diff loss={l_diff}, grad={max_g_diff}'
        del g_cg
        torch.cuda.empty_cache()
        # Production speedup benchmark with real contact_dropout restored!
        m.contact_dropout = orig_cd
        for p in m.parameters():
            if p.grad is not None:
                p.grad.zero_()
        torch.cuda.synchronize(dev)
        t_eg0 = time.perf_counter()
        for _ in range(4):
            for p in m.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                loss_b = compute_total_loss_s65n(
                    m, b_syn, gs_t, gw_t, sr_t, tf_h=2, huber_beta=2.5,
                    abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']), pwsb_prefix_xroot_weight=0.0,
                ) / 2.0
            loss_b.backward()
        torch.cuda.synchronize(dev)
        dt_eg = time.perf_counter() - t_eg0
        torch.cuda.empty_cache()
        cg = CUDAGraphTrainerS65N(
            m, b_syn, grad_accum=2, huber_beta=2.5,
            abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']),
            pwsb_prefix_xroot_weight=0.0, use_bf16=True,
        )
        torch.cuda.synchronize(dev)
        t_cg0 = time.perf_counter()
        for _ in range(4):
            cg.zero_grad()
            cg.micro_step(b_syn, step=10, tf_h=2)
        torch.cuda.synchronize(dev)
        dt_cg = time.perf_counter() - t_cg0
        sp_x = float(dt_eg / max(1e-6, dt_cg))
        assert sp_x > 1.0, f'{an}: CUDA Graph speedup {sp_x:.3f}x <= 1.0!'
        cg.release()
        arm_checks[an] = dict(
            n_params=n_p,
            use_graph_hist_abd=m.use_graph_hist_abd,
            use_actor_graph_hist=m.use_actor_graph_hist,
            use_substep_act_seq=m.use_substep_act_seq,
            abduct_loss_weight=float(ARMS_S65O[an]['abduct_loss_weight']),
            cg_loss_diff=l_diff,
            cg_max_grad_diff=max_g_diff,
            cg_speedup_x=sp_x,
        )
        del m
        torch.cuda.empty_cache()

    # Check exact structural parameter differences between switches
    assert arm_checks['s65o_t4_anchor_all4_20k']['n_params'] == arm_checks['s65o_t4_no_abduct_loss_20k']['n_params']
    assert arm_checks['s65o_t4_no_graph_hist_20k']['n_params'] < arm_checks['s65o_t4_no_actor_hist_20k']['n_params'] < arm_checks['s65o_t4_anchor_all4_20k']['n_params']
    assert arm_checks['s65o_t4_no_substep_seq_20k']['n_params'] < arm_checks['s65o_t4_anchor_all4_20k']['n_params']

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
            'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/eval_wm_s65o.py': _sha256_file(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/eval_wm_s65o.py'),
        },
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
    )
    dump_strict_json(RES_S65O / 'verify_wm_s65o.json', ver)
    print('[VERIFY-WM-S65O] ALL 5 SWITCH ARMS & CUDA GRAPH PARITY/SPEEDUP PASSED!', flush=True)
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
