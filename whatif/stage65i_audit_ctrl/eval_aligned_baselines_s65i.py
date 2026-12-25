"""Stage 65i Isolated Unified Evaluation Suite for P0/P1-Fixed Baselines (Seed 6501).

Strictly isolated under `whatif/stage65i_audit_ctrl/` and `results/stage65i_audit_ctrl/baseline_fixes/`.
ZERO modifications to user core WhatIf method, Stage 65e/65f/65g code, checkpoints, or active jobs.

Post-Codex v2 review (`results/stage65i_audit_ctrl/codex_q2_v2_eval_review.md`) hardened version:
  - Fixes P0-8 (`_r2_flat(dp_p, dp_t)` tensor call) & P0-9 (exact Stage 63/65f `0.005` threshold & error
    definition for `pair12_Passive_PosCT_RMSE`, plus separate `pair12_false_trigger_mag_001` diagnostic).
  - Fixes P0-4 hindsight M-ID privilege (`mid_branch_idx=1` unobserved branch in `eq6_hindsight`) & exact
    per-domain H1/H5 valid-mask branch counts (`H1 total=4,096`, `H5 total=4,091` due to 5 early terminations).
  - Fixes P0-6 readout content SHA-256 (`readout_sha256`) & P3 shared `(W_psi, pi_phi)` file SHA-256 provenance.
  - Fixes P0-10 shard merge: explicit `ValueError` checks (never `assert`) over ALL protocol/budget/calib/manifest/
    weight/readout/source hashes + per-domain sample counts, collision-free domain-hash filenames, strict
    `RES_S65I_FIX` output-path isolation, and atomic temp-file + `os.replace` writes.
  - Fixes P2 T16 `eq6_hindsight` `att==0` to zero residual (matching official `planning.py:153` & Stage 65f) while
    preserving P2 T17 `st_i==0` warmup residual (matching official `planning.py:101-118`) and explicit fallback counters.
  - Isolates `verify_eval` temporary files strictly under `selftest_tmp/` (NEVER touches formal `calibration/`).
  - Hardens GPU 5 ECC guard: verifies `GPU5_UUID`, fails CLOSED on `nvidia-smi` query error, and logs
    start + per-domain sync + end ECC telemetry with immediate abort on `ecc_uncorr_volatile > 0`.
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57, N_SLOTS_S57, pad_act_block_s57
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.fork_jepa_s59 import flatten_action_block
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    GOAL_TOL_PHYS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.baselines_s63 import FrozenRidgeStateDecoderS63
from whatif.stage63.train_and_eval_s63 import (
    _binary_ap,
    _binary_auroc,
    _r2_flat,
    compute_decomposed_metrics_s63,
)
from whatif.stage64.eval_3protocols_s64 import _subgoal_reached
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, decode_jepa_rollout_s65
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import (
    compute_mid_probes_s65,
    load_split_all8_s65,
    predict_jepa_split_s65,
)
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
)
from whatif.stage65d.eval_control_aligned_s65d import (
    _active_pos_dims_s65d,
    _compute_cohort_factual_std_s65d,
    _rms_std_dist_s65d,
    _safe_mean_complete_and_all as _agg_comp,
    restore_env_s65d,
)
from whatif.stage65e.expA_contact_switch_s65e import (
    SUMMARY_STRATA,
    _classify_pair_strata,
    _compute_stratum_metrics,
    _safe_mean,
)
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    DistilledPriorPolicyS65F,
    P3_HORIZON_TAIL_S65F,
    ResidualTerminalValueS65F,
    native_score_s65f,
    p1_subgoal_potential_s65f,
    solve_ac_mpc_s65f,
    task_potential_s65f,
)
from whatif.stage65f.ac_mpc_eval_s65f import _shared_p3_ckpt_path_s65f
from whatif.stage65f.unified_contact_eval_s65f import _compute_pose_prox_scores
from whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i import (
    BASELINE_SPECS_S65I,
    BaselineSpecS65I,
    CFJEPAAlignedS65I,
    LeWMAlignedS65I,
    RES_S65I_FIX,
    compute_state_dict_sha256_s65i,
    rollout_cf_jepa_aligned_s65i,
    validate_checkpoint_s65i,
)

DATA_S65E = ROOT / 'data/stage65e'
CKPT_DIR_S65I = RES_S65I_FIX / 'checkpoints'
METRICS_DIR_S65I = RES_S65I_FIX / 'metrics'
CALIB_DIR_S65I = RES_S65I_FIX / 'calibration'
CTRL_DIR_S65I = RES_S65I_FIX / 'control'
SELFTEST_TMP_S65I = RES_S65I_FIX / 'selftest_tmp'

FIVE_ARMS_S65I: Tuple[str, ...] = (
    'fork_s2_shared_fixed',
    'fork_h1_pairmix',
    'lewm_shared_fixed',
    'cf_shared_balanced_5k',
    'cf_official_k1_20k',
)

ALLOWED_PHYSICAL_GPUS = {0, 5, 6}
FORBIDDEN_PHYSICAL_GPUS = {2, 4, 8}
GPU5_UUID = 'GPU-7f3d7620-e87d-6784-603e-20fef856e737'


# =============================================================================
# 0. Atomic Isolated I/O + GPU & ECC Telemetry Guard (Fail-Closed on GPU 5)
# =============================================================================

def _now_sg_str() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S +08')


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _ensure_isolated_path_s65i(path: Path) -> Path:
    """Strictly enforce that ALL writes stay inside `results/stage65i_audit_ctrl/baseline_fixes/`."""
    rp = Path(path).resolve()
    base = RES_S65I_FIX.resolve()
    try:
        rp.relative_to(base)
    except ValueError as exc:
        raise ValueError(f'ISOLATION VIOLATION: output path {rp} lies outside {base}') from exc
    return rp


def dump_strict_json_atomic_s65i(path: Path, payload: dict) -> Path:
    """Isolated, atomic JSON write using temp file in same directory + `os.replace`."""
    rp = _ensure_isolated_path_s65i(path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{rp.name}.', suffix='.tmp', dir=str(rp.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        dump_strict_json(tmp_p, payload)
        os.replace(tmp_p, rp)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    return rp


def _domain_list_tag_s65i(dom_list: List[str]) -> str:
    """Collision-free suffix encoding domain count + deterministic 8-hex hash when <8 domains."""
    if list(dom_list) == list(OFFICIAL_DOMAINS_S54):
        return 'd8_all8'
    dh = hashlib.sha256(','.join(dom_list).encode('utf-8')).hexdigest()[:8]
    return f'd{len(dom_list)}_{dh}'


def query_gpu_ecc_snapshot_s65i(physical_gpu_id: Optional[int] = None, fail_closed: bool = True) -> dict:
    """Query full nvidia-smi ECC + remapped-rows state; fail-closed on query error & abort if volatile uncorr > 0."""
    q_fields = (
        'index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,'
        'ecc.mode.current,'
        'ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,'
        'ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,'
        'remapped_rows.correctable,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure'
    )
    ids_arg = str(int(physical_gpu_id)) if physical_gpu_id is not None else '0,5,6'
    cmd = ['nvidia-smi', f'--id={ids_arg}', f'--query-gpu={q_fields}', '--format=csv,noheader,nounits']
    try:
        raw = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE).strip()
    except Exception as exc:
        if fail_closed or physical_gpu_id == 5:
            raise RuntimeError(f'ECC query failed (fail-closed) for GPU {ids_arg}: {exc}') from exc
        return dict(timestamp=_now_sg_str(), error=str(exc))

    gpus = {}
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 17:
            raise RuntimeError(f'Malformed nvidia-smi ECC line (fail-closed): {line!r}')
        idx = int(parts[0])

        def _parse_int_strict(field_name: str, val_s: str) -> int:
            try:
                return int(val_s)
            except Exception as exc:
                raise RuntimeError(
                    f'Non-integer GPU telemetry on GPU {idx} field {field_name}={val_s!r} (fail-closed)'
                ) from exc

        ecc_mode = parts[8]
        if ecc_mode != 'Enabled':
            raise RuntimeError(f'Unexpected ecc.mode.current={ecc_mode!r} on GPU {idx} (fail-closed)')
        rem_pending = parts[15]
        rem_failure = parts[16]
        if rem_pending not in ('No', 'Yes') or rem_failure not in ('No', 'Yes'):
            raise RuntimeError(
                f'Malformed remapped_rows flags on GPU {idx}: pending={rem_pending!r}, failure={rem_failure!r}'
            )

        rec = dict(
            timestamp=_now_sg_str(),
            index=idx,
            uuid=parts[1],
            name=parts[2],
            mem_used_mib=_parse_int_strict('memory.used', parts[3]),
            mem_free_mib=_parse_int_strict('memory.free', parts[4]),
            mem_total_mib=_parse_int_strict('memory.total', parts[5]),
            util_pct=_parse_int_strict('utilization.gpu', parts[6]),
            temp_c=_parse_int_strict('temperature.gpu', parts[7]),
            ecc_mode_current=ecc_mode,
            ecc_corr_volatile=_parse_int_strict('ecc_corr_volatile', parts[9]),
            ecc_uncorr_volatile=_parse_int_strict('ecc_uncorr_volatile', parts[10]),
            ecc_corr_aggregate=_parse_int_strict('ecc_corr_aggregate', parts[11]),
            ecc_uncorr_aggregate=_parse_int_strict('ecc_uncorr_aggregate', parts[12]),
            remapped_rows_correctable=_parse_int_strict('remapped_rows_correctable', parts[13]),
            remapped_rows_uncorrectable=_parse_int_strict('remapped_rows_uncorrectable', parts[14]),
            remapped_rows_pending=rem_pending,
            remapped_rows_failure=rem_failure,
        )
        if idx == 5 and rec['uuid'] != GPU5_UUID:
            raise RuntimeError(f'GPU 5 UUID mismatch: expected={GPU5_UUID}, got={rec["uuid"]}')
        if rec['ecc_uncorr_volatile'] > 0 or rec['remapped_rows_pending'] == 'Yes' or rec['remapped_rows_failure'] == 'Yes':
            raise RuntimeError(
                f'ABORT: Active ECC / pending-remap fault detected on GPU {idx} ({rec["uuid"]}): {rec}'
            )
        gpus[f'gpu{idx}'] = rec

    if physical_gpu_id is not None:
        key = f'gpu{int(physical_gpu_id)}'
        if key not in gpus:
            raise RuntimeError(f'ECC query returned no record for GPU {physical_gpu_id}')
        return gpus[key]
    return dict(timestamp=_now_sg_str(), gpus=gpus)


def detect_active_physical_gpu_s65i(device: str) -> Optional[int]:
    """Identify the physical GPU index corresponding to `device` (enforcing forbidden `{2,4,8}` & GPU5 UUID)."""
    dev = torch.device(device)
    if dev.type != 'cuda':
        return None
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    local_idx = 0 if dev.index is None else int(dev.index)
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        text=True,
    ).strip()
    idx_to_uuid, uuid_to_idx = {}, {}
    for line in out.splitlines():
        i_s, u_s = [x.strip() for x in line.split(',', 1)]
        idx_to_uuid[int(i_s)] = u_s
        uuid_to_idx[u_s] = int(i_s)

    if not cvd:
        phys = local_idx
    else:
        entries = [e.strip() for e in cvd.split(',') if e.strip()]
        sel = entries[local_idx]
        if sel.isdigit():
            phys = int(sel)
        elif sel in uuid_to_idx:
            phys = uuid_to_idx[sel]
        else:
            raise RuntimeError(f'Unknown CUDA_VISIBLE_DEVICES token={sel!r}')

    if phys in FORBIDDEN_PHYSICAL_GPUS:
        raise RuntimeError(f'FORBIDDEN GPU {phys} selected! Forbidden set={sorted(FORBIDDEN_PHYSICAL_GPUS)}')
    if phys not in ALLOWED_PHYSICAL_GPUS:
        raise RuntimeError(f'Unauthorized GPU {phys} selected! Allowed set={sorted(ALLOWED_PHYSICAL_GPUS)}')
    if phys == 5 and idx_to_uuid.get(5) != GPU5_UUID:
        raise RuntimeError(f'GPU 5 UUID verification failed: expected={GPU5_UUID}, got={idx_to_uuid.get(5)}')
    return phys


# =============================================================================
# 1. Strict P0-6 Checkpoint Router & Model Loader (with Readout Content Hash)
# =============================================================================

def ckpt_path_aligned_s65i(variant: str, seed: int = 6501) -> Tuple[Path, BaselineSpecS65I]:
    """Resolve canonical Stage 65i isolated checkpoint path & expected `BaselineSpecS65I`."""
    if variant not in BASELINE_SPECS_S65I:
        raise ValueError(f'Unknown Stage 65i aligned variant={variant!r}. Allowed: {sorted(BASELINE_SPECS_S65I.keys())}')
    spec = dataclasses.replace(BASELINE_SPECS_S65I[variant], seed=int(seed))
    path = CKPT_DIR_S65I / f'{spec.variant}_st{spec.steps}_s{spec.seed}.pt'
    return path, spec


def load_aligned_baseline_s65i(variant: str, seed: int = 6501, device: str = 'cuda:0'):
    """Load & strictly validate (P0-6) a Stage 65i aligned baseline checkpoint incl. readout content SHA-256."""
    dev = torch.device(device)
    ck_p, spec = ckpt_path_aligned_s65i(variant, seed=seed)
    if not ck_p.exists():
        raise FileNotFoundError(f'Required Stage 65i aligned checkpoint missing: {ck_p}')
    ckpt = torch.load(ck_p, map_location='cpu', weights_only=False)
    validate_checkpoint_s65i(ckpt, spec)

    # Extra strict key-completeness check on `ckpt['spec']` (no silent missing default fields!)
    req_spec_keys = set(dataclasses.asdict(spec).keys())
    got_spec_keys = set(ckpt['spec'].keys())
    if got_spec_keys != req_spec_keys:
        raise ValueError(f'Checkpoint spec key set mismatch: expected={sorted(req_spec_keys)}, got={sorted(got_spec_keys)}')

    readout = None
    readout_sha256 = None
    if spec.family in ('lewm', 'fork_jepa'):
        model = LeWMAlignedS65I(
            with_lookback=(spec.family == 'fork_jepa'),
            use_dom_emb=spec.use_dom_emb,
            official_arch=spec.official_arch,
        ).to(dev)
        model.load_state_dict(ckpt['model_state'], strict=True)
        model.eval()
        readout = FrozenRidgeStateDecoderS63().to(dev)
        readout.load_state_dict(ckpt['readout_state'], strict=True)
        readout.eval()
        readout_sha256 = compute_state_dict_sha256_s65i(ckpt['readout_state'])
    elif spec.family == 'cf_jepa':
        if spec.official_arch:
            model = CFJEPAAlignedS65I(
                history_size=spec.history_size,
                use_dom_emb=spec.use_dom_emb,
                act_std_floor=spec.act_std_floor,
            ).to(dev)
        else:
            model = PaperAlignedCFJEPAS65(history_size=spec.history_size).to(dev)
        model.load_state_dict(ckpt['model_state'], strict=True)
        model.eval()
    else:
        raise ValueError(f'Unsupported family={spec.family!r}')

    actual_params = int(sum(p.numel() for p in model.parameters()))
    if actual_params != int(ckpt['n_params']):
        raise ValueError(f'Parameter count mismatch on load for {variant}: ckpt={ckpt["n_params"]} vs model={actual_params}')
    return model, readout, ckpt, spec, ck_p, readout_sha256


# =============================================================================
# 2. Unified P0-5 Closed-Loop Adapter (`FrozenBaselineAdapterS65I`)
# =============================================================================

class FrozenBaselineAdapterS65I:
    """Strictly isolated frozen WM adapter routing Stage 65i checkpoints & P0-5 CF residual propagation.

    Compatible with `whatif.stage65f.ac_mpc_core_s65f.solve_ac_mpc_s65f` (ZERO modifications to Stage 65f!).
    """

    def __init__(
        self,
        variant: str,
        seed: int = 6501,
        cf_mode: str = 'prospective',
        device: str = 'cuda:0',
        autocast_bf16: bool = True,
    ):
        self.model_name = str(variant)
        self.variant = str(variant)
        self.seed = int(seed)
        self.cf_mode = str(cf_mode)
        self.dev = torch.device(device)
        self.use_bf16 = bool(autocast_bf16) and (self.dev.type == 'cuda')
        self._meta_cache = {}

        self.is_hold = False
        self.is_prior_only = False
        self.is_whatif = False

        model, readout, ckpt, spec, ck_p, readout_sha256 = load_aligned_baseline_s65i(variant, seed=seed, device=device)
        self.raw = model
        self.rd = readout
        self.spec = spec
        self.ckpt_path = str(ck_p)
        self.ckpt_meta = dict(
            variant=spec.variant,
            family=spec.family,
            seed=int(spec.seed),
            steps_completed=int(ckpt['steps_completed']),
            best_step=int(ckpt['best_step']),
            best_val_loss=float(ckpt['best_val_loss']),
            n_params=int(ckpt['n_params']),
            spec_hash=str(ckpt['spec_hash']),
            weight_sha256=str(ckpt['weight_sha256']),
            readout_sha256=readout_sha256,
            ckpt_path=str(ck_p),
        )
        self.is_jepa = (spec.family in ('lewm', 'fork_jepa'))
        self.is_cf_jepa = (spec.family == 'cf_jepa')

    def _get_static(self, dom: str, obs_d: dict):
        if dom not in self._meta_cache:
            role = torch.as_tensor(obs_d['role'], device=self.dev, dtype=torch.float32)[None]
            parts = torch.as_tensor(obs_d['parts'], device=self.dev, dtype=torch.float32)[None]
            pmask = torch.as_tensor(obs_d['part_mask'], device=self.dev, dtype=torch.float32)[None]
            om = torch.as_tensor(obs_d['obs_mask'], device=self.dev, dtype=torch.float32)[None]
            attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
            dom_t = torch.tensor([DOMAIN_TO_ID[dom]], device=self.dev, dtype=torch.long)
            self._meta_cache[dom] = (attr, valid, om, dom_t)
        return self._meta_cache[dom]

    @torch.no_grad()
    def prepare_root(
        self,
        dom: str,
        obs_d: dict,
        step_cf_mode: Optional[str] = None,
        step_u_res_z: Optional[torch.Tensor] = None,
    ) -> dict:
        attr, valid, om, dom_t = self._get_static(dom, obs_d)
        return dict(
            dom=dom, attr=attr, valid=valid, om=om, dom_t=dom_t,
            x0=torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None],
            p0=torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None],
            obs_hist=torch.as_tensor(obs_d['obs_hist'], device=self.dev, dtype=torch.float32)[None],
            act_hist_raw=torch.as_tensor(obs_d['act_hist_raw'], device=self.dev, dtype=torch.float32)[None],
            hist_valid=torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None],
            ent_hist=torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None],
            pro_hist=torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None],
            act_hist_node=torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None],
            step_cf_mode=step_cf_mode,
            step_u_res_z=(step_u_res_z.to(self.dev, dtype=torch.float32) if step_u_res_z is not None else None),
        )

    @torch.no_grad()
    def encode_cf_jepa_obs_z(self, r_ctx: dict, obs_pad: np.ndarray) -> torch.Tensor:
        if not self.is_cf_jepa:
            raise RuntimeError('encode_cf_jepa_obs_z called on non-CF-JEPA adapter.')
        o_t = torch.as_tensor(obs_pad, device=self.dev, dtype=torch.float32)[None]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            z = self.raw.encode_frozen(o_t, r_ctx['om'], r_ctx['dom_t'])
        return z[0].float()

    @torch.no_grad()
    def predict_cf_jepa_factual_one_step_z(self, r_ctx: dict, a_exec_raw: np.ndarray) -> torch.Tensor:
        """Exact 1-step factual prediction via unified `rollout_cf_jepa_aligned_s65i` (supports both k=1 & k=3!)."""
        if not self.is_cf_jepa:
            raise RuntimeError('predict_cf_jepa_factual_one_step_z called on non-CF-JEPA adapter.')
        adim = int(OFFICIAL_SPEC_S59[r_ctx['dom']]['act_dim'])
        a_np = np.asarray(a_exec_raw, dtype=np.float32)[None, None, None]  # (1, 1, 1, 5, adim)
        a_pad_np, _ = pad_act_block_s57(a_np, adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            out = rollout_cf_jepa_aligned_s65i(
                self.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                r_ctx['om'], r_ctx['dom_t'], mode='factual', hist_valid=r_ctx['hist_valid'],
            )
        return out['z_seq'][0, 0, 0].float()

    @torch.no_grad()
    def compute_cf_warmup_residual_z(self, r_ctx: dict) -> Optional[torch.Tensor]:
        """Compute exact warmup factual residual `u_{t-1} = (z_t - mu(H_{t-1}, a_{t-1})) * om` for step 0 (P0-5!)."""
        if not self.is_cf_jepa:
            return None
        n_hist = int((r_ctx['hist_valid'][0] > 0.5).sum().item())
        if n_hist < 2:
            return None
        t_max = int(self.raw.history_size)
        ctx_prev_len = min(t_max, n_hist - 1)
        a_hist_f = flatten_action_block(r_ctx['act_hist_raw'])
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            z_hist = self.raw.encode_frozen(r_ctx['obs_hist'], r_ctx['om'], r_ctx['dom_t'])
            z_prev_ctx = z_hist[:, 2 - ctx_prev_len:2]
            a_prev_ctx = a_hist_f[:, 2 - ctx_prev_len:2]
            z_hat_t = self.raw.predict_next_z(z_prev_ctx, a_prev_ctx, r_ctx['om'], r_ctx['dom_t'])[:, -1]
            u_warm = (z_hist[:, 2] - z_hat_t) * r_ctx['om']
        return u_warm[0].float()

    @torch.no_grad()
    def rollout_candidates(
        self,
        r_ctx: dict,
        a_cands_ph: torch.Tensor,   # (P, H, 5, adim)
        cf_mode: Optional[str] = None,
        obs_b0_h1_pad=None,
        a_b0_h1_raw=None,
        custom_u_res_z: Optional[torch.Tensor] = None,
    ) -> dict:
        """Roll out `P` candidate sequences of horizon `H` using unified P0-5 CF propagation or JEPA decoder."""
        dom = r_ctx['dom']
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        a_t = a_cands_ph.to(self.dev, dtype=torch.float32)
        a_pad, _ = pad_act_block_s57(a_t[None], adim, flat=False)  # (1, P, H, 5, 9)

        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                dec = decode_jepa_rollout_s65(
                    self.raw, self.rd, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                    r_ctx['om'], r_ctx['dom_t'], hist_valid=r_ctx['hist_valid'],
                )
            xp, pp = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'][0].float())
            return dict(pose=xp, proprio=pp, e_prob_max=None)

        # CF-JEPA unified P0-5 rollout: ALWAYS injects residual at `hi==0` BEFORE updating `z_ctx`!
        mode_use = cf_mode if cf_mode is not None else (r_ctx.get('step_cf_mode') or self.cf_mode)
        u_in = custom_u_res_z if custom_u_res_z is not None else r_ctx.get('step_u_res_z')

        if mode_use == 'eq6_hindsight':
            if obs_b0_h1_pad is None or a_b0_h1_raw is None:
                raise ValueError('cf_mode="eq6_hindsight" requires explicit `obs_b0_h1_pad` and `a_b0_h1_raw` (no silent fallback).')
            z_b0_true = self.encode_cf_jepa_obs_z(r_ctx, obs_b0_h1_pad)
            z_b0_hat = self.predict_cf_jepa_factual_one_step_z(r_ctx, a_b0_h1_raw)
            u_eq6 = ((z_b0_true - z_b0_hat) * r_ctx['om'][0].float())[None]  # (1, 84)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                out = rollout_cf_jepa_aligned_s65i(
                    self.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                    r_ctx['om'], r_ctx['dom_t'], mode='cached_residual',
                    custom_u_res_z=u_eq6, hist_valid=r_ctx['hist_valid'],
                )
        elif mode_use == 'cached_residual':
            if u_in is None:
                raise ValueError('cf_mode="cached_residual" requires explicit `custom_u_res_z` or `r_ctx["step_u_res_z"]` (no silent fallback).')
            u_b = u_in[None] if u_in.ndim == 1 else u_in
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                out = rollout_cf_jepa_aligned_s65i(
                    self.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                    r_ctx['om'], r_ctx['dom_t'], mode='cached_residual',
                    custom_u_res_z=u_b, hist_valid=r_ctx['hist_valid'],
                )
        elif mode_use in ('prospective', 'factual'):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                out = rollout_cf_jepa_aligned_s65i(
                    self.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                    r_ctx['om'], r_ctx['dom_t'], mode=mode_use, hist_valid=r_ctx['hist_valid'],
                )
        else:
            raise ValueError(f'Unknown cf_mode={mode_use!r}')

        obs_seq = out['obs_seq'][0].float()
        xp, pp = official_obs_to_pure_graph_torch_s59(dom, obs_seq)
        return dict(
            pose=xp,
            proprio=pp,
            e_prob_max=None,
            z_seq=out['z_seq'][0].float(),
            u_res_z=out['u_res_z'][0].float(),
        )

    @torch.no_grad()
    def rollout_closed_loop_prior_knots(
        self,
        r_ctx: dict,
        codec: ActionCodecS65F,
        prior_policy: DistilledPriorPolicyS65F,
        goal_blocks_t: torch.Tensor,
        horizon: int,
        tau_blocks: int,
        n_rollouts: int = 24,
        a_anchor_pt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Closed-loop policy prior rollout inheriting exact `r_ctx['step_cf_mode']` & `r_ctx['step_u_res_z']`."""
        dev = self.dev
        x_cur = r_ctx['x0'].expand(n_rollouts, -1, -1).clone()
        p_cur = r_ctx['p0'].expand(n_rollouts, -1).clone()
        gb_exp = goal_blocks_t[None].expand(n_rollouts, -1, -1)

        a_seq_so_far = []
        for hi in range(int(horizon)):
            tau_h = torch.full((n_rollouts,), float(max(1, int(tau_blocks) - hi)), device=dev, dtype=torch.float32)
            mu, log_std = prior_policy(x_cur, p_cur, gb_exp, tau_h)
            std = log_std.exp()
            eps = torch.randn_like(mu)
            eps[0].zero_()
            k_flat = (mu + std * eps).clamp(-1.0, 1.0)
            k_h = k_flat.reshape(n_rollouts, codec.n_knots, codec.knot_dim)

            a_anc_cur = codec.anchor_point_from_state(x_cur)
            a_blk_h = codec.decode_knots(k_h[:, None], x_cur, a_anchor_pt=a_anc_cur, tail_blocks=0)
            a_seq_so_far.append(a_blk_h)
            if hi < int(horizon) - 1:
                a_cat = torch.cat(a_seq_so_far, dim=1)
                out_h = self.rollout_candidates(r_ctx, a_cat)
                x_cur = out_h['pose'][:, -1]
                p_cur = out_h['proprio'][:, -1]

        a_full = torch.cat(a_seq_so_far, dim=1)
        x0_exp = r_ctx['x0'].expand(n_rollouts, -1, -1)
        return codec.encode_seq_from_raw(a_full, x0_exp, a_anchor_pt=a_anchor_pt).clamp(-1.0, 1.0)


# =============================================================================
# 3. Unified Offline Prediction + Clean P0-4 Hindsight (H1 & H5) + Contact + M-ID + Val Calibration
# =============================================================================

@torch.no_grad()
def predict_cf_jepa_aligned_split_s65i(model: PaperAlignedCFJEPAS65, split_data: dict, device: torch.device, mode: str = 'prospective', bs: int = 64):
    """Run offline split prediction for ANY CF-JEPA (k=1 or k=3) strictly via unified P0-5 `rollout_cf_jepa_aligned_s65i`."""
    model.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, zm, zp = [], [], [], []
        om = d['obs_mask'][0] > 0.5
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            b0_h1 = b['obs_fut'][:, 0, 0] if mode == 'eq6_hindsight' else None
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = rollout_cf_jepa_aligned_s65i(
                    model, b['obs_hist'], b['act_hist_raw'], b['a_raw_seq'], b['obs_mask'], b['domain_id'],
                    mode=mode, obs_fut_b0_h1=b0_h1, hist_valid=b['hist_valid'],
                )
                z_meas = model.encode_frozen(b['obs_fut'], b['obs_mask'], b['domain_id']).float()
            x_p, p_p = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'].float())
            ps.append(x_p.cpu())
            prs.append(p_p.cpu())
            zm.append(z_meas[..., om].cpu().numpy())
            zp.append(out['z_seq'].float()[..., om].cpu().numpy())
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), None)
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


def _compute_pair12_unobserved_metrics_s65i(test_data: dict, pred_map: dict) -> dict:
    """Strictly unobserved-vs-unobserved pair `(1, 2)` Passive PosEff R2 & CT RMSE (fixes P0-8 & P0-9!).

    Exact Stage 63/65f `Passive_PosCT_RMSE` definition (`train_and_eval_s63.py:190-209`):
      `sqrt(mean((dp_p - dp_t)^2))` conditioned on `||dp_t||_2 < 0.005` (returns `0.0` if empty).
    Also reports separate `pair12_false_trigger_mag_001` (`sqrt(mean(dp_p^2))` for `||dp_t||_2 < 0.001`).
    """
    per_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        pose_p = pred_map[dom][0]
        pose_t = d['ent_fut'].float()
        per_dom[dom] = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vp = (d['valid_step_fut'][:, 1, h_idx] > 0.5) & (d['valid_step_fut'][:, 2, h_idx] > 0.5)
            dp_p = (pose_p[:, 1, h_idx, is_obj, :3] - pose_p[:, 2, h_idx, is_obj, :3])[vp]
            dp_t = (pose_t[:, 1, h_idx, is_obj, :3] - pose_t[:, 2, h_idx, is_obj, :3])[vp]
            # P0-8 FIX: pass torch tensors directly to `_r2_flat` (NOT `.numpy()`!)
            eff_r2 = float(_r2_flat(dp_p, dp_t)) if dp_t.numel() > 0 else None
            # P0-9 FIX: exact Stage 63/65f threshold `0.005` and error `(dp_p - dp_t)`!
            mag_t = dp_t.norm(dim=-1)
            ct_m005 = mag_t < 0.005
            ct_rmse_005 = float((dp_p[ct_m005] - dp_t[ct_m005]).pow(2).mean().sqrt().item()) if ct_m005.any() else 0.0
            ct_m001 = mag_t < 0.001
            ft_mag_001 = float(dp_p[ct_m001].pow(2).mean().sqrt().item()) if ct_m001.any() else None
            per_dom[dom][h_tag] = dict(
                n_pairs=int(vp.sum().item()),
                n_nearzero_005=int(ct_m005.sum().item()),
                pair12_Passive_PosEff_R2=eff_r2,
                pair12_Passive_PosCT_RMSE=ct_rmse_005,
                pair12_false_trigger_mag_001=ft_mag_001,
            )
    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = dict(
            total_pairs=int(sum(per_dom[d][h_tag]['n_pairs'] for d in OFFICIAL_DOMAINS_S54)),
            pair12_Passive_PosEff_R2=_safe_mean([per_dom[d][h_tag]['pair12_Passive_PosEff_R2'] for d in OFFICIAL_DOMAINS_S54]),
            pair12_Passive_PosCT_RMSE=_safe_mean([per_dom[d][h_tag]['pair12_Passive_PosCT_RMSE'] for d in OFFICIAL_DOMAINS_S54]),
            pair12_false_trigger_mag_001=_safe_mean([per_dom[d][h_tag]['pair12_false_trigger_mag_001'] for d in OFFICIAL_DOMAINS_S54]),
        )
    return dict(summary=summary, per_domain=per_dom)


def _compute_pred_prox_for_slice_s65i(test_data: dict, pred_map: dict, branch_sl: slice) -> dict:
    """Compute predicted-pose proximity contact AP/AUROC for BOTH H1 & H5 strictly on `branch_sl` (P0-4 clean!)."""
    per_dom = {}
    prox_keys = ('ee_obj_auroc', 'ee_obj_ap', 'obj_obj_auroc', 'obj_obj_ap', 'all_legal_auroc', 'all_legal_ap')
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        pose_p = pred_map[dom][0]
        per_dom[dom] = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vs = d['valid_step_fut'][:, branch_sl, h_idx] > 0.5
            gc = (d['gt_contact_fut'][:, branch_sl, h_idx] > 0.5)[vs]
            p_v = pose_p[:, branch_sl, h_idx][vs]
            d_eo_p, d_oo_p = _compute_pose_prox_scores(p_v, is_obj, is_ee)
            y_eo = gc[:, is_obj][:, :, is_ee].reshape(-1).float().numpy()
            rec_pp = dict(
                n_valid_branches=int(vs.sum().item()),
                ee_obj_auroc=float(_binary_auroc(d_eo_p.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                ee_obj_ap=float(_binary_ap(d_eo_p.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                ee_obj_pos_rate=float(y_eo.mean()) if len(y_eo) else None,
            )
            all_ps = [d_eo_p.reshape(-1).numpy()]
            all_py = [y_eo]
            if d_oo_p is not None:
                y_oo = gc[:, is_obj][:, :, is_obj][:, 0, 1].float().numpy()
                if 0 < y_oo.sum() < len(y_oo):
                    rec_pp['obj_obj_auroc'] = float(_binary_auroc(d_oo_p.numpy(), y_oo))
                    rec_pp['obj_obj_ap'] = float(_binary_ap(d_oo_p.numpy(), y_oo))
                    rec_pp['obj_obj_pos_rate'] = float(y_oo.mean())
                all_ps.append(d_oo_p.numpy())
                all_py.append(y_oo)
            ps_c, py_c = np.concatenate(all_ps), np.concatenate(all_py)
            if 0 < py_c.sum() < len(py_c):
                rec_pp['all_legal_auroc'] = float(_binary_auroc(ps_c, py_c))
                rec_pp['all_legal_ap'] = float(_binary_ap(ps_c, py_c))
            per_dom[dom][h_tag] = rec_pp

    summary = {}
    for h_tag in ('H1', 'H5'):
        n_per_dom = {d: per_dom[d][h_tag]['n_valid_branches'] for d in OFFICIAL_DOMAINS_S54}
        summary[h_tag] = {
            pk: _safe_mean([per_dom[d][h_tag].get(pk) for d in OFFICIAL_DOMAINS_S54])
            for pk in prox_keys
        }
        summary[h_tag]['n_valid_branches_per_dom'] = n_per_dom
        summary[h_tag]['total_valid_branches'] = int(sum(n_per_dom.values()))
    return dict(branch_slice=f'{branch_sl.start}:{branch_sl.stop}', summary=summary, per_domain=per_dom)


def _calib_path_aligned_s65i(variant: str, seed: int = 6501, calib_dir: Optional[Path] = None) -> Path:
    cdir = CALIB_DIR_S65I if calib_dir is None else Path(calib_dir)
    _ensure_isolated_path_s65i(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    return cdir / f'val_calib_{variant}_s{int(seed)}.json'


@torch.no_grad()
def fit_val_calib_aligned_s65i(
    variant: str,
    seed: int = 6501,
    device: str = 'cuda:0',
    max_samples: int = 256,
    val_data: Optional[dict] = None,
    calib_dir: Optional[Path] = None,
) -> dict:
    """Fit non-privileged H1 validation residual calibration & E5 contrast variance ratio strictly on Stage 65 `val`."""
    dev = torch.device(device)
    if val_data is None:
        val_data = load_split_all8_s65('val')
    phys_gpu = detect_active_physical_gpu_s65i(device)
    ecc_start = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None

    model, readout, ckpt, spec, ck_p, readout_sha256 = load_aligned_baseline_s65i(variant, seed=seed, device=device)
    is_jepa = (spec.family in ('lewm', 'fork_jepa'))

    out_calib = dict(
        variant=variant,
        family=spec.family,
        seed=int(seed),
        max_samples=int(max_samples),
        cf_mode=('prospective' if not is_jepa else 'jepa_factual'),
        ckpt_path=str(ck_p),
        spec_hash=str(ckpt['spec_hash']),
        weight_sha256=str(ckpt['weight_sha256']),
        readout_sha256=readout_sha256,
        gpu_physical_id=phys_gpu,
        ecc_start=ecc_start,
        per_domain={},
        summary={},
    )

    rho_list, rmse_delta_list, rmse_abs_list = [], [], []
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_data[dom]
        n = min(int(len(d['domain_id'])), int(max_samples))
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))

        pose_all = []
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                if is_jepa:
                    dec = decode_jepa_rollout_s65(
                        model, readout,
                        d['obs_hist'][lo:hi].to(dev), d['act_hist_raw'][lo:hi].to(dev),
                        d['a_raw_seq'][lo:hi, :, 0:1].to(dev), d['obs_mask'][lo:hi].to(dev),
                        d['domain_id'][lo:hi].to(dev), hist_valid=d['hist_valid'][lo:hi].to(dev),
                    )
                    xp, _ = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'][:, :, 0].float())
                else:
                    out = rollout_cf_jepa_aligned_s65i(
                        model,
                        d['obs_hist'][lo:hi].to(dev), d['act_hist_raw'][lo:hi].to(dev),
                        d['a_raw_seq'][lo:hi, :, 0:1].to(dev), d['obs_mask'][lo:hi].to(dev),
                        d['domain_id'][lo:hi].to(dev), mode='prospective',
                        hist_valid=d['hist_valid'][lo:hi].to(dev),
                    )
                    xp, _ = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'][:, :, 0].float())
            pose_all.append(xp.cpu())

        pose_h1 = torch.cat(pose_all, dim=0)  # (N, 3, 7, 18)
        err_contact, err_nocontact = [], []
        e_abs_0, e_abs_1, e_delta = [], [], []
        p_true_all = d['ent_fut'][:n, :, 0, oi][:, :, :, dims].float()
        vs_all = d['valid_step_fut'][:n, :, 0] > 0.5

        for i in range(n):
            p_hat = pose_h1[i, :, oi][:, :, dims]
            p_true = p_true_all[i]
            vs = vs_all[i]
            for k in range(3):
                if not bool(vs[k]):
                    continue
                res_k = (p_true[k] - p_hat[k]).numpy()
                d_ee_o = torch.cdist(pose_h1[i, k, oi, :3], pose_h1[i, k, ei, :3]).min().item()
                (err_contact if (d_ee_o < 0.65) else err_nocontact).append(res_k)

            for kb in (1, 2):
                if bool(vs[0]) and bool(vs[kb]):
                    e0 = (p_hat[0] - p_true[0]).reshape(-1)
                    eb = (p_hat[kb] - p_true[kb]).reshape(-1)
                    ed = eb - e0
                    e_abs_0.append(e0)
                    e_abs_1.append(eb)
                    e_delta.append(ed)

        e0_t, eb_t, ed_t = torch.cat(e_abs_0), torch.cat(e_abs_1), torch.cat(e_delta)
        var0 = float(e0_t.var(unbiased=False).item())
        varb = float(eb_t.var(unbiased=False).item())
        vard = float(ed_t.var(unbiased=False).item())
        rho = vard / max(1e-8, var0 + varb)
        rmse_d = float(ed_t.pow(2).mean().sqrt().item())
        rmse_a = float(0.5 * (e0_t.pow(2).mean().sqrt().item() + eb_t.pow(2).mean().sqrt().item()))
        rho_list.append(rho)
        rmse_delta_list.append(rmse_d)
        rmse_abs_list.append(rmse_a)

        all_e = err_contact + err_nocontact
        if len(err_contact) < 16:
            err_contact = all_e
        if len(err_nocontact) < 16:
            err_nocontact = all_e
        rng = np.random.default_rng(int(seed) + DOMAIN_TO_ID[dom])
        idx_c = rng.choice(len(err_contact), size=min(128, len(err_contact)), replace=False)
        idx_n = rng.choice(len(err_nocontact), size=min(128, len(err_nocontact)), replace=False)
        out_calib['per_domain'][dom] = dict(
            n_roots_used=int(n),
            rho_contrast_var_ratio=rho,
            rmse_contrast_scaled=rmse_d,
            rmse_abs_scaled=rmse_a,
            n_val_contact=len(err_contact),
            n_val_nocontact=len(err_nocontact),
            eps_contact=np.stack([err_contact[j] for j in idx_c], axis=0).tolist(),
            eps_nocontact=np.stack([err_nocontact[j] for j in idx_n], axis=0).tolist(),
        )

    out_calib['summary'] = dict(
        mean_rho_contrast_var_ratio=float(np.mean(rho_list)),
        mean_rmse_contrast_scaled=float(np.mean(rmse_delta_list)),
        mean_rmse_abs_scaled=float(np.mean(rmse_abs_list)),
    )
    out_calib['ecc_end'] = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    out_p = _calib_path_aligned_s65i(variant, seed=seed, calib_dir=calib_dir)
    dump_strict_json_atomic_s65i(out_p, out_calib)
    print(
        f'[S65I-VAL-CALIB] {variant:24s} | n={max_samples} | rho={out_calib["summary"]["mean_rho_contrast_var_ratio"]:.4f} '
        f'| RMSE_delta={out_calib["summary"]["mean_rmse_contrast_scaled"]:.4f} '
        f'| RMSE_abs={out_calib["summary"]["mean_rmse_abs_scaled"]:.4f} -> {out_p.name}',
        flush=True,
    )
    del model, readout
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return out_calib


def _evaluate_model_offline_metrics_s65i(
    mname: str,
    mode_tag: str,
    pm: dict,
    rm: dict,
    test_data: dict,
    val_calib_summary: Optional[dict],
) -> dict:
    """Pure offline metric evaluator shared by full `eval_unified_offline_s65i` AND `verify_eval_s65i`."""
    is_hindsight = (mode_tag == 'eq6_hindsight')
    clean_sl = slice(1, 3) if is_hindsight else slice(0, 3)

    decomp_clean = compute_decomposed_metrics_s63(mname, test_data, pm, disp_branch_slice=clean_sl)
    prox_clean = _compute_pred_prox_for_slice_s65i(test_data, pm, clean_sl)
    pair12 = _compute_pair12_unobserved_metrics_s65i(test_data, pm)
    # P0-4 M-ID fix: use strictly unobserved branch `b=1` (`mid_branch_idx=1`) in eq6_hindsight!
    mid_bi = 1 if is_hindsight else 0
    mid_probes = compute_mid_probes_s65(test_data, rm, mid_branch_idx=mid_bi)

    leakage_audit = None
    if is_hindsight:
        decomp_unfilt = compute_decomposed_metrics_s63(mname, test_data, pm, disp_branch_slice=slice(0, 3))
        prox_unfilt = _compute_pred_prox_for_slice_s65i(test_data, pm, slice(0, 3))
        leakage_audit = {}
        for h_tag in ('H1', 'H5'):
            leakage_audit[h_tag] = dict(
                clean_n_valid_branches=prox_clean['summary'][h_tag]['total_valid_branches'],
                unfiltered_n_valid_branches=prox_unfilt['summary'][h_tag]['total_valid_branches'],
                clean_PosDisp_R2=decomp_clean['summary'][h_tag]['Passive_PosDisp_R2'],
                unfiltered_PosDisp_R2=decomp_unfilt['summary'][h_tag]['Passive_PosDisp_R2'],
                inflation_PosDisp_R2=(
                    decomp_unfilt['summary'][h_tag]['Passive_PosDisp_R2']
                    - decomp_clean['summary'][h_tag]['Passive_PosDisp_R2']
                ),
                clean_prox_ee_obj_ap=prox_clean['summary'][h_tag]['ee_obj_ap'],
                unfiltered_prox_ee_obj_ap=prox_unfilt['summary'][h_tag]['ee_obj_ap'],
                inflation_prox_ee_obj_ap=(
                    (prox_unfilt['summary'][h_tag]['ee_obj_ap'] - prox_clean['summary'][h_tag]['ee_obj_ap'])
                    if (prox_unfilt['summary'][h_tag]['ee_obj_ap'] is not None and prox_clean['summary'][h_tag]['ee_obj_ap'] is not None)
                    else None
                ),
                clean_prox_ee_obj_auroc=prox_clean['summary'][h_tag]['ee_obj_auroc'],
                unfiltered_prox_ee_obj_auroc=prox_unfilt['summary'][h_tag]['ee_obj_auroc'],
                inflation_prox_ee_obj_auroc=(
                    (prox_unfilt['summary'][h_tag]['ee_obj_auroc'] - prox_clean['summary'][h_tag]['ee_obj_auroc'])
                    if (prox_unfilt['summary'][h_tag]['ee_obj_auroc'] is not None and prox_clean['summary'][h_tag]['ee_obj_auroc'] is not None)
                    else None
                ),
            )

    strata_per_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        role = d['role'][0]
        is_obj, is_ee = (role[:, 0] > 0.5), (role[:, 1] > 0.5)
        spec_d = GOAL_TOL_PHYS_S59[dom]
        phys_mul = float(spec_d['scale_to_phys']) * (100.0 if spec_d['unit'] == 'm' else 1.0)
        pose_p = pm[dom][0]
        pose_t = d['ent_fut'].float()
        strata_per_dom[dom] = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vs = d['valid_step_fut'][:, :, h_idx] > 0.5
            gc_eo = (d['gt_contact_fut'][:, :, h_idx] > 0.5)[:, :, is_obj][:, :, :, is_ee]
            dp_p_l, dp_t_l, dr_p_l, dr_t_l, ga_l, gb_l, ep_pair_l = [], [], [], [], [], [], []
            for bb in (1, 2):
                vp = vs[:, 0] & vs[:, bb]
                dp_p_l.append((pose_p[:, 0, h_idx, is_obj, :3] - pose_p[:, bb, h_idx, is_obj, :3])[vp])
                dp_t_l.append((pose_t[:, 0, h_idx, is_obj, :3] - pose_t[:, bb, h_idx, is_obj, :3])[vp])
                dr_p_l.append((pose_p[:, 0, h_idx, is_obj, 3:9] - pose_p[:, bb, h_idx, is_obj, 3:9])[vp])
                dr_t_l.append((pose_t[:, 0, h_idx, is_obj, 3:9] - pose_t[:, bb, h_idx, is_obj, 3:9])[vp])
                ga_l.append(gc_eo[:, 0][vp])
                gb_l.append(gc_eo[:, bb][vp])
                s0 = -torch.cdist(pose_p[:, 0, h_idx, is_obj, :3][vp], pose_p[:, 0, h_idx, is_ee, :3][vp])
                sb = -torch.cdist(pose_p[:, bb, h_idx, is_obj, :3][vp], pose_p[:, bb, h_idx, is_ee, :3][vp])
                ep_pair_l.append(torch.stack([s0, sb], dim=1))
            dp_p, dp_t = torch.cat(dp_p_l, dim=0), torch.cat(dp_t_l, dim=0)
            dr_p, dr_t = torch.cat(dr_p_l, dim=0), torch.cat(dr_t_l, dim=0)
            ga, gb = torch.cat(ga_l, dim=0), torch.cat(gb_l, dim=0)
            gc_pair = torch.stack([ga, gb], dim=1)
            ep_pair = torch.cat(ep_pair_l, dim=0)
            masks = _classify_pair_strata(ga, gb)
            strata_per_dom[dom][h_tag] = {
                sname: _compute_stratum_metrics(
                    dp_p[masks[sname]], dp_t[masks[sname]],
                    dr_p[masks[sname]], dr_t[masks[sname]],
                    ep_pair[masks[sname]], gc_pair[masks[sname]], phys_mul,
                )
                for sname in SUMMARY_STRATA
            }

    strata_summary = {}
    for h_tag in ('H1', 'H5'):
        strata_summary[h_tag] = {}
        for sname in SUMMARY_STRATA:
            recs = [
                strata_per_dom[d][h_tag][sname]
                for d in OFFICIAL_DOMAINS_S54
                if strata_per_dom[d][h_tag][sname].get('n_pairs', 0) > 0
            ]
            strata_summary[h_tag][sname] = dict(
                n_domains=len(recs),
                total_pairs=int(sum(r['n_pairs'] for r in recs)),
                pos_eff_r2=_safe_mean([r.get('pos_eff_r2') for r in recs]),
                pos_eff_rmse_scaled=_safe_mean([r.get('pos_eff_rmse_scaled') for r in recs]),
                false_trigger_rms_scaled=_safe_mean([r.get('false_trigger_rms_scaled') for r in recs]),
                edge_auroc=_safe_mean([r.get('edge_auroc') for r in recs]),
                edge_ap=_safe_mean([r.get('edge_ap') for r in recs]),
            )

    return dict(
        has_native_contact_gate=False,
        disp_slice=f'{clean_sl.start}:{clean_sl.stop}',
        mid_branch_idx=int(mid_bi),
        dynamics_summary=decomp_clean['summary'],
        dynamics_per_domain={
            d: {
                h: {
                    k: decomp_clean['per_domain'][d][h].get(k)
                    for k in ('Passive_PosEff_R2', 'Passive_PosDisp_R2', 'Passive_RotEff_R2',
                              'Passive_PosEff_RMSE', 'Passive_PosCT_RMSE', 'Actuated_PosEff_R2')
                }
                for h in ('H1', 'H5')
            }
            for d in OFFICIAL_DOMAINS_S54
        },
        unobserved_pair12=pair12,
        contact_pred_prox=prox_clean,
        contact_switch_strata=dict(summary=strata_summary, per_domain=strata_per_dom),
        mid_probes=mid_probes,
        hindsight_leakage_audit=leakage_audit,
        val_e5_calibration=val_calib_summary,
    )


@torch.no_grad()
def eval_unified_offline_s65i(variants: Optional[List[str]] = None, seed: int = 6501, device: str = 'cuda:0') -> dict:
    """Run unified offline prediction, P0-4 clean hindsight (H1 & H5), contact pred_prox, strata, M-ID & val calib."""
    dev = torch.device(device)
    phys_gpu = detect_active_physical_gpu_s65i(device)
    ecc_start = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    ecc_sync = {}

    vlist = list(FIVE_ARMS_S65I) if not variants else list(variants)
    test_data = load_split_all8_s65('test')
    val_data = load_split_all8_s65('val')

    val_calibs = {}
    for v in vlist:
        cal = fit_val_calib_aligned_s65i(v, seed=seed, device=device, max_samples=256, val_data=val_data)
        val_calibs[v] = cal['summary']
        if phys_gpu is not None:
            ecc_sync[f'after_calib_{v}'] = query_gpu_ecc_snapshot_s65i(phys_gpu)

    results = dict(
        protocol=dict(
            stage='Stage 65i Isolated Baseline Alignment Evaluation',
            dataset='Stage 65 frozen 8-way-disjoint test split (2,048 roots = 256/domain)',
            seed=int(seed),
            variants=vlist,
            horizons=['H1', 'H5'],
            p04_clean_hindsight_rule=(
                'All eq6_hindsight absolute displacement (Passive_PosDisp_R2) AND predicted-pose proximity '
                '(contact_pred_prox AP/AUROC) metrics at BOTH H1 and H5 strictly exclude observed factual branch b=0 '
                'using disp_branch_slice=slice(1,3) (up to 512 unobserved branches/dom by valid_step_fut mask: '
                'exact H1 total=4,096, H5 total=4,091 due to 5 early terminations in ogbench_single). '
                'Hindsight M-ID state probes evaluate strictly on unobserved branch b=1 (mid_branch_idx=1). '
                'Pairwise effects (3-pair standard + unobserved pair (1,2) with exact 0.005 CT_RMSE) and '
                'contact_switch_strata (reference pairs (0,1)/(0,2) matching Stage 65f) are reported separately.'
            ),
            p05_unified_rollout_rule=(
                'All CF-JEPA rollouts execute strictly through rollout_cf_jepa_aligned_s65i (residual injected at hi==0 '
                'BEFORE updating z_ctx, propagating to H2..H5, decoupling predictor history_size from 3-frame buffer).'
            ),
            gpu_physical_id=phys_gpu,
            ecc_start=ecc_start,
            ecc_stage_sync=ecc_sync,
            source_file=str(Path(__file__).resolve()),
            source_file_sha256=_file_sha256(Path(__file__)),
            fix_module_sha256=_file_sha256(ROOT / 'whatif/stage65i_audit_ctrl/aligned_baselines_fix_s65i.py'),
        ),
        val_calibration_summary=val_calibs,
        meta={},
        models={},
    )

    for v in vlist:
        model, readout, ckpt, spec, ck_p, readout_sha256 = load_aligned_baseline_s65i(v, seed=seed, device=device)
        eval_entries = []
        if spec.family in ('lewm', 'fork_jepa'):
            pm, rm = predict_jepa_split_s65(model, readout, test_data, dev, bs=64)
            eval_entries.append((v, 'jepa_factual', pm, rm))
        else:
            for cf_m, suffix in (('prospective', 'prospective'), ('eq6_hindsight', 'eq6')):
                pm, rm = predict_cf_jepa_aligned_split_s65i(model, test_data, dev, mode=cf_m, bs=64)
                eval_entries.append((f'{v}_{suffix}', cf_m, pm, rm))

        for mname, mode_tag, pm, rm in eval_entries:
            m_rec = _evaluate_model_offline_metrics_s65i(mname, mode_tag, pm, rm, test_data, val_calibs[v])
            results['meta'][mname] = dict(
                variant=v,
                family=spec.family,
                mode=mode_tag,
                disp_slice=m_rec['disp_slice'],
                mid_branch_idx=m_rec['mid_branch_idx'],
                has_native_contact_gate=False,
                n_params=int(ckpt['n_params']),
                best_step=int(ckpt['best_step']),
                steps_completed=int(ckpt['steps_completed']),
                best_val_loss=float(ckpt['best_val_loss']),
                spec_hash=str(ckpt['spec_hash']),
                weight_sha256=str(ckpt['weight_sha256']),
                readout_sha256=readout_sha256,
                ckpt_path=str(ck_p),
                spec=dataclasses.asdict(spec),
            )
            results['models'][mname] = m_rec
            ds1, ds5 = m_rec['dynamics_summary']['H1'], m_rec['dynamics_summary']['H5']
            p1, p5 = m_rec['contact_pred_prox']['summary']['H1'], m_rec['contact_pred_prox']['summary']['H5']
            sw1 = m_rec['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2']
            p12_h1 = m_rec['unobserved_pair12']['summary']['H1']['pair12_Passive_PosEff_R2']
            m_d1 = m_rec['mid_probes']['summary']['H1']['M_ID_DELTA_PassivePos3_R2']
            print(
                f'[S65I-OFFLINE] {mname:34s} | H1/H5 PE={ds1["Passive_PosEff_R2"]*100:+7.2f}%/{ds5["Passive_PosEff_R2"]*100:+6.2f}% '
                f'| P12={p12_h1*100:+7.2f}% | Disp={ds1["Passive_PosDisp_R2"]*100:+6.2f}%/{ds5["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'| AnySw={sw1*100:+7.2f}% | ProxEO H1={p1["ee_obj_ap"]*100:5.2f}/{p1["ee_obj_auroc"]*100:5.2f}% '
                f'H5={p5["ee_obj_ap"]*100:5.2f}% | MID-dH1={m_d1*100:+6.2f}%',
                flush=True,
            )

        if phys_gpu is not None:
            ecc_sync[f'after_eval_{v}'] = query_gpu_ecc_snapshot_s65i(phys_gpu)
        del model, readout
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    results['protocol']['ecc_end'] = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    out_p = METRICS_DIR_S65I / f'unified_offline_contact_eval_s65i_s{int(seed)}.json'
    dump_strict_json_atomic_s65i(out_p, results)
    print(f'[SAVED-S65I-OFFLINE] {out_p}', flush=True)
    return results


# =============================================================================
# 4. Unified Control Evaluators (P1, P2, P3 frozen_wm_swap) with P0-5 Closed-Loop CF Residual
# =============================================================================

def _obs_pad_from_step(obs_d: dict) -> np.ndarray:
    if 'obs_pad' in obs_d and obs_d['obs_pad'] is not None:
        return np.asarray(obs_d['obs_pad'], dtype=np.float32)
    return np.asarray(obs_d['obs_hist'][2], dtype=np.float32)


def eval_p1_aligned_s65i(
    variant: str,
    seed: int = 6501,
    n_episodes: int = 50,
    num_samples: int = 300,
    num_elites: int = 30,
    n_iters: int = 6,
    kl_lambda: float = 0.02,
    kappa_gate: float = 0.0,
    domains: Optional[List[str]] = None,
    shard_tag: str = 'full',
    out_dir: Optional[Path] = None,
    device: str = 'cuda:0',
) -> dict:
    """Protocol 1 unified AC-MPC evaluation (exact Stage 65f parity + P0-5 closed-loop CF residual propagation)."""
    dev = torch.device(device)
    phys_gpu = detect_active_physical_gpu_s65i(device)
    ecc_start = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    ecc_per_dom = {}

    cdir = CTRL_DIR_S65I if out_dir is None else Path(out_dir)
    _ensure_isolated_path_s65i(cdir)
    cdir.mkdir(parents=True, exist_ok=True)

    man_p = DATA_S65E / 'manifest_fork25_50ep_s65e.pt'
    manifest_sha256 = _file_sha256(man_p)
    manifest = torch.load(man_p, map_location='cpu', weights_only=False)
    adapter = FrozenBaselineAdapterS65I(variant, seed=seed, cf_mode='prospective', device=device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        iters_dom = max(int(n_iters), 8) if dom == 'pusht' else int(n_iters)
        tail_l_base = 1 if dom in ('fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2') else 0

        early_s, strict_s, best_r, fin_r, off_fin, anchor_rate = [], [], [], [], [], []
        cf_warm_steps, cf_cached_steps, cf_init_no_hist_steps, cf_incomplete_fb_steps = 0, 0, 0, 0
        cf_u_norms = []
        try:
            for ep in manifest[dom][:int(n_episodes)]:
                obs = restore_env_s65d(env, dom, ep['restore_spec'])
                if float(np.max(np.abs(obs['x'][:, :3] - ep['obs0']['x'][:, :3]))) >= 1e-3:
                    raise RuntimeError(f'P1 restore drift on {dom} ep={ep["ep_id"]}')
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                ever, best_d, ep_off_fin = False, init_d, False
                warm_k, prev_a_end = None, None
                ep_anc_cnt, n_blks_run = 0, 0
                cached_u = None
                prev_exec_incomplete = False

                for bi in range(10):
                    n_blks_run += 1
                    rem = 10 - bi
                    h_eff = min(5, rem)
                    l_eff = min(tail_l_base, max(0, rem - h_eff))

                    r_ctx = adapter.prepare_root(dom, obs)
                    step_mode, step_u = None, None
                    if adapter.is_cf_jepa:
                        if bi >= 1:
                            if cached_u is not None:
                                step_mode, step_u = 'cached_residual', cached_u
                                cf_cached_steps += 1
                                cf_u_norms.append(float(cached_u.norm().item()))
                            elif prev_exec_incomplete:
                                cf_incomplete_fb_steps += 1
                                u_warm = adapter.compute_cf_warmup_residual_z(r_ctx)
                                step_mode, step_u = ('cached_residual', u_warm) if u_warm is not None else ('factual', None)
                            else:
                                raise RuntimeError(f'Unexpected missing cached_u at P1 {dom} bi={bi}')
                        else:
                            u_warm = adapter.compute_cf_warmup_residual_z(r_ctx)
                            if u_warm is not None:
                                step_mode, step_u = 'cached_residual', u_warm
                                cf_warm_steps += 1
                                cf_u_norms.append(float(u_warm.norm().item()))
                            else:
                                step_mode, step_u = 'factual', None
                                cf_init_no_hist_steps += 1

                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _score_p1(out_r, _ac, _kn):
                        p_end = out_r['pose'][:, -1]
                        s_end = p1_subgoal_potential_s65f(dom, p_end, x_goal_t[None])
                        if out_r['pose'].shape[1] > 1:
                            s_mid = p1_subgoal_potential_s65f(dom, out_r['pose'][:, :-1], x_goal_t[None, None]).mean(dim=1)
                            return 0.85 * s_end + 0.15 * s_mid
                        return s_end

                    res_s = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx, _score_p1,
                        horizon=h_eff, tail_blocks=l_eff,
                        num_samples=int(num_samples), num_elites=int(num_elites),
                        n_iters=iters_dom, beta=2.0,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        use_anchors=True, kl_lambda=float(kl_lambda), kappa_gate=float(kappa_gate),
                        cf_mode=step_mode, custom_u_res_z=step_u,
                        seed=65200 + ep['ep_id'] * 100 + bi,
                    )
                    a_exec_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc_cnt += 1
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    bk_prev = res_s['best_knots']
                    exec_anc_prev = bool(res_s['executed_anchor'])
                    z_hat_prev = adapter.predict_cf_jepa_factual_one_step_z(r_ctx, a_exec_np) if adapter.is_cf_jepa else None

                    obs, _, term, trunc, info = env.step(a_exec_np)
                    ex_len = int(info.get('exec_len', BLOCK_STEPS_S59))
                    if adapter.is_cf_jepa and (not term) and (not trunc):
                        if ex_len == BLOCK_STEPS_S59 and z_hat_prev is not None:
                            cached_u = (adapter.encode_cf_jepa_obs_z(r_ctx, _obs_pad_from_step(obs)) - z_hat_prev) * r_ctx['om'][0].float()
                            prev_exec_incomplete = False
                        else:
                            cached_u = None
                            prev_exec_incomplete = True
                    else:
                        cached_u = None
                        prev_exec_incomplete = False

                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(bk_prev, exec_anc_prev, x_prev_t, x_next_t)
                    ok_sub, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    if ok_sub:
                        ever = True
                    ep_off_fin = bool(info['official_success'])
                    if term or trunc:
                        break

                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_s.append(float(ever))
                strict_s.append(float(ok_fin))
                best_r.append(float(100.0 * (1.0 - best_d / max(init_d, 1e-6))))
                fin_r.append(float(100.0 * (1.0 - fin_d / max(init_d, 1e-6))))
                off_fin.append(float(ep_off_fin))
                anchor_rate.append(float(ep_anc_cnt / max(1, n_blks_run)))
        finally:
            env.close()

        if phys_gpu is not None:
            ecc_per_dom[dom] = query_gpu_ecc_snapshot_s65i(phys_gpu)
        per_dom[dom] = dict(
            n_episodes=len(early_s),
            early_stop_subgoal_success=float(np.mean(early_s)),
            strict_final_subgoal_success=float(np.mean(strict_s)),
            best_dist_reduction_pct=float(np.mean(best_r)),
            final_dist_reduction_pct=float(np.mean(fin_r)),
            official_final_success=float(np.mean(off_fin)),
            anchor_exec_rate=float(np.mean(anchor_rate)),
            cf_warmup_used_steps=int(cf_warm_steps),
            cf_cached_used_steps=int(cf_cached_steps),
            cf_init_no_hist_factual_steps=int(cf_init_no_hist_steps),
            cf_incomplete_exec_fallback_steps=int(cf_incomplete_fb_steps),
            cf_mean_u_norm=(float(np.mean(cf_u_norms)) if cf_u_norms else 0.0),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P1-S65I {variant:22s}] {dom:15s}: Early={r["early_stop_subgoal_success"]*100:5.1f}% '
            f'Strict={r["strict_final_subgoal_success"]*100:5.1f}% FinRed={r["final_dist_reduction_pct"]:+6.1f}% '
            f'Anc={r["anchor_exec_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in dom_list]))
        for k in ('early_stop_subgoal_success', 'strict_final_subgoal_success', 'best_dist_reduction_pct',
                  'final_dist_reduction_pct', 'official_final_success', 'anchor_exec_rate')
    }
    ecc_end = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    out = dict(
        protocol=dict(
            controller='AC-MPC (Stage 65f unified solver via Stage 65i FrozenBaselineAdapterS65I)',
            protocol='P1',
            variant=variant,
            seed=int(seed),
            domains=dom_list,
            shard_tag=shard_tag,
            manifest_sha256=manifest_sha256,
            n_episodes=int(n_episodes),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            use_delta_param=True,
            cw_centroid_squeeze=True,
            use_anchors=True,
            shrinking_horizon=True,
            use_hold_tail=True,
            kl_lambda=float(kl_lambda),
            kappa_gate=float(kappa_gate),
            cf_closed_loop_p05_active=bool(adapter.is_cf_jepa),
            ckpt_meta=adapter.ckpt_meta,
            eval_module_sha256=_file_sha256(Path(__file__)),
            gpu_physical_id=phys_gpu,
            ecc_start=ecc_start,
            ecc_per_domain_sync=ecc_per_dom,
            ecc_end=ecc_end,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    dtag = _domain_list_tag_s65i(dom_list)
    out_p = cdir / f'p1_aligned_{variant}_{shard_tag}_ep{int(n_episodes)}_{dtag}_s{int(seed)}.json'
    dump_strict_json_atomic_s65i(out_p, out)
    print(f'[SAVED-P1-S65I] {out_p} -> Early={summary["early_stop_subgoal_success"]*100:.2f}% Strict={summary["strict_final_subgoal_success"]*100:.2f}%', flush=True)
    return out


def eval_p2_aligned_s65i(
    variant: str,
    cf_mode: str = 'prospective',     # for CF-JEPA: 'prospective' | 'eq6_hindsight'; ignored for JEPA/LeWM
    seed: int = 6501,
    n_events: int = 48,
    num_samples: int = 256,
    num_elites: int = 32,
    n_iters: int = 4,
    kappa_gate: float = 0.05,
    kl_lambda: float = 0.01,
    domains: Optional[List[str]] = None,
    shard_tag: str = 'full',
    calib_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    require_full_calib: bool = True,
    device: str = 'cuda:0',
) -> dict:
    """Protocol 2 unified AC-MPC evaluation (exact Stage 65f parity + P0-5 T17 st_i=0 warmup & official T16 att=0)."""
    dev = torch.device(device)
    phys_gpu = detect_active_physical_gpu_s65i(device)
    ecc_start = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    ecc_per_dom = {}

    cdir = CTRL_DIR_S65I if out_dir is None else Path(out_dir)
    _ensure_isolated_path_s65i(cdir)
    cdir.mkdir(parents=True, exist_ok=True)

    man_p = DATA_S65 / 'manifest_cf_rewind_s65.pt'
    manifest_sha256 = _file_sha256(man_p)
    manifest = torch.load(man_p, map_location='cpu', weights_only=False)
    adapter = FrozenBaselineAdapterS65I(variant, seed=seed, cf_mode=cf_mode, device=device)
    eff_cf_mode = cf_mode if adapter.is_cf_jepa else 'jepa_factual'
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    cal_p = _calib_path_aligned_s65i(variant, seed=seed, calib_dir=calib_dir)
    if cal_p.exists():
        calib = json.loads(cal_p.read_text(encoding='utf-8'))
        if calib.get('weight_sha256') != adapter.ckpt_meta['weight_sha256']:
            raise ValueError(f'Val calibration weight_sha256 mismatch for {variant}!')
        if calib.get('readout_sha256') != adapter.ckpt_meta['readout_sha256']:
            raise ValueError(f'Val calibration readout_sha256 mismatch for {variant}!')
        if require_full_calib and int(calib.get('max_samples', 0)) < 256:
            raise ValueError(
                f'Val calibration at {cal_p} has max_samples={calib.get("max_samples")} < 256! Refusing partial calib.'
            )
    else:
        calib = fit_val_calib_aligned_s65i(variant, seed=seed, device=device, max_samples=256, calib_dir=calib_dir)
    calib_sha256 = _file_sha256(cal_p)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        full_cohort = manifest[dom]
        cohort_std_np = _compute_cohort_factual_std_s65d(dom, full_cohort)
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))
        cohort_std_t = torch.as_tensor(cohort_std_np, device=dev, dtype=torch.float32).view(len(oi), len(dims))
        eps_c = torch.as_tensor(calib['per_domain'][dom]['eps_contact'], device=dev, dtype=torch.float32)
        eps_n = torch.as_tensor(calib['per_domain'][dom]['eps_nocontact'], device=dev, dtype=torch.float32)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

        def _make_p2_scorer(x_goal_t: torch.Tensor):
            g_pos = x_goal_t[oi][:, dims]

            def _score_p2(out_r, _ac, _kn):
                p_hat = out_r['pose'][:, -1, oi][:, :, dims]
                diff = (p_hat - g_pos[None]) / cohort_std_t[None]
                rms = diff.pow(2).mean(dim=(-1, -2)).sqrt()
                d_eo = torch.cdist(out_r['pose'][:, -1, oi, :3], out_r['pose'][:, -1, ei, :3]).amin(dim=(-1, -2))
                is_c = (d_eo < 0.65)
                d_c = (p_hat[:, None] + eps_c[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_c = (d_c.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                d_n = (p_hat[:, None] + eps_n[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_n = (d_n.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                return torch.where(is_c, p_c, p_n) - 0.02 * rms.clamp_max(5.0)
            return _score_p2

        def _extract_hist_zoh_end(obs_dict: dict):
            if codec.is_abs and float(obs_dict['hist_valid'][1]) > 0.5:
                a_prev_blk = torch.as_tensor(obs_dict['act_hist_raw'][1, :, :codec.adim], device=dev, dtype=torch.float32)
                return codec.undither_block_end(a_prev_blk)
            return None

        init_nontriv, os_std, os_comp, os_anc = [], [], [], []
        t16_std, t16_comp, t16_any3 = [[], [], []], [[], [], []], []
        t16_incomplete_prev_fb = 0
        t17_std, t17_comp = [], []
        t17_st0_warmup_cnt, t17_cached_cnt, t17_incomplete_fb_cnt = 0, 0, 0

        try:
            for ev in full_cohort[:int(n_events)]:
                x_g1_np = ev['x_goal_h1']
                scorer_g1 = _make_p2_scorer(torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32))

                # ---- 1-Shot (H=1) ----
                obs0 = restore_env_s65d(env, dom, ev['restore_spec'])
                if float(np.max(np.abs(obs0['x'][:, :3] - ev['obs0']['x'][:, :3]))) >= 1e-3:
                    raise RuntimeError(f'P2 1-shot rewind drift on {dom} ev={ev["event_id"]}')
                init_nontriv.append(bool(_rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np) >= 0.2))
                r_ctx = adapter.prepare_root(dom, obs0)

                m1, u1, b0_o1, b0_a1 = None, None, None, None
                if adapter.is_cf_jepa:
                    if eff_cf_mode == 'eq6_hindsight':
                        m1, b0_o1, b0_a1 = 'eq6_hindsight', ev['obs_b0_h1'], ev['a_b0_h1']
                    else:
                        u_w = adapter.compute_cf_warmup_residual_z(r_ctx)
                        m1, u1 = ('cached_residual', u_w) if u_w is not None else ('factual', None)

                res1 = solve_ac_mpc_s65f(
                    adapter, codec, r_ctx, scorer_g1,
                    horizon=1, tail_blocks=0,
                    num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                    beta=2.0, prev_action_end=_extract_hist_zoh_end(obs0),
                    use_anchors=True, kl_lambda=float(kl_lambda), kappa_gate=float(kappa_gate),
                    cf_mode=m1, obs_b0_h1_pad=b0_o1, a_b0_h1_raw=b0_a1, custom_u_res_z=u1,
                    seed=65300 + ev['event_id'] * 13,
                )
                o1, _, _, _, inf1 = env.step(res1['a_exec'].cpu().numpy().astype(np.float32))
                os_std.append(float(_rms_std_dist_s65d(dom, o1['x'], x_g1_np, cohort_std_np) < 0.2))
                os_comp.append(int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)
                os_anc.append(float(res1['executed_anchor']))

                # ---- Table 16: 3 Rewind Attempts ----
                # Official CF-JEPA `planning.py:153-170` retry rule for `eq6_hindsight`:
                #   att==0 starts at zero residual (`factual`, matches Stage 65f!), att>=1 uses previous attempt eq6 residual.
                # For `prospective`: causal warmup residual on every attempt (no rewind feedback privilege).
                prev_obs_pad_cf, prev_act_raw_cf = None, None
                any_ok = False
                for att in range(3):
                    obs_r = restore_env_s65d(env, dom, ev['restore_spec'])
                    if float(np.max(np.abs(obs_r['x'][:, :3] - ev['obs0']['x'][:, :3]))) >= 1e-3:
                        raise RuntimeError(f'P2 T16 rewind drift on {dom} ev={ev["event_id"]}')
                    missing_prev_res = (att >= 1 and prev_obs_pad_cf is None)
                    r_ctx_r = adapter.prepare_root(dom, obs_r)

                    m_att, u_att, b0_oa, b0_aa = None, None, None, None
                    if adapter.is_cf_jepa:
                        if eff_cf_mode == 'eq6_hindsight':
                            if att == 0:
                                m_att = 'factual'  # Official `planning.py:153` & Stage 65f parity!
                            elif prev_obs_pad_cf is not None:
                                m_att, b0_oa, b0_aa = 'eq6_hindsight', prev_obs_pad_cf, prev_act_raw_cf
                            else:
                                m_att = 'factual'
                                t16_incomplete_prev_fb += 1
                        else:
                            u_w = adapter.compute_cf_warmup_residual_z(r_ctx_r)
                            m_att, u_att = ('cached_residual', u_w) if u_w is not None else ('factual', None)

                    res_a = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx_r, scorer_g1,
                        horizon=1, tail_blocks=0,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                        beta=2.0, prev_action_end=_extract_hist_zoh_end(obs_r),
                        use_anchors=True, kl_lambda=float(kl_lambda), kappa_gate=float(kappa_gate),
                        cf_mode=m_att, obs_b0_h1_pad=b0_oa, a_b0_h1_raw=b0_aa, custom_u_res_z=u_att,
                        seed=65400 + ev['event_id'] * 31 + att * 97,
                    )
                    a_att_np = res_a['a_exec'].cpu().numpy().astype(np.float32)
                    o_att, _, _, _, inf_a = env.step(a_att_np)
                    comp_a = (int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59) and (not missing_prev_res)
                    ok_a = bool(_rms_std_dist_s65d(dom, o_att['x'], x_g1_np, cohort_std_np) < 0.2)
                    any_ok = any_ok or ok_a
                    t16_std[att].append(float(ok_a))
                    t16_comp[att].append(bool(comp_a))
                    if int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59:
                        prev_obs_pad_cf, prev_act_raw_cf = _obs_pad_from_step(o_att), a_att_np
                    else:
                        prev_obs_pad_cf, prev_act_raw_cf = None, None
                t16_any3.append(float(any_ok))

                # ---- Table 17: 3 Consecutive H=1 Replanning Steps (P0-5: st_i==0 warmup + st_i>=1 cached!) ----
                obs_t17 = restore_env_s65d(env, dom, ev['restore_spec'])
                if float(np.max(np.abs(obs_t17['x'][:, :3] - ev['obs0']['x'][:, :3]))) >= 1e-3:
                    raise RuntimeError(f'P2 T17 rewind drift on {dom} ev={ev["event_id"]}')
                t17_steps, t17_blks, cached_u = 0, 0, None
                prev_t17_incomplete = False
                prev_a_t17 = _extract_hist_zoh_end(obs_t17)
                for st_i in range(3):
                    r_ctx_t = adapter.prepare_root(dom, obs_t17)
                    mt, uu = None, None
                    if adapter.is_cf_jepa:
                        if st_i >= 1:
                            if cached_u is not None:
                                mt, uu = 'cached_residual', cached_u
                                t17_cached_cnt += 1
                            elif prev_t17_incomplete:
                                t17_incomplete_fb_cnt += 1
                                u_w = adapter.compute_cf_warmup_residual_z(r_ctx_t)
                                mt, uu = ('cached_residual', u_w) if u_w is not None else ('factual', None)
                            else:
                                raise RuntimeError(f'Unexpected missing cached_u at P2 T17 {dom} st_i={st_i}')
                        else:
                            u_w = adapter.compute_cf_warmup_residual_z(r_ctx_t)
                            if u_w is not None:
                                mt, uu = 'cached_residual', u_w
                                t17_st0_warmup_cnt += 1
                            else:
                                mt, uu = 'factual', None

                    res_t = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx_t, scorer_g1,
                        horizon=1, tail_blocks=0,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                        beta=2.0, prev_action_end=prev_a_t17,
                        use_anchors=True, kl_lambda=float(kl_lambda), kappa_gate=float(kappa_gate),
                        cf_mode=mt, custom_u_res_z=uu,
                        seed=65500 + ev['event_id'] * 43 + st_i * 7,
                    )
                    a_t17_np = res_t['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_t17 = res_t['a_exec_end_undithered'].detach().clone()
                    z_hat_p = adapter.predict_cf_jepa_factual_one_step_z(r_ctx_t, a_t17_np) if adapter.is_cf_jepa else None

                    obs_t17, _, tmr, trr, infr = env.step(a_t17_np)
                    exr = int(infr.get('exec_len', 5))
                    t17_steps += exr
                    t17_blks += 1
                    if adapter.is_cf_jepa and (not tmr) and (not trr):
                        if exr == BLOCK_STEPS_S59 and z_hat_p is not None:
                            cached_u = (adapter.encode_cf_jepa_obs_z(r_ctx_t, _obs_pad_from_step(obs_t17)) - z_hat_p) * r_ctx_t['om'][0].float()
                            prev_t17_incomplete = False
                        else:
                            cached_u = None
                            prev_t17_incomplete = True
                    else:
                        cached_u = None
                        prev_t17_incomplete = False
                    if tmr or trr:
                        break
                t17_std.append(float(_rms_std_dist_s65d(dom, obs_t17['x'], x_g1_np, cohort_std_np) < 0.2))
                t17_comp.append(t17_blks == 3 and t17_steps == 15)
        finally:
            env.close()

        if phys_gpu is not None:
            ecc_per_dom[dom] = query_gpu_ecc_snapshot_s65i(phys_gpu)
        nt_idx = [i for i, f in enumerate(init_nontriv) if f]
        per_dom[dom] = dict(
            n_events=len(os_std),
            n_nontrivial_init=len(nt_idx),
            init_lt02_rate=float(1.0 - np.mean(init_nontriv)),
            oneshot=_agg_comp(os_std, os_comp),
            oneshot_nontrivial=_agg_comp([os_std[i] for i in nt_idx], [os_comp[i] for i in nt_idx]) if nt_idx else None,
            oneshot_anchor_rate=float(np.mean(os_anc)),
            t16_att1=_agg_comp(t16_std[0], t16_comp[0]),
            t16_att2=_agg_comp(t16_std[1], t16_comp[1]),
            t16_att3=_agg_comp(t16_std[2], t16_comp[2]),
            t16_any3_all=float(np.mean(t16_any3)),
            t16_incomplete_prev_fallback_cnt=int(t16_incomplete_prev_fb),
            t17=_agg_comp(t17_std, t17_comp),
            t17_nontrivial=_agg_comp([t17_std[i] for i in nt_idx], [t17_comp[i] for i in nt_idx]) if nt_idx else None,
            t17_st0_warmup_used=int(t17_st0_warmup_cnt),
            t17_cached_used=int(t17_cached_cnt),
            t17_incomplete_exec_fallback_cnt=int(t17_incomplete_fb_cnt),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P2-S65I {variant:22s}/{eff_cf_mode:13s}] {dom:15s}: 1S={r["oneshot"]["complete_only"]*100:5.1f}% '
            f'(NT={r["oneshot_nontrivial"]["complete_only"]*100 if r["oneshot_nontrivial"] else 0:5.1f}%) '
            f'Any3={r["t16_any3_all"]*100:5.1f}% T17={r["t17"]["complete_only"]*100:5.1f}% '
            f'Anc={r["oneshot_anchor_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    def _m_comp(key):
        vals = [per_dom[d][key]['complete_only'] for d in dom_list if per_dom[d].get(key) and per_dom[d][key].get('complete_only') is not None]
        return float(np.mean(vals)) if vals else None

    def _m_all(key):
        vals = [per_dom[d][key]['all_end_state'] for d in dom_list if per_dom[d].get(key) and per_dom[d][key].get('all_end_state') is not None]
        return float(np.mean(vals)) if vals else None

    summary = dict(
        oneshot_complete=_m_comp('oneshot'),
        oneshot_all_end_state=_m_all('oneshot'),
        oneshot_nontrivial_complete=_m_comp('oneshot_nontrivial'),
        t16_att1_complete=_m_comp('t16_att1'),
        t16_att2_complete=_m_comp('t16_att2'),
        t16_att3_complete=_m_comp('t16_att3'),
        t16_any3_all=float(np.mean([per_dom[d]['t16_any3_all'] for d in dom_list])),
        t17_complete=_m_comp('t17'),
        t17_all_end_state=_m_all('t17'),
        t17_nontrivial_complete=_m_comp('t17_nontrivial'),
        oneshot_anchor_rate=float(np.mean([per_dom[d]['oneshot_anchor_rate'] for d in dom_list])),
    )
    ecc_end = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    mode_sfx = f'__{eff_cf_mode}' if adapter.is_cf_jepa else ''
    out = dict(
        protocol=dict(
            controller='AC-MPC (Stage 65f unified solver via Stage 65i FrozenBaselineAdapterS65I)',
            protocol='P2',
            variant=variant,
            cf_mode=eff_cf_mode,
            seed=int(seed),
            domains=dom_list,
            shard_tag=shard_tag,
            manifest_sha256=manifest_sha256,
            n_events=int(n_events),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            p2_score_mode='prob_success',
            kappa_gate=float(kappa_gate),
            kl_lambda=float(kl_lambda),
            use_delta_param=True,
            cw_centroid_squeeze=True,
            use_anchors=True,
            t16_att0_rule=('zero_residual_official_planning_py_153' if eff_cf_mode == 'eq6_hindsight' else 'prospective_warmup_or_jepa'),
            t17_st0_rule='prospective_warmup_residual_p05_fix',
            val_calib_path=str(cal_p),
            val_calib_sha256=calib_sha256,
            val_calib_max_samples=int(calib.get('max_samples', 256)),
            cf_closed_loop_p05_active=bool(adapter.is_cf_jepa),
            ckpt_meta=adapter.ckpt_meta,
            eval_module_sha256=_file_sha256(Path(__file__)),
            gpu_physical_id=phys_gpu,
            ecc_start=ecc_start,
            ecc_per_domain_sync=ecc_per_dom,
            ecc_end=ecc_end,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    dtag = _domain_list_tag_s65i(dom_list)
    out_p = cdir / f'p2_aligned_{variant}{mode_sfx}_{shard_tag}_ev{int(n_events)}_{dtag}_s{int(seed)}.json'
    dump_strict_json_atomic_s65i(out_p, out)
    print(
        f'[SAVED-P2-S65I] {out_p} -> 1S={summary["oneshot_complete"]*100:.2f}% '
        f'(NT={summary["oneshot_nontrivial_complete"]*100:.2f}%) '
        f'Any3={summary["t16_any3_all"]*100:.2f}% T17={summary["t17_complete"]*100:.2f}%',
        flush=True,
    )
    return out


def eval_p3_aligned_s65i(
    variant: str,
    seed: int = 6501,
    offline_steps: int = 6000,
    n_eval: int = 32,
    num_samples: int = 128,
    num_elites: int = 16,
    n_iters: int = 4,
    kl_lambda: float = 0.02,
    p3_phi_tiebreak: float = 0.15,
    domains: Optional[List[str]] = None,
    shard_tag: str = 'full',
    out_dir: Optional[Path] = None,
    device: str = 'cuda:0',
) -> dict:
    """Protocol 3 (`frozen_wm_swap`) reusing read-only frozen Stage 65f `(W_psi, pi_phi)` + P0-5 closed-loop CF residual."""
    dev = torch.device(device)
    phys_gpu = detect_active_physical_gpu_s65i(device)
    ecc_start = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    ecc_per_dom = {}

    cdir = CTRL_DIR_S65I if out_dir is None else Path(out_dir)
    _ensure_isolated_path_s65i(cdir)
    cdir.mkdir(parents=True, exist_ok=True)

    eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    adapter = FrozenBaselineAdapterS65I(variant, seed=seed, cf_mode='prospective', device=device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    tau_cap = 5

    per_dom = {}
    p3_shared_hashes = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        ck_p = _shared_p3_ckpt_path_s65f(dom, True, int(offline_steps), int(seed))
        if not ck_p.exists():
            raise FileNotFoundError(f'Read-only shared P3 checkpoint missing: {ck_p}')
        p3_shared_hashes[dom] = _file_sha256(ck_p)
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        critic = ResidualTerminalValueS65F(dom, int(ck['state_dim']), hid=256).to(dev).eval()
        critic.load_state_dict(ck['critic_state'], strict=True)
        prior = DistilledPriorPolicyS65F(dom, int(ck['state_dim']), int(ck['blk_param_dim']), hid=256).to(dev).eval()
        prior.load_state_dict(ck['prior_state'], strict=True)

        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        h_base, l_base = P3_HORIZON_TAIL_S65F[dom]
        fin_succ, sub_any, nat_prim, ret_list, plan_ms = [], [], [], [], []
        cf_warm_steps, cf_cached_steps, cf_init_no_hist_steps, cf_incomplete_fb_steps = 0, 0, 0, 0
        cf_u_norms = []

        try:
            for ei, ep_spec in enumerate(eval_manifest[dom][:int(n_eval)]):
                obs = (
                    restore_env_s65d(env, dom, ep_spec['restore_spec'])
                    if (isinstance(ep_spec, dict) and 'restore_spec' in ep_spec)
                    else env.reset(seed=int(ep_spec))
                )
                gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)

                warm_k, prev_a_end = None, None
                ep_ret, ep_any, ep_fin, ep_frac, ep_max_r = 0.0, False, False, 0.0, 0.0
                cached_u = None
                prev_exec_incomplete = False

                for bi in range(env.max_steps):
                    tau_rem = env.max_steps - bi
                    tp0 = time.perf_counter()
                    h_eff = min(h_base, tau_rem)
                    l_eff = min(l_base, max(0, tau_rem - h_eff))

                    r_ctx = adapter.prepare_root(dom, obs)
                    step_mode, step_u = None, None
                    if adapter.is_cf_jepa:
                        if bi >= 1:
                            if cached_u is not None:
                                step_mode, step_u = 'cached_residual', cached_u
                                cf_cached_steps += 1
                                cf_u_norms.append(float(cached_u.norm().item()))
                            elif prev_exec_incomplete:
                                cf_incomplete_fb_steps += 1
                                u_warm = adapter.compute_cf_warmup_residual_z(r_ctx)
                                step_mode, step_u = ('cached_residual', u_warm) if u_warm is not None else ('factual', None)
                            else:
                                raise RuntimeError(f'Unexpected missing cached_u at P3 {dom} ei={ei} bi={bi}')
                        else:
                            u_warm = adapter.compute_cf_warmup_residual_z(r_ctx)
                            if u_warm is not None:
                                step_mode, step_u = 'cached_residual', u_warm
                                cf_warm_steps += 1
                                cf_u_norms.append(float(u_warm.norm().item()))
                            else:
                                step_mode, step_u = 'factual', None
                                cf_init_no_hist_steps += 1
                        r_ctx['step_cf_mode'] = step_mode
                        r_ctx['step_u_res_z'] = step_u

                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    tau_end = min(tau_end_raw, tau_cap) if tau_end_raw > 0 else 0
                    tau_prior_q = min(tau_rem, tau_cap)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _score_p3(out_r, _ac, _kn):
                        x_end = out_r['pose'][:, -1]
                        p_end = out_r['proprio'][:, -1]
                        gb_e = gb_t[None].expand(x_end.shape[0], -1, -1)
                        tau_e = torch.full((x_end.shape[0],), float(tau_end), device=dev, dtype=torch.float32)
                        w_end = critic.value(x_end, p_end, gb_e, tau_e)
                        if float(p3_phi_tiebreak) > 0.0 and tau_end_raw > 0:
                            w_end = w_end + float(p3_phi_tiebreak) * task_potential_s65f(dom, x_end, gb_e)
                        if dom in ('ogbench_single', 'ogbench_double', 'pusht') and out_r['pose'].shape[1] > 1:
                            s_all = native_score_s65f(dom, out_r['pose'], gb_e[:, None].expand(-1, out_r['pose'].shape[1], -1, -1))
                            return torch.maximum(w_end, s_all.amax(dim=1))
                        return w_end

                    res_s = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx, _score_p3,
                        horizon=h_eff, tail_blocks=l_eff,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                        beta=2.0, warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=tau_prior_q,
                        n_prior_rollouts=24, use_anchors=True, kl_lambda=float(kl_lambda),
                        cf_mode=step_mode, custom_u_res_z=step_u,
                        seed=65700 + ei * 1000 + bi,
                    )
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    bk_prev = res_s['best_knots']
                    exec_anc_prev = bool(res_s['executed_anchor'])
                    z_hat_prev = adapter.predict_cf_jepa_factual_one_step_z(r_ctx, a_np) if adapter.is_cf_jepa else None

                    obs, rew, term, trunc, info = env.step(a_np)
                    ex_len = int(info.get('exec_len', BLOCK_STEPS_S59))
                    if adapter.is_cf_jepa and (not term) and (not trunc):
                        if ex_len == BLOCK_STEPS_S59 and z_hat_prev is not None:
                            cached_u = (adapter.encode_cf_jepa_obs_z(r_ctx, _obs_pad_from_step(obs)) - z_hat_prev) * r_ctx['om'][0].float()
                            prev_exec_incomplete = False
                        else:
                            cached_u = None
                            prev_exec_incomplete = True
                    else:
                        cached_u = None
                        prev_exec_incomplete = False

                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(bk_prev, exec_anc_prev, x_prev_t, x_next_t)
                    ep_ret += float(rew)
                    ep_any = ep_any or bool(info.get('official_substep_any_success', False))
                    ep_fin = bool(info.get('official_success', False))
                    ep_frac = float(info.get('official_frac_success', float(ep_fin)))
                    ep_max_r = max(ep_max_r, float(info.get('official_substep_max_reward', ep_frac)))
                    if term or trunc:
                        break
                fin_succ.append(float(ep_fin))
                sub_any.append(float(ep_any))
                ret_list.append(float(ep_ret))
                if dom == 'pusht':
                    nat_prim.append(float(ep_max_r))
                elif dom.startswith('cw_'):
                    nat_prim.append(float(ep_frac))
                else:
                    nat_prim.append(float(ep_fin))
        finally:
            env.close()

        if phys_gpu is not None:
            ecc_per_dom[dom] = query_gpu_ecc_snapshot_s65i(phys_gpu)
        per_dom[dom] = dict(
            n_episodes=len(fin_succ),
            official_final_success_rate=float(np.mean(fin_succ)),
            official_substep_any_success_rate=float(np.mean(sub_any)),
            official_native_primary_score=float(np.mean(nat_prim)),
            official_return_mean=float(np.mean(ret_list)),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            cf_warmup_used_steps=int(cf_warm_steps),
            cf_cached_used_steps=int(cf_cached_steps),
            cf_init_no_hist_factual_steps=int(cf_init_no_hist_steps),
            cf_incomplete_exec_fallback_steps=int(cf_incomplete_fb_steps),
            cf_mean_u_norm=(float(np.mean(cf_u_norms)) if cf_u_norms else 0.0),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P3-S65I {variant:22s}] {dom:15s}: Fin={r["official_final_success_rate"]*100:5.1f}% '
            f'Any={r["official_substep_any_success_rate"]*100:5.1f}% Nat={r["official_native_primary_score"]*100:5.1f}% '
            f'Ret={r["official_return_mean"]:+6.2f} ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in dom_list]))
        for k in ('official_final_success_rate', 'official_substep_any_success_rate',
                  'official_native_primary_score', 'official_return_mean', 'plan_ms_per_block')
    }
    ecc_end = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    out = dict(
        protocol=dict(
            controller='AC-MPC (Stage 65f unified solver via Stage 65i FrozenBaselineAdapterS65I)',
            protocol='P3_frozen_wm_swap',
            variant=variant,
            seed=int(seed),
            domains=dom_list,
            shard_tag=shard_tag,
            eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({d: eval_manifest[d] for d in dom_list}, int(n_eval)),
            offline_steps=int(offline_steps),
            n_eval=int(n_eval),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            kl_lambda=float(kl_lambda),
            use_anchors=True,
            cw_centroid_squeeze=True,
            p3_phi_tiebreak=float(p3_phi_tiebreak),
            frozen_tau_query_cap=int(tau_cap),
            p3_shared_ckpt_sha256=p3_shared_hashes,
            cf_closed_loop_p05_active=bool(adapter.is_cf_jepa),
            ckpt_meta=adapter.ckpt_meta,
            eval_module_sha256=_file_sha256(Path(__file__)),
            gpu_physical_id=phys_gpu,
            ecc_start=ecc_start,
            ecc_per_domain_sync=ecc_per_dom,
            ecc_end=ecc_end,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    dtag = _domain_list_tag_s65i(dom_list)
    out_p = cdir / f'p3_aligned_{variant}_{shard_tag}_n{int(n_eval)}_{dtag}_s{int(seed)}.json'
    dump_strict_json_atomic_s65i(out_p, out)
    print(
        f'[SAVED-P3-S65I] {out_p} -> Fin={summary["official_final_success_rate"]*100:.2f}% '
        f'Any={summary["official_substep_any_success_rate"]*100:.2f}% Nat={summary["official_native_primary_score"]*100:.2f}%',
        flush=True,
    )
    return out


def merge_control_shards_s65i(
    shard_paths: List[Path],
    out_path: Path,
    expected_domains: Optional[List[str]] = None,
) -> dict:
    """Strictly verified, isolated, atomic shard merger (fixes P0-10!)."""
    _ensure_isolated_path_s65i(out_path)
    if not shard_paths:
        raise ValueError('No shard paths provided.')
    shards = [json.loads(Path(p).read_text(encoding='utf-8')) for p in shard_paths]
    p0 = shards[0]['protocol']
    proto_kind = p0['protocol']

    # Strict budget/protocol fields that MUST match verbatim across every shard (NO `assert`!)
    common_keys = (
        'protocol', 'variant', 'seed', 'num_samples', 'num_elites', 'n_iters',
        'kl_lambda', 'use_anchors', 'cw_centroid_squeeze', 'cf_closed_loop_p05_active',
        'eval_module_sha256',
    )
    proto_extra_keys = {
        'P1': ('manifest_sha256', 'n_episodes', 'use_delta_param', 'shrinking_horizon', 'use_hold_tail', 'kappa_gate'),
        'P2': ('manifest_sha256', 'cf_mode', 'n_events', 'p2_score_mode', 'kappa_gate', 'use_delta_param',
               't16_att0_rule', 't17_st0_rule', 'val_calib_sha256', 'val_calib_max_samples'),
        'P3_frozen_wm_swap': ('offline_steps', 'n_eval', 'p3_phi_tiebreak', 'frozen_tau_query_cap'),
    }
    if proto_kind not in proto_extra_keys:
        raise ValueError(f'Unknown protocol={proto_kind!r}')

    check_keys = common_keys + proto_extra_keys[proto_kind]
    ckpt_keys = ('variant', 'family', 'seed', 'steps_completed', 'best_step', 'n_params',
                 'spec_hash', 'weight_sha256', 'readout_sha256')

    # Verify manifest file SHA-256 on disk for P1/P2 (prevents stale/mismatched manifest across shards!)
    if proto_kind == 'P1':
        exp_man_sha = _file_sha256(DATA_S65E / 'manifest_fork25_50ep_s65e.pt')
        if p0.get('manifest_sha256') != exp_man_sha:
            raise ValueError(f'P1 manifest_sha256 mismatch vs disk: expected={exp_man_sha}, got={p0.get("manifest_sha256")}')
    elif proto_kind == 'P2':
        exp_man_sha = _file_sha256(DATA_S65 / 'manifest_cf_rewind_s65.pt')
        if p0.get('manifest_sha256') != exp_man_sha:
            raise ValueError(f'P2 manifest_sha256 mismatch vs disk: expected={exp_man_sha}, got={p0.get("manifest_sha256")}')

    eval_manifest_p3 = (
        torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
        if proto_kind == 'P3_frozen_wm_swap'
        else None
    )

    merged_doms = {}
    merged_p3_shared_hashes = {}
    shard_provenance = []
    for sp, s in zip(shard_paths, shards):
        pr = s['protocol']
        for k in check_keys:
            if k not in p0 or k not in pr:
                raise ValueError(f'Shard missing mandatory protocol key={k!r} in {sp}')
            if pr[k] != p0[k]:
                raise ValueError(f'Shard protocol mismatch on key={k!r}: ref={p0[k]!r} vs shard({sp})={pr[k]!r}')
        if 'ckpt_meta' not in p0 or 'ckpt_meta' not in pr:
            raise ValueError(f'Shard missing mandatory `ckpt_meta` in {sp}')
        for ck_k in ckpt_keys:
            if ck_k not in p0['ckpt_meta'] or ck_k not in pr['ckpt_meta']:
                raise ValueError(f'Shard missing mandatory ckpt_meta key={ck_k!r} in {sp}')
            if pr['ckpt_meta'][ck_k] != p0['ckpt_meta'][ck_k]:
                raise ValueError(
                    f'Shard ckpt_meta mismatch on key={ck_k!r}: ref={p0["ckpt_meta"][ck_k]!r} vs shard({sp})={pr["ckpt_meta"][ck_k]!r}'
                )
        if proto_kind == 'P3_frozen_wm_swap':
            exp_sub_sha = _manifest_seeds_sha256_s65d({d: eval_manifest_p3[d] for d in pr['domains']}, int(pr['n_eval']))
            if pr.get('eval_manifest_seeds_sha256') != exp_sub_sha:
                raise ValueError(
                    f'P3 shard manifest SHA mismatch in {sp}: expected={exp_sub_sha}, got={pr.get("eval_manifest_seeds_sha256")}'
                )
            p3_hmap = pr.get('p3_shared_ckpt_sha256', None)
            if not isinstance(p3_hmap, dict):
                raise ValueError(f'P3 shard missing `p3_shared_ckpt_sha256` dict in {sp}')
            for d in pr['domains']:
                if d not in p3_hmap:
                    raise ValueError(f'P3 shard missing shared ckpt SHA for domain {d!r} in {sp}')
                disk_sha = _file_sha256(_shared_p3_ckpt_path_s65f(d, True, int(pr['offline_steps']), int(pr['seed'])))
                if p3_hmap[d] != disk_sha:
                    raise ValueError(f'P3 shared ckpt SHA mismatch vs disk for {d}: shard={p3_hmap[d]} vs disk={disk_sha}')
                merged_p3_shared_hashes[d] = disk_sha

        shard_provenance.append(dict(
            path=str(sp),
            domains=pr['domains'],
            gpu_physical_id=pr.get('gpu_physical_id'),
            ecc_start=pr.get('ecc_start'),
            ecc_per_domain_sync=pr.get('ecc_per_domain_sync'),
            ecc_end=pr.get('ecc_end'),
        ))
        for d, rec in s['per_domain'].items():
            if d in merged_doms:
                raise ValueError(f'Duplicate domain {d!r} in shard merge ({sp})')
            # Verify per-domain sample count matches declared protocol budget!
            if proto_kind == 'P1' and int(rec['n_episodes']) != int(p0['n_episodes']):
                raise ValueError(f'P1 per-domain n_episodes mismatch on {d}: {rec["n_episodes"]} != {p0["n_episodes"]}')
            if proto_kind == 'P2' and int(rec['n_events']) != int(p0['n_events']):
                raise ValueError(f'P2 per-domain n_events mismatch on {d}: {rec["n_events"]} != {p0["n_events"]}')
            if proto_kind == 'P3_frozen_wm_swap' and int(rec['n_episodes']) != int(p0['n_eval']):
                raise ValueError(f'P3 per-domain n_episodes mismatch on {d}: {rec["n_episodes"]} != {p0["n_eval"]}')
            merged_doms[d] = rec

    target_doms = list(OFFICIAL_DOMAINS_S54) if expected_domains is None else list(expected_domains)
    missing = [d for d in target_doms if d not in merged_doms]
    extra = [d for d in merged_doms if d not in target_doms]
    if missing or extra:
        raise ValueError(f'Domain set mismatch in shard merge: missing={missing}, extra={extra}')

    ordered_per_dom = {d: merged_doms[d] for d in target_doms}
    if proto_kind == 'P1':
        summary = {
            k: float(np.mean([ordered_per_dom[d][k] for d in target_doms]))
            for k in ('early_stop_subgoal_success', 'strict_final_subgoal_success', 'best_dist_reduction_pct',
                      'final_dist_reduction_pct', 'official_final_success', 'anchor_exec_rate')
        }
    elif proto_kind == 'P2':
        def _mc(key):
            vals = [ordered_per_dom[d][key]['complete_only'] for d in target_doms if ordered_per_dom[d].get(key) and ordered_per_dom[d][key].get('complete_only') is not None]
            return float(np.mean(vals)) if vals else None
        def _ma(key):
            vals = [ordered_per_dom[d][key]['all_end_state'] for d in target_doms if ordered_per_dom[d].get(key) and ordered_per_dom[d][key].get('all_end_state') is not None]
            return float(np.mean(vals)) if vals else None
        summary = dict(
            oneshot_complete=_mc('oneshot'),
            oneshot_all_end_state=_ma('oneshot'),
            oneshot_nontrivial_complete=_mc('oneshot_nontrivial'),
            t16_att1_complete=_mc('t16_att1'),
            t16_att2_complete=_mc('t16_att2'),
            t16_att3_complete=_mc('t16_att3'),
            t16_any3_all=float(np.mean([ordered_per_dom[d]['t16_any3_all'] for d in target_doms])),
            t17_complete=_mc('t17'),
            t17_all_end_state=_ma('t17'),
            t17_nontrivial_complete=_mc('t17_nontrivial'),
            oneshot_anchor_rate=float(np.mean([ordered_per_dom[d]['oneshot_anchor_rate'] for d in target_doms])),
        )
    else:
        summary = {
            k: float(np.mean([ordered_per_dom[d][k] for d in target_doms]))
            for k in ('official_final_success_rate', 'official_substep_any_success_rate',
                      'official_native_primary_score', 'official_return_mean', 'plan_ms_per_block')
        }

    merged_proto = dict(p0)
    merged_proto['domains'] = target_doms
    merged_proto['shard_tag'] = 'merged_all8' if target_doms == list(OFFICIAL_DOMAINS_S54) else f'merged_{len(target_doms)}'
    merged_proto['merged_from_shards'] = shard_provenance
    if proto_kind == 'P3_frozen_wm_swap':
        merged_proto['p3_shared_ckpt_sha256'] = {d: merged_p3_shared_hashes[d] for d in target_doms}
        merged_proto['eval_manifest_seeds_sha256'] = _manifest_seeds_sha256_s65d(
            {d: eval_manifest_p3[d] for d in target_doms}, int(p0['n_eval']),
        )

    merged = dict(protocol=merged_proto, summary=summary, per_domain=ordered_per_dom)
    dump_strict_json_atomic_s65i(out_path, merged)
    print(f'[MERGED-S65I] {out_path} -> {summary}', flush=True)
    return merged


# =============================================================================
# 5. Comprehensive End-to-End Self-Test (Real Checkpoints, Full Offline Chain, Horizon=8, Shard Merge)
# =============================================================================

@torch.no_grad()
def verify_eval_s65i(seed: int = 6501, device: str = 'cuda:0') -> dict:
    """Comprehensive isolated self-test covering ALL Codex v2 findings without touching formal output dirs."""
    dev = torch.device(device)
    phys_gpu = detect_active_physical_gpu_s65i(device)
    ecc_start = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')
    dom = 'fetch_push'
    d = val_data[dom]
    adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])

    # Strictly isolated temp directory — NEVER touches formal `calibration/` or `control/`!
    if SELFTEST_TMP_S65I.exists():
        shutil.rmtree(SELFTEST_TMP_S65I)
    tmp_cal_dir = SELFTEST_TMP_S65I / 'calibration'
    tmp_ctrl_dir = SELFTEST_TMP_S65I / 'control'
    tmp_cal_dir.mkdir(parents=True, exist_ok=True)
    tmp_ctrl_dir.mkdir(parents=True, exist_ok=True)

    obs_sample = dict(
        x=d['ent_hist'][0, 2].numpy(),
        proprio=d['pro_hist'][0, 2].numpy(),
        obs_hist=d['obs_hist'][0].numpy(),
        act_hist_raw=d['act_hist_raw'][0].numpy(),
        hist_valid=d['hist_valid'][0].numpy(),
        ent_hist=d['ent_hist'][0].numpy(),
        pro_hist=d['pro_hist'][0].numpy(),
        act_hist_node=d['act_hist_node'][0].numpy(),
        role=d['role'][0].numpy(),
        parts=d['parts'][0].numpy(),
        part_mask=d['part_mask'][0].numpy(),
        obs_mask=d['obs_mask'][0].numpy(),
    )
    a_cands = d['a_raw_seq'][0, :, :, :, :adim].to(dev)          # (3, 5, 5, adim)
    a_cands_h8 = torch.cat([a_cands, a_cands[:, :3]], dim=1)     # (3, 8, 5, adim) covers fetch_slide H+L=8!

    report = dict(
        seed=int(seed),
        gpu_physical_id=phys_gpu,
        ecc_start=ecc_start,
        checkpoints={},
        cf_offline_vs_control_parity={},
        offline_metric_chain_smoke={},
        shard_merge_equivalence={},
        live_sim_smoke={},
    )

    try:
        # 1. Load ALL 5 real trained checkpoints (P0-6 incl. readout_sha256) + H=5 & H=8 rollout checks
        for v in FIVE_ARMS_S65I:
            adp = FrozenBaselineAdapterS65I(v, seed=seed, cf_mode='prospective', device=device, autocast_bf16=True)
            r_ctx = adp.prepare_root(dom, obs_sample)
            out5 = adp.rollout_candidates(r_ctx, a_cands)
            out8 = adp.rollout_candidates(r_ctx, a_cands_h8)
            if not (out5['pose'].shape == (3, 5, 7, 18) and torch.isfinite(out5['pose']).all()):
                raise RuntimeError(f'{v} H=5 rollout failed')
            if not (out8['pose'].shape == (3, 8, 7, 18) and torch.isfinite(out8['pose']).all()):
                raise RuntimeError(f'{v} H=8 rollout failed')
            report['checkpoints'][v] = dict(
                validated=True,
                n_params=adp.ckpt_meta['n_params'],
                best_step=adp.ckpt_meta['best_step'],
                weight_sha256_prefix=adp.ckpt_meta['weight_sha256'][:12],
                readout_sha256_prefix=(adp.ckpt_meta['readout_sha256'][:12] if adp.ckpt_meta['readout_sha256'] else None),
                h5_and_h8_finite=True,
            )

            # 2. BOTH CF-JEPA arms (k=3 & k=1): REAL adapter FP32 H1..H5 parity (<1e-6) AND bf16 H1/u (<1e-3)!
            if adp.is_cf_jepa:
                adp_fp32 = FrozenBaselineAdapterS65I(v, seed=seed, cf_mode='prospective', device=device, autocast_bf16=False)
                r_ctx32 = adp_fp32.prepare_root(dom, obs_sample)
                a_pad_3, _ = pad_act_block_s57(a_cands[None], adim, flat=False)
                obs_b0_h1 = d['obs_fut'][0, 0, 0].to(dev)
                a_b0_h1 = d['a_raw_seq'][0, 0, 0, :, :adim].numpy()

                off_prosp_fp32 = rollout_cf_jepa_aligned_s65i(
                    adp_fp32.raw, r_ctx32['obs_hist'], r_ctx32['act_hist_raw'], a_pad_3,
                    r_ctx32['om'], r_ctx32['dom_t'], mode='prospective', hist_valid=r_ctx32['hist_valid'],
                )
                ctrl_prosp_fp32 = adp_fp32.rollout_candidates(r_ctx32, a_cands, cf_mode='prospective')
                diff_prosp_fp32 = float((off_prosp_fp32['z_seq'][0] - ctrl_prosp_fp32['z_seq']).abs().max().item())

                off_eq6_fp32 = rollout_cf_jepa_aligned_s65i(
                    adp_fp32.raw, r_ctx32['obs_hist'], r_ctx32['act_hist_raw'], a_pad_3,
                    r_ctx32['om'], r_ctx32['dom_t'], mode='eq6_hindsight',
                    obs_fut_b0_h1=obs_b0_h1[None], hist_valid=r_ctx32['hist_valid'],
                )
                # Direct REAL adapter call in FP32 (closes Codex §4.4 finding!)
                ctrl_eq6_fp32 = adp_fp32.rollout_candidates(
                    r_ctx32, a_cands, cf_mode='eq6_hindsight',
                    obs_b0_h1_pad=obs_b0_h1.cpu().numpy(), a_b0_h1_raw=a_b0_h1,
                )
                diff_eq6_fp32 = float((off_eq6_fp32['z_seq'][0] - ctrl_eq6_fp32['z_seq']).abs().max().item())

                # Production bf16 checks
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    off_prosp_bf16 = rollout_cf_jepa_aligned_s65i(
                        adp.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad_3,
                        r_ctx['om'], r_ctx['dom_t'], mode='prospective', hist_valid=r_ctx['hist_valid'],
                    )
                    off_eq6_bf16 = rollout_cf_jepa_aligned_s65i(
                        adp.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad_3,
                        r_ctx['om'], r_ctx['dom_t'], mode='eq6_hindsight',
                        obs_fut_b0_h1=obs_b0_h1[None], hist_valid=r_ctx['hist_valid'],
                    )
                ctrl_prosp_bf16 = adp.rollout_candidates(r_ctx, a_cands, cf_mode='prospective')
                ctrl_eq6_bf16 = adp.rollout_candidates(
                    r_ctx, a_cands, cf_mode='eq6_hindsight',
                    obs_b0_h1_pad=obs_b0_h1.cpu().numpy(), a_b0_h1_raw=a_b0_h1,
                )
                diff_prosp_bf16 = float((off_prosp_bf16['z_seq'][0].float() - ctrl_prosp_bf16['z_seq']).abs().max().item())
                diff_eq6_u_bf16 = float((off_eq6_bf16['u_res_z'][0].float() - ctrl_eq6_bf16['u_res_z']).abs().max().item())
                diff_eq6_h1_bf16 = float((off_eq6_bf16['z_seq'][0, :, 0].float() - ctrl_eq6_bf16['z_seq'][:, 0]).abs().max().item())

                # Warmup residual at st_i==0 + step-0 cached residual propagation to H2..H5
                u_warm = adp.compute_cf_warmup_residual_z(r_ctx)
                if u_warm is None or float(u_warm.norm().item()) <= 1e-4:
                    raise RuntimeError(f'{v} warmup residual missing/zero')
                ctrl_warm = adp.rollout_candidates(r_ctx, a_cands, cf_mode='cached_residual', custom_u_res_z=u_warm)
                diff_warm_vs_prosp = float((ctrl_warm['z_seq'] - ctrl_prosp_bf16['z_seq']).abs().max().item())

                u_zero = torch.zeros_like(u_warm)
                u_shift = torch.full_like(u_warm, 0.5) * r_ctx['om'][0].float()
                ctrl_u0 = adp.rollout_candidates(r_ctx, a_cands, cf_mode='cached_residual', custom_u_res_z=u_zero)
                ctrl_u5 = adp.rollout_candidates(r_ctx, a_cands, cf_mode='cached_residual', custom_u_res_z=u_shift)
                h1_shift = float((ctrl_u5['z_seq'][:, 0] - ctrl_u0['z_seq'][:, 0]).abs().max().item())
                h2_h5_prop = float((ctrl_u5['z_seq'][:, 1:] - ctrl_u0['z_seq'][:, 1:]).abs().max().item())

                guard_hits = 0
                for bad_m in ('cached_residual', 'eq6_hindsight'):
                    try:
                        adp.rollout_candidates(r_ctx, a_cands, cf_mode=bad_m)
                    except ValueError:
                        guard_hits += 1

                if not (diff_prosp_fp32 < 1e-6 and diff_eq6_fp32 < 1e-6):
                    raise RuntimeError(f'{v} FP32 H1..H5 parity failed: prosp={diff_prosp_fp32}, eq6={diff_eq6_fp32}')
                if not (diff_prosp_bf16 < 1e-3 and diff_eq6_u_bf16 < 1e-3 and diff_eq6_h1_bf16 < 1e-3):
                    raise RuntimeError(f'{v} bf16 parity failed')
                if not (diff_warm_vs_prosp < 1e-4 and abs(h1_shift - 0.5) < 1e-3 and h2_h5_prop > 1e-4 and guard_hits == 2):
                    raise RuntimeError(f'{v} warmup/propagation/guard check failed')

                report['cf_offline_vs_control_parity'][v] = dict(
                    history_size=int(adp.raw.history_size),
                    fp32_prospective_h1_h5_max_diff=diff_prosp_fp32,
                    fp32_real_adapter_eq6_h1_h5_max_diff=diff_eq6_fp32,
                    bf16_prospective_h1_h5_max_diff=diff_prosp_bf16,
                    bf16_eq6_u_max_diff=diff_eq6_u_bf16,
                    bf16_eq6_h1_max_diff=diff_eq6_h1_bf16,
                    warmup_st0_u_norm=float(u_warm.norm().item()),
                    warmup_vs_prospective_max_diff=diff_warm_vs_prosp,
                    cached_h1_shift=h1_shift,
                    cached_h2_to_h5_propagated_delta=h2_h5_prop,
                    silent_degradation_guards_rejected=guard_hits,
                    passed=True,
                )
                del adp_fp32
            del adp
            if dev.type == 'cuda':
                torch.cuda.empty_cache()

        # 3. Real full offline metrics chain smoke test on 16-root slice of ALL 8 domains (catches P0-8/P0-9/M-ID!)
        mini_test = {
            dm: {k: (v[:16] if torch.is_tensor(v) else v) for k, v in test_data[dm].items()}
            for dm in OFFICIAL_DOMAINS_S54
        }
        for v_off in ('lewm_shared_fixed', 'cf_official_k1_20k'):
            m_o, rd_o, _, sp_o, _, _ = load_aligned_baseline_s65i(v_off, seed=seed, device=device)
            if sp_o.family in ('lewm', 'fork_jepa'):
                pm_o, rm_o = predict_jepa_split_s65(m_o, rd_o, mini_test, dev, bs=16)
                rec_o = _evaluate_model_offline_metrics_s65i(v_off, 'jepa_factual', pm_o, rm_o, mini_test, None)
                exp_bi = 0
            else:
                pm_o, rm_o = predict_cf_jepa_aligned_split_s65i(m_o, mini_test, dev, mode='eq6_hindsight', bs=16)
                rec_o = _evaluate_model_offline_metrics_s65i(f'{v_off}_eq6', 'eq6_hindsight', pm_o, rm_o, mini_test, None)
                exp_bi = 1
            if rec_o['mid_branch_idx'] != exp_bi:
                raise RuntimeError(f'Unexpected mid_branch_idx for {v_off}: {rec_o["mid_branch_idx"]} != {exp_bi}')
            p12_r2 = rec_o['unobserved_pair12']['summary']['H1']['pair12_Passive_PosEff_R2']
            p12_ct = rec_o['unobserved_pair12']['summary']['H1']['pair12_Passive_PosCT_RMSE']
            if not (math.isfinite(p12_r2) and math.isfinite(p12_ct)):
                raise RuntimeError(f'Non-finite pair12 metrics on {v_off}')
            report['offline_metric_chain_smoke'][v_off] = dict(
                mid_branch_idx=rec_o['mid_branch_idx'],
                disp_slice=rec_o['disp_slice'],
                h1_pair12_r2=p12_r2,
                h1_pair12_ct_rmse_005=p12_ct,
                h5_clean_total_branches=rec_o['contact_pred_prox']['summary']['H5']['total_valid_branches'],
                passed=True,
            )
            del m_o, rd_o
            if dev.type == 'cuda':
                torch.cuda.empty_cache()

        # 4. Isolated live simulator smoke tests (P1, P2 both modes, P3) + 2-domain shard merge equivalence + budget rejection!
        for smoke_v in ('lewm_shared_fixed', 'cf_official_k1_20k'):
            fit_val_calib_aligned_s65i(smoke_v, seed=seed, device=device, max_samples=64, val_data=val_data, calib_dir=tmp_cal_dir)
            p1_s = eval_p1_aligned_s65i(
                smoke_v, seed=seed, n_episodes=1, num_samples=32, num_elites=8, n_iters=2,
                domains=[dom], shard_tag='smoke', out_dir=tmp_ctrl_dir, device=device,
            )
            p2_s = eval_p2_aligned_s65i(
                smoke_v, cf_mode=('eq6_hindsight' if 'cf_' in smoke_v else 'prospective'),
                seed=seed, n_events=1, num_samples=32, num_elites=8, n_iters=2,
                domains=[dom], shard_tag='smoke', calib_dir=tmp_cal_dir, out_dir=tmp_ctrl_dir,
                require_full_calib=False, device=device,
            )
            p3_s = eval_p3_aligned_s65i(
                smoke_v, seed=seed, n_eval=1, num_samples=32, num_elites=8, n_iters=2,
                domains=[dom], shard_tag='smoke', out_dir=tmp_ctrl_dir, device=device,
            )
            if 'cf_' in smoke_v:
                if not (
                    p1_s['per_domain'][dom]['cf_warmup_used_steps'] >= 1
                    and p1_s['per_domain'][dom]['cf_cached_used_steps'] >= 1
                    and p2_s['per_domain'][dom]['t17_st0_warmup_used'] >= 1
                    and p2_s['per_domain'][dom]['t17_cached_used'] >= 1
                    and p3_s['per_domain'][dom]['cf_cached_used_steps'] >= 1
                    and p2_s['protocol']['t16_att0_rule'] == 'zero_residual_official_planning_py_153'
                ):
                    raise RuntimeError(f'CF residual telemetry check failed on {smoke_v}')
            report['live_sim_smoke'][smoke_v] = dict(
                p1_cf_warm_cached=(p1_s['per_domain'][dom]['cf_warmup_used_steps'], p1_s['per_domain'][dom]['cf_cached_used_steps']),
                p2_t17_st0_warm_cached=(p2_s['per_domain'][dom]['t17_st0_warmup_used'], p2_s['per_domain'][dom]['t17_cached_used']),
                p3_cf_cached=p3_s['per_domain'][dom]['cf_cached_used_steps'],
                passed=True,
            )

        # 5. Shard merge exact equivalence test (1+1 merged == 2-domain single process) + mismatched-budget & isolation rejection!
        doms_2 = ['fetch_push', 'fetch_slide']
        p1_single2 = eval_p1_aligned_s65i(
            'lewm_shared_fixed', seed=seed, n_episodes=1, num_samples=32, num_elites=8, n_iters=2,
            domains=doms_2, shard_tag='eq_single2', out_dir=tmp_ctrl_dir, device=device,
        )
        eval_p1_aligned_s65i(
            'lewm_shared_fixed', seed=seed, n_episodes=1, num_samples=32, num_elites=8, n_iters=2,
            domains=['fetch_push'], shard_tag='eq_s1', out_dir=tmp_ctrl_dir, device=device,
        )
        eval_p1_aligned_s65i(
            'lewm_shared_fixed', seed=seed, n_episodes=1, num_samples=32, num_elites=8, n_iters=2,
            domains=['fetch_slide'], shard_tag='eq_s2', out_dir=tmp_ctrl_dir, device=device,
        )
        s1_p = next(tmp_ctrl_dir.glob('p1_aligned_lewm_shared_fixed_eq_s1_*.json'))
        s2_p = next(tmp_ctrl_dir.glob('p1_aligned_lewm_shared_fixed_eq_s2_*.json'))
        m_out = tmp_ctrl_dir / 'merged_eq2.json'
        p1_merged2 = merge_control_shards_s65i([s1_p, s2_p], m_out, expected_domains=doms_2)
        max_merge_diff = max(
            abs(p1_single2['summary'][k] - p1_merged2['summary'][k])
            for k in p1_single2['summary']
        )
        # Negative tests: (a) mismatched n_episodes rejected; (b) output path outside RES_S65I_FIX rejected;
        # (c) both shards missing mandatory key (None==None) rejected; (d) N/A ECC telemetry fails closed!
        bad_s2_p = tmp_ctrl_dir / 'bad_budget_s2.json'
        bad_payload = json.loads(s2_p.read_text(encoding='utf-8'))
        bad_payload['protocol']['n_episodes'] = 50
        dump_strict_json_atomic_s65i(bad_s2_p, bad_payload)
        miss_s1_p = tmp_ctrl_dir / 'miss_key_s1.json'
        miss_s2_p = tmp_ctrl_dir / 'miss_key_s2.json'
        mp1 = json.loads(s1_p.read_text(encoding='utf-8'))
        mp2 = json.loads(s2_p.read_text(encoding='utf-8'))
        mp1['protocol'].pop('kl_lambda', None)
        mp2['protocol'].pop('kl_lambda', None)
        dump_strict_json_atomic_s65i(miss_s1_p, mp1)
        dump_strict_json_atomic_s65i(miss_s2_p, mp2)
        neg_rejected = 0
        for fn in (
            lambda: merge_control_shards_s65i([s1_p, bad_s2_p], tmp_ctrl_dir / 'should_fail1.json', expected_domains=doms_2),
            lambda: merge_control_shards_s65i([s1_p, s2_p], Path('/tmp/outside_isolation.json'), expected_domains=doms_2),
            lambda: merge_control_shards_s65i([miss_s1_p, miss_s2_p], tmp_ctrl_dir / 'should_fail3.json', expected_domains=doms_2),
        ):
            try:
                fn()
            except ValueError:
                neg_rejected += 1

        # Verify P3 shard merge validates on-disk shared checkpoint SHA-256 + GPU 5 live & mocked N/A fail-closed!
        p3_s1 = eval_p3_aligned_s65i(
            'lewm_shared_fixed', seed=seed, n_eval=1, num_samples=32, num_elites=8, n_iters=2,
            domains=['fetch_push'], shard_tag='p3eq_s1', out_dir=tmp_ctrl_dir, device=device,
        )
        p3_s2 = eval_p3_aligned_s65i(
            'lewm_shared_fixed', seed=seed, n_eval=1, num_samples=32, num_elites=8, n_iters=2,
            domains=['fetch_slide'], shard_tag='p3eq_s2', out_dir=tmp_ctrl_dir, device=device,
        )
        p3_s1_p = next(tmp_ctrl_dir.glob('p3_aligned_lewm_shared_fixed_p3eq_s1_*.json'))
        p3_s2_p = next(tmp_ctrl_dir.glob('p3_aligned_lewm_shared_fixed_p3eq_s2_*.json'))
        merge_control_shards_s65i([p3_s1_p, p3_s2_p], tmp_ctrl_dir / 'merged_p3_eq2.json', expected_domains=doms_2)

        from unittest.mock import patch as _mock_patch
        gpu5_live = query_gpu_ecc_snapshot_s65i(5)
        fake_na = f'5, {GPU5_UUID}, NVIDIA L40S, 1000, 45000, 46068, 10, 50, Enabled, N/A, N/A, 1, 4, 0, 1, No, No'
        na_rejected = False
        with _mock_patch.object(subprocess, 'check_output', return_value=fake_na):
            try:
                query_gpu_ecc_snapshot_s65i(5)
            except RuntimeError:
                na_rejected = True

        if not (max_merge_diff < 1e-12 and neg_rejected == 3 and na_rejected):
            raise RuntimeError(f'Shard merge / ECC guard failed: diff={max_merge_diff}, neg={neg_rejected}, na={na_rejected}')
        report['shard_merge_equivalence'] = dict(
            max_summary_diff=max_merge_diff,
            p3_disk_sha_merge_verified=True,
            negative_guards_rejected=neg_rejected,
            gpu5_live_ecc_checked=dict(
                ecc_uncorr_volatile=gpu5_live['ecc_uncorr_volatile'],
                ecc_uncorr_aggregate=gpu5_live['ecc_uncorr_aggregate'],
                remapped_rows_pending=gpu5_live['remapped_rows_pending'],
            ),
            gpu5_na_fail_closed_rejected=na_rejected,
            passed=True,
        )
    finally:
        if SELFTEST_TMP_S65I.exists():
            shutil.rmtree(SELFTEST_TMP_S65I)

    report['ecc_end'] = query_gpu_ecc_snapshot_s65i(phys_gpu) if phys_gpu is not None else None
    report['provenance'] = dict(
        eval_module=str(Path(__file__).resolve()),
        eval_module_sha256=_file_sha256(Path(__file__)),
        fix_module_sha256=_file_sha256(ROOT / 'whatif/stage65i_audit_ctrl/aligned_baselines_fix_s65i.py'),
        verified_at=_now_sg_str(),
    )
    report['all_passed'] = True

    out_p = RES_S65I_FIX / 'verify_eval_aligned_baselines_s65i.json'
    dump_strict_json_atomic_s65i(out_p, report)
    print(f'[VERIFY-EVAL-S65I ALL PASSED (POST-CODEX-V2)] -> {out_p}', flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description='Stage 65i Isolated Baseline Alignment Evaluation Suite')
    sub = ap.add_subparsers(dest='cmd', required=True)

    pv = sub.add_parser('verify_eval')
    pv.add_argument('--seed', type=int, default=6501)
    pv.add_argument('--device', type=str, default='cuda:0')

    po = sub.add_parser('offline')
    po.add_argument('--variants', nargs='*', default=None)
    po.add_argument('--seed', type=int, default=6501)
    po.add_argument('--device', type=str, default='cuda:0')

    p1 = sub.add_parser('p1')
    p1.add_argument('--variant', type=str, required=True, choices=list(FIVE_ARMS_S65I))
    p1.add_argument('--seed', type=int, default=6501)
    p1.add_argument('--n-episodes', type=int, default=50)
    p1.add_argument('--domains', nargs='*', default=None)
    p1.add_argument('--shard-tag', type=str, default='full')
    p1.add_argument('--device', type=str, default='cuda:0')

    p2 = sub.add_parser('p2')
    p2.add_argument('--variant', type=str, required=True, choices=list(FIVE_ARMS_S65I))
    p2.add_argument('--cf-mode', type=str, default='prospective', choices=['prospective', 'eq6_hindsight'])
    p2.add_argument('--seed', type=int, default=6501)
    p2.add_argument('--n-events', type=int, default=48)
    p2.add_argument('--domains', nargs='*', default=None)
    p2.add_argument('--shard-tag', type=str, default='full')
    p2.add_argument('--device', type=str, default='cuda:0')

    p3 = sub.add_parser('p3')
    p3.add_argument('--variant', type=str, required=True, choices=list(FIVE_ARMS_S65I))
    p3.add_argument('--seed', type=int, default=6501)
    p3.add_argument('--n-eval', type=int, default=32)
    p3.add_argument('--domains', nargs='*', default=None)
    p3.add_argument('--shard-tag', type=str, default='full')
    p3.add_argument('--device', type=str, default='cuda:0')

    pm = sub.add_parser('merge_control')
    pm.add_argument('--shards', nargs='+', required=True)
    pm.add_argument('--out', type=str, required=True)

    args = ap.parse_args()
    if args.cmd == 'verify_eval':
        verify_eval_s65i(seed=args.seed, device=args.device)
    elif args.cmd == 'offline':
        eval_unified_offline_s65i(variants=args.variants, seed=args.seed, device=args.device)
    elif args.cmd == 'p1':
        eval_p1_aligned_s65i(
            variant=args.variant, seed=args.seed, n_episodes=args.n_episodes,
            domains=args.domains, shard_tag=args.shard_tag, device=args.device,
        )
    elif args.cmd == 'p2':
        eval_p2_aligned_s65i(
            variant=args.variant, cf_mode=args.cf_mode, seed=args.seed, n_events=args.n_events,
            domains=args.domains, shard_tag=args.shard_tag, device=args.device,
        )
    elif args.cmd == 'p3':
        eval_p3_aligned_s65i(
            variant=args.variant, seed=args.seed, n_eval=args.n_eval,
            domains=args.domains, shard_tag=args.shard_tag, device=args.device,
        )
    elif args.cmd == 'merge_control':
        merge_control_shards_s65i([Path(p) for p in args.shards], Path(args.out))


if __name__ == '__main__':
    main()
