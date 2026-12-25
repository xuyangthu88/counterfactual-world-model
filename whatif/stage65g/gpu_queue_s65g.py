"""Stage 65g Polite GPU-Coordinated Detached Background Queue (`gpu_queue_s65g.py`).

Coordination & Safety Guarantees:
  1. Strictly restricts to user-authorized GPUs `{0, 5, 6}` (GPUs `2, 4, 8` permanently excluded;
     user directive on 2026-12-25 explicitly authorized GPU 5 while keeping 2/4/8 permanently blocked,
     with runtime ECC telemetry logged for traceability).
  2. Strict priority to existing `agy_b1_acmpc_1798012391` (`stage65f`) workers: before launching on GPU `g`,
     inspects all compute PIDs on GPU `g` via `nvidia-smi` + `/proc/<pid>/cmdline`; if ANY `whatif`/`stage65*`
     process is running on GPU `g`, that GPU is strictly yielded (zero concurrent same-card contention!).
  3. Enforces minimum free VRAM threshold (`min_free_mib`) AND per-GPU Stage 65g lock.
  4. Enforces hard dependency gates (NO future Claude dependency; AGY functional self-verification retained):
       - Part 1 control jobs (`part1_*`) require verified functional self-verification (`results/stage65g/part1_latent_verify_s65g.json`
         invariants passing + verified empirical smoke artifacts / `results/stage65g/part1_functional_gate.json`).
         Completed historical Claude audit `results/stage65g/claude_part1_gate.json` is preserved read-only as an archival
         record and is NOT required for future runs.
       - Part 2 5x-data jobs (`part2_5x_*` / `part2_oldphys_*`) require `results/stage65g/dataset_5x_manifest_s65g.json`
         with verified exact total `n_roots == 327,680` (40,960/domain x 8 domains; 1M training permanently disabled!).
  5. Runs detached (`--daemon`), logs every job to `results/stage65g/logs/`, and updates public progress JSON/MD!
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65g.collect_physrand_1m_s65g import (
    SHARDS_PER_DOM_S65G,
    TRAIN_5X_PER_DOM_S65G,
    TRAIN_5X_TOTAL_S65G,
)

RES_S65G = ROOT / 'results/stage65g'
RUNROOT = Path('/home/kailais/whatif_review_20261124')
PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'

HEALTHY_GPU_UUIDS = {
    0: 'GPU-6df20086-cca1-dced-616d-455161fbe4f3',
    5: 'GPU-7f3d7620-e87d-6784-603e-20fef856e737',
    6: 'GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0',
}
BLOCKED_GPUS = (2, 4, 8)
CONFLICT_TOKENS = (
    'whatif.stage65', 'whatif/stage65', 'b1_ablations_s65f', 'ac_mpc_eval_s65f',
    'canonical_baselines_s65e', 'eval_expB', 'unified_contact_eval', 'train_scale_phys_s65g',
    'latent_subgoal_s65g', 'eval_scale_phys_s65g', 'combo_b1_s65h', 'combo2_b1_s65j',
    'aligned_baselines_fix_s65i', 'eval_ctrl_ablations_s65i',
)


def _read_cmdline(pid: int) -> str:
    try:
        raw = Path(f'/proc/{int(pid)}/cmdline').read_bytes()
        return raw.replace(b'\x00', b' ').decode('utf-8', errors='ignore')
    except Exception:
        return ''


def probe_healthy_gpus_s65g() -> dict:
    """Return live status of user-authorized GPUs `{0, 5, 6}` including volatile & aggregate ECC telemetry and conflicting `whatif` workers."""
    gpu_info = {}
    out = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu,'
            'ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,'
            'ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,'
            'remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure',
            '--format=csv,noheader,nounits',
        ],
        text=True,
    )
    uuid_to_idx = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        idx = int(parts[0])
        if idx not in HEALTHY_GPU_UUIDS:
            continue
        uuid = parts[1]
        def _safe_int(pos: int) -> int:
            try:
                return int(parts[pos]) if len(parts) > pos else 0
            except ValueError:
                return 0
        ecc_corr_vol = _safe_int(5)
        ecc_uncorr_vol = _safe_int(6)
        ecc_corr_agg = _safe_int(7)
        ecc_uncorr_agg = _safe_int(8)
        remap_uncorr = _safe_int(9)
        remap_pending = parts[10] if len(parts) > 10 else 'No'
        remap_failure = parts[11] if len(parts) > 11 else 'No'
        uuid_to_idx[uuid] = idx
        gpu_info[idx] = dict(
            index=idx, uuid=uuid, mem_used_mib=int(parts[2]), mem_free_mib=int(parts[3]),
            util_pct=int(parts[4]),
            ecc_corr_volatile=ecc_corr_vol,
            ecc_uncorr_volatile=ecc_uncorr_vol,
            ecc_corr_aggregate=ecc_corr_agg,
            ecc_uncorr_aggregate=ecc_uncorr_agg,
            remapped_rows_uncorrectable=remap_uncorr,
            remapped_rows_pending=remap_pending,
            remapped_rows_failure=remap_failure,
            ecc_healthy=(ecc_uncorr_vol == 0 and remap_pending != 'Yes' and remap_failure != 'Yes'),
            whatif_pids=[], all_pids=[],
        )

    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        text=True,
    )
    for line in apps.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(',')]
        uuid, pid = parts[0], int(parts[1])
        if uuid not in uuid_to_idx:
            continue
        idx = uuid_to_idx[uuid]
        cmd = _read_cmdline(pid)
        gpu_info[idx]['all_pids'].append(pid)
        if any(tok in cmd for tok in CONFLICT_TOKENS):
            gpu_info[idx]['whatif_pids'].append(dict(pid=pid, cmd=cmd[:160]))
    return gpu_info


def default_job_specs_s65g(seed: int = 6501) -> list:
    """Ordered single-seed 6501 Stage 65g GPU experiment queue (GPU-essential Part 2 5x training first; Part 1 paired P1)."""
    jobs = [
        # ---- Part 2: Baseline Eval + Controlled Factorial 5x Scaling & Physics-Randomization Training ----
        dict(
            id='P2_eval_b1_canon_baseline', group='part2_eval', requires_gate='eval_splits', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.eval_scale_phys_s65g',
                 '--arms', 'b1_canon', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'part2_scale_phys_eval_s{seed}.json'),
        ),
        dict(
            id='P2_train_b1_nodom_oldphys_5k', group='part2_train', arm_name='b1_nodom_oldphys_5k', requires_gate='data_5x', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_nodom_oldphys_5k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_nodom_oldphys_5k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_nodom_5xphys_5k', group='part2_train', arm_name='b1_nodom_5xphys_5k', requires_gate='data_5x', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_nodom_5xphys_5k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_nodom_5xphys_5k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_nodom_5xphys_20k', group='part2_train', arm_name='b1_nodom_5xphys_20k', requires_gate='data_5x', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_nodom_5xphys_20k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_nodom_5xphys_20k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_nodom_oldfixed_20k', group='part2_train', arm_name='b1_nodom_oldfixed_20k', requires_gate='eval_splits', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_nodom_oldfixed_20k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_nodom_oldfixed_20k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_oldphys_5k', group='part2_train', arm_name='b1_oldphys_5k', requires_gate='data_5x', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_oldphys_5k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_oldphys_5k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_5xphys_5k', group='part2_train', arm_name='b1_5xphys_5k', requires_gate='data_5x', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_5xphys_5k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_5xphys_5k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_5xphys_20k', group='part2_train', arm_name='b1_5xphys_20k', requires_gate='data_5x', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_5xphys_20k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_5xphys_20k_s{seed}.pt'),
        ),
        dict(
            id='P2_train_b1_oldfixed_20k', group='part2_train', arm_name='b1_oldfixed_20k', requires_gate='eval_splits', min_free_mib=6000,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.train_scale_phys_s65g',
                 '--arm', 'b1_oldfixed_20k', '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / 'checkpoints' / f'wm_s65g_b1_oldfixed_20k_s{seed}.pt'),
        ),
        dict(
            id='P2_eval_all_trained_arms', group='part2_eval_final', requires_gate='all_p2_train_done', min_free_mib=2500,
            skip_if_artifact_exists=False,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.eval_scale_phys_s65g',
                 '--seed', str(seed), '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'part2_scale_phys_eval_s{seed}.json'),
        ),
        # ---- Part 1: Paired Physical vs Terminal Latent Distance on P1 (50 eps x 8 domains; auto-completes when CPU finishes!) ----
        dict(
            id='P1_b1_phys_term', group='part1', cpu_key='b1_canon:phys_term', requires_gate='part1_verified', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'b1_canon', '--score-mode', 'phys_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_b1_canon_phys_term_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_b1_crl_latent_term', group='part1', cpu_key='b1_canon:crl_latent_term', requires_gate='part1_verified_and_encoders', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'b1_canon', '--score-mode', 'crl_latent_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_b1_canon_crl_latent_term_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_b1_crl_latent_valw', group='part1', cpu_key='b1_canon:crl_latent_valw', requires_gate='part1_verified_and_encoders', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'b1_canon', '--score-mode', 'crl_latent_valw', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_b1_canon_crl_latent_valw_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_b1_metric_latent_term', group='part1', cpu_key='b1_canon:metric_latent_term', requires_gate='part1_verified_and_encoders', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'b1_canon', '--score-mode', 'metric_latent_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_b1_canon_metric_latent_term_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_b1_phys_s65f', group='part1', cpu_key='b1_canon:phys_s65f', requires_gate='part1_verified', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'b1_canon', '--score-mode', 'phys_s65f', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_b1_canon_phys_s65f_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_forkjepa_phys_term', group='part1', cpu_key='fork_jepa_canon:phys_term', requires_gate='part1_verified', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'fork_jepa_canon', '--score-mode', 'phys_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_fork_jepa_canon_phys_term_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_forkjepa_native_latent', group='part1', cpu_key='fork_jepa_canon:native_latent_term', requires_gate='part1_verified', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'fork_jepa_canon', '--score-mode', 'native_latent_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_fork_jepa_canon_native_latent_term_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_lewm_phys_term', group='part1', cpu_key='lewm_canon:phys_term', requires_gate='part1_verified', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'lewm_canon', '--score-mode', 'phys_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_lewm_canon_phys_term_paired_ep50_s{seed}.json'),
        ),
        dict(
            id='P1_lewm_native_latent', group='part1', cpu_key='lewm_canon:native_latent_term', requires_gate='part1_verified', min_free_mib=2500,
            cmd=[PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
                 '--model', 'lewm_canon', '--score-mode', 'native_latent_term', '--seed', str(seed), '--n-episodes', '50', '--device', 'cuda:0'],
            expected_artifact=str(RES_S65G / f'p1_s65g_lewm_canon_native_latent_term_paired_ep50_s{seed}.json'),
        ),
    ]
    return jobs


def _is_cpu_part1_running(cpu_key: str) -> bool:
    if not cpu_key:
        return False
    try:
        out = subprocess.check_output(['ps', '-eo', 'args'], text=True)
        for ln in out.splitlines():
            if 'run_p1_cpu_parallel_s65g' in ln and cpu_key in ln:
                return True
    except Exception:
        pass
    return False


def verify_part1_functional_gate_s65g(res_dir: Path = RES_S65G, root_dir: Path = ROOT) -> tuple[bool, dict]:
    """Verify Part 1 functional correctness, split/interface invariants, & empirical smoke WITHOUT requiring Claude."""
    details = dict(
        verify_json_ok=False,
        smoke_ok=False,
        no_claude_dependency=True,
        failures=[],
    )
    vp = res_dir / 'part1_latent_verify_s65g.json'
    if not vp.exists():
        details['failures'].append(f'missing:{vp}')
        return False, details
    try:
        rep = json.loads(vp.read_text(encoding='utf-8'))
        if rep.get('physical_tol_identical') is not True:
            details['failures'].append('physical_tol_identical!=True')
        ha = rep.get('horizon_sampler_audit', {})
        if not all(float(ha.get(f'dt{h}', 0.0)) > 0.17 for h in range(1, 6)):
            details['failures'].append('horizon_sampler_audit_failed')
        iz = rep.get('identity_zero_err', {})
        for d in OFFICIAL_DOMAINS_S54:
            rec = iz.get(d, {})
            if float(rec.get('self_raw', 1.0)) != 0.0 or float(rec.get('self_valw', 1.0)) != 0.0 or not (float(rec.get('diff_mean', 0.0)) > 0.0):
                details['failures'].append(f'identity_zero_err:{d}')
        vs = rep.get('val_episode_split_audit', {})
        for d in OFFICIAL_DOMAINS_S54:
            rec = vs.get(d, {})
            if int(rec.get('ep_overlap', -1)) != 0 or int(rec.get('n_fit_roots', 0)) <= 0 or int(rec.get('n_eval_roots', 0)) <= 0:
                details['failures'].append(f'val_episode_split_audit:{d}')
        b1p = rep.get('b1_obj_xy_blindness_proof', {})
        if float(b1p.get('obj_xy_shift_con_enc_diff', 1.0)) != 0.0 or not (float(b1p.get('ee_xy_shift_con_enc_diff', 0.0)) > 1e-3):
            details['failures'].append('b1_obj_xy_blindness_proof_failed')
        jb = rep.get('jepa_noncircular_bypass_all8', {})
        jc = rep.get('jepa_val_local_calibration_all8', {})
        for jm in ('fork_jepa_canon', 'lewm_canon'):
            for d in OFFICIAL_DOMAINS_S54:
                b_rec = jb.get(jm, {}).get(d, {})
                if float(b_rec.get('full_111', 1.0)) != 0.0 or float(b_rec.get('part_011', 1.0)) != 0.0:
                    details['failures'].append(f'jepa_bypass:{jm}:{d}')
                c_rec = jc.get(jm, {}).get(d, {})
                if not (float(c_rec.get('kl_parity_scale', 0.0)) > 0.0):
                    details['failures'].append(f'jepa_cal:{jm}:{d}')
        details['verify_json_ok'] = len(details['failures']) == 0
    except Exception as e:
        details['failures'].append(f'verify_json_error:{e!r}')
        return False, details

    # Check empirical smoke verification via functional gate JSON or existing verified smoke artifacts (never requiring Claude!)
    smoke_candidates = []
    fgp = res_dir / 'part1_functional_gate.json'
    if fgp.exists():
        try:
            fg = json.loads(fgp.read_text(encoding='utf-8'))
            if fg.get('functional_verified') is True and fg.get('smoke_verified') is True:
                for sp in fg.get('smoke_artifacts', []):
                    p = Path(sp) if Path(sp).is_absolute() else (root_dir / sp)
                    smoke_candidates.append(p)
            else:
                details['failures'].append('part1_functional_gate_not_verified')
        except Exception as e:
            details['failures'].append(f'functional_gate_error:{e!r}')
    if not smoke_candidates:
        smoke_candidates = sorted(res_dir.glob('p1_s65g_*smoke*.json'))

    valid_smoke = 0
    for sp in smoke_candidates:
        if not sp.exists():
            continue
        try:
            sd = json.loads(sp.read_text(encoding='utf-8'))
            if isinstance(sd.get('summary'), dict) and isinstance(sd.get('per_domain'), dict) and len(sd['per_domain']) >= 2:
                valid_smoke += 1
        except Exception:
            continue
    details['valid_smoke_count'] = valid_smoke
    details['smoke_ok'] = valid_smoke >= 1
    if not details['smoke_ok']:
        details['failures'].append('missing_valid_smoke_artifact')
    return bool(details['verify_json_ok'] and details['smoke_ok']), details


def _gate_satisfied(gate: str, state: dict) -> bool:
    if gate is None:
        return True
    if gate in ('part1_verified', 'claude_part1'):
        ok, _ = verify_part1_functional_gate_s65g(RES_S65G, ROOT)
        return ok
    if gate in ('part1_verified_and_encoders', 'claude_part1_and_encoders'):
        if not _gate_satisfied('part1_verified', state):
            return False
        seed = int(state.get('seed', 6501))
        return (
            (RES_S65G / f'subgoal_latent_crl_d64_h192_st1500_bs256_lr2em03_s{seed}.pt').exists()
            and (RES_S65G / f'subgoal_latent_metric_d64_h192_st1500_bs256_lr2em03_s{seed}.pt').exists()
        )
    if gate == 'eval_splits':
        return (ROOT / 'data/stage65g/eval_splits/cw_stacking2_test_phys_ood.pt').exists()
    if gate == 'data_5x':
        mp = RES_S65G / 'dataset_5x_manifest_s65g.json'
        if not mp.exists():
            return False
        try:
            man = json.loads(mp.read_text(encoding='utf-8'))
            if int(man.get('totals', {}).get('n_roots', -1)) != int(TRAIN_5X_TOTAL_S65G):
                return False
            doms = man.get('domains', {})
            return all(
                int(doms.get(d, {}).get('domain_train_dedup', {}).get('n_roots', -1)) == int(TRAIN_5X_PER_DOM_S65G)
                and len(doms.get(d, {}).get('train_shards', [])) == int(SHARDS_PER_DOM_S65G)
                for d in OFFICIAL_DOMAINS_S54
            )
        except Exception:
            return False
    if gate == 'all_p2_train_done':
        return all(j['status'] == 'completed' for j in state['jobs'] if j['group'] == 'part2_train')
    return False


def run_queue_loop(seed: int = 6501, poll_sec: int = 20):
    RES_S65G.mkdir(parents=True, exist_ok=True)
    log_dir = RES_S65G / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    state_p = RES_S65G / 'queue_state_s65g.json'
    lock_p = RES_S65G / 'queue_runner.lock'
    pause_p = RES_S65G / 'queue_pause.flag'

    if lock_p.exists():
        old_pid = int(lock_p.read_text().strip() or '0')
        if old_pid > 0 and Path(f'/proc/{old_pid}').exists():
            print(f'[QUEUE-S65G] Already running under PID {old_pid}', flush=True)
            return
    lock_p.write_text(str(os.getpid()))

    specs = default_job_specs_s65g(seed=seed)
    prev_map = {}
    if state_p.exists():
        prev = json.loads(state_p.read_text(encoding='utf-8'))
        prev_map = {j['id']: j for j in prev.get('jobs', [])}

    jobs = []
    for sp in specs:
        j = dict(sp)
        old = prev_map.get(j['id'])
        if old and old.get('status') == 'completed' and Path(j['expected_artifact']).exists():
            j.update(status='completed', finished_at=old.get('finished_at'), gpu=old.get('gpu'), wall_sec=old.get('wall_sec'))
        else:
            j.update(status='pending', gpu=None, pid=None, started_at=None, finished_at=None, exit_code=None)
        jobs.append(j)

    state = dict(
        runner_pid=os.getpid(), seed=int(seed), allowed_gpus=list(HEALTHY_GPU_UUIDS.keys()),
        blocked_gpus=list(BLOCKED_GPUS),
        gpu5_user_authorized=True,
        gpu_policy_updated_at='2026-12-25',
        scale_policy='5x_total_327680_roots_40960_per_domain_x_8_domains',
        target_train_roots_total=int(TRAIN_5X_TOTAL_S65G),
        target_train_roots_per_domain=int(TRAIN_5X_PER_DOM_S65G),
        no_claude_policy=True,
        verification_policy='agy_self_verification_and_existing_codex_scope_only_no_future_claude',
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        jobs=jobs,
    )
    active_procs = {}  # gpu_idx -> (job_dict, Popen, log_fp)
    quarantined_gpus = set()

    def _save():
        state['quarantined_gpus'] = sorted(quarantined_gpus)
        state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        dump_strict_json(state_p, state)

    _save()
    print(f'[QUEUE-S65G] Started PID={os.getpid()} with {len(jobs)} jobs (healthy GPUs={list(HEALTHY_GPU_UUIDS.keys())})', flush=True)

    try:
        while True:
            # 1. Reap finished active jobs
            done_gpus = []
            for g, (j, proc, lfp) in active_procs.items():
                rc = proc.poll()
                if rc is not None:
                    lfp.close()
                    j['exit_code'] = int(rc)
                    j['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    j['wall_sec'] = float(time.monotonic() - j['_t0'])
                    j.pop('_t0', None)
                    ecc_hit = False
                    if rc != 0 and j.get('log_path') and Path(j['log_path']).exists():
                        tail_txt = Path(j['log_path']).read_text(encoding='utf-8', errors='ignore')[-4000:]
                        if 'CUDA_ERROR_ECC_UNCORRECTABLE' in tail_txt or 'cudaErrorECCUncorrectable' in tail_txt:
                            ecc_hit = True
                    if ecc_hit:
                        quarantined_gpus.add(int(g))
                        j['status'] = 'pending'
                        j['gpu'] = None
                        j['pid'] = None
                        print(f'[QUEUE-S65G] QUARANTINE GPU {g} (ECC uncorrectable); requeuing {j["id"]} as pending!', flush=True)
                    else:
                        j['status'] = 'completed' if rc == 0 else 'failed'
                        print(f'[QUEUE-S65G] {j["status"].upper()} {j["id"]} on GPU {g} rc={rc} ({j["wall_sec"]:.1f}s)', flush=True)
                    done_gpus.append(g)
            for g in done_gpus:
                j_done, _, _ = active_procs.pop(g)
                # Immediately evaluate each newly trained Part 2 arm on the same GPU so results land progressively!
                if j_done.get('group') == 'part2_train' and j_done.get('status') == 'completed' and j_done.get('arm_name'):
                    arm_n = j_done['arm_name']
                    ev_env = os.environ.copy()
                    ev_env['CUDA_VISIBLE_DEVICES'] = HEALTHY_GPU_UUIDS[g]
                    ev_env['WHATIF_PY310_PYTHON'] = PY310_BIN
                    ev_env['OMP_NUM_THREADS'] = '4'
                    ev_env['MKL_NUM_THREADS'] = '4'
                    ev_env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
                    ev_log = log_dir / f'eval_after_{arm_n}.log'
                    print(f'[QUEUE-S65G] AUTO-EVAL {arm_n} on GPU {g}', flush=True)
                    with ev_log.open('ab', buffering=0) as efp:
                        subprocess.run(
                            [PYTHON_BIN, '-u', '-m', 'whatif.stage65g.eval_scale_phys_s65g',
                             '--arms', arm_n, '--seed', str(seed), '--device', 'cuda:0'],
                            cwd=str(ROOT), env=ev_env, stdin=subprocess.DEVNULL, stdout=efp, stderr=efp,
                        )
            if done_gpus:
                _save()

            # Auto-complete jobs whose artifacts already exist (e.g., produced by CPU-parallel Part 1 runners!)
            auto_changed = False
            for j in jobs:
                if j['status'] == 'pending' and j.get('skip_if_artifact_exists', True) and Path(j['expected_artifact']).exists():
                    j['status'] = 'completed'
                    j['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    print(f'[QUEUE-S65G] AUTO-COMPLETE (artifact exists) {j["id"]}', flush=True)
                    auto_changed = True
            if auto_changed:
                _save()

            # Check termination
            remaining = [j for j in jobs if j['status'] in ('pending', 'running')]
            if not remaining:
                print('[QUEUE-S65G] All jobs finished! Exiting cleanly.', flush=True)
                _save()
                break

            if not pause_p.exists():
                gpus = probe_healthy_gpus_s65g()
                for g_idx in HEALTHY_GPU_UUIDS:
                    if g_idx in active_procs or g_idx in quarantined_gpus:
                        continue
                    gi = gpus.get(g_idx)
                    if gi is None or (not gi.get('ecc_healthy', True)):
                        if g_idx not in quarantined_gpus:
                            quarantined_gpus.add(int(g_idx))
                            print(f'[QUEUE-S65G] SKIP/QUARANTINE GPU {g_idx} (volatile uncorrected ECC={gi.get("ecc_uncorr_volatile") if gi else "?"})', flush=True)
                            _save()
                        continue
                    if len(gi['whatif_pids']) > 0:
                        continue  # Strictly yield to existing Stage 65f/65e/65g workers!
                    # Find highest-priority eligible pending job fitting free VRAM
                    cand = None
                    for j in jobs:
                        if j['status'] != 'pending':
                            continue
                        if j.get('skip_if_artifact_exists', True) and Path(j['expected_artifact']).exists():
                            j['status'] = 'completed'
                            j['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                            print(f'[QUEUE-S65G] AUTO-COMPLETE (artifact exists) {j["id"]}', flush=True)
                            _save()
                            continue
                        if not _gate_satisfied(j.get('requires_gate'), state):
                            continue
                        if _is_cpu_part1_running(j.get('cpu_key')):
                            continue
                        if gi['mem_free_mib'] < int(j.get('min_free_mib', 5000)):
                            continue
                        cand = j
                        break
                    if cand is None:
                        continue

                    launch_cmd = list(cand['cmd'])
                    # VRAM-aware identical eff_bs=128 fallback when free VRAM is 6000..9499 MiB!
                    if cand.get('group') == 'part2_train':
                        if gi['mem_free_mib'] < 9500:
                            launch_cmd.extend(['--bs-per-dom', '2', '--grad-accum', '8'])
                        else:
                            launch_cmd.extend(['--bs-per-dom', '4', '--grad-accum', '4'])

                    env = os.environ.copy()
                    env['CUDA_VISIBLE_DEVICES'] = HEALTHY_GPU_UUIDS[g_idx]
                    env['WHATIF_PY310_PYTHON'] = PY310_BIN
                    env['OMP_NUM_THREADS'] = '4'
                    env['MKL_NUM_THREADS'] = '4'
                    env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
                    log_p = log_dir / f'{cand["id"]}.log'
                    lfp = log_p.open('ab', buffering=0)
                    proc = subprocess.Popen(
                        launch_cmd, cwd=str(ROOT), env=env,
                        stdin=subprocess.DEVNULL, stdout=lfp, stderr=lfp,
                        start_new_session=True,
                    )
                    cand['status'] = 'running'
                    cand['gpu'] = int(g_idx)
                    cand['pid'] = int(proc.pid)
                    cand['launch_cmd'] = launch_cmd
                    cand['started_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    cand['log_path'] = str(log_p)
                    cand['_t0'] = time.monotonic()
                    active_procs[g_idx] = (cand, proc, lfp)
                    print(
                        f'[QUEUE-S65G] LAUNCH {cand["id"]} on GPU {g_idx} (free={gi["mem_free_mib"]}MiB, pid={proc.pid})',
                        flush=True,
                    )
                    _save()

            time.sleep(max(5, int(poll_sec)))
    finally:
        if lock_p.exists() and lock_p.read_text().strip() == str(os.getpid()):
            lock_p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['status', 'probe', 'run', 'daemon'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=20)
    args = ap.parse_args()

    if args.action == 'probe':
        print(json.dumps(probe_healthy_gpus_s65g(), indent=2))
    elif args.action == 'status':
        sp = RES_S65G / 'queue_state_s65g.json'
        print(sp.read_text() if sp.exists() else '{"status":"not_initialized"}')
    elif args.action == 'daemon':
        RES_S65G.mkdir(parents=True, exist_ok=True)
        log_p = RES_S65G / 'queue_runner_s65g.log'
        with log_p.open('ab', buffering=0) as fp:
            p = subprocess.Popen(
                [PYTHON_BIN, '-u', '-m', 'whatif.stage65g.gpu_queue_s65g', 'run',
                 '--seed', str(args.seed), '--poll-sec', str(args.poll_sec)],
                cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=fp, stderr=fp,
                start_new_session=True,
            )
        print(json.dumps({'daemon_pid': p.pid, 'log': str(log_p)}))
    else:
        run_queue_loop(seed=args.seed, poll_sec=args.poll_sec)


if __name__ == '__main__':
    main()
