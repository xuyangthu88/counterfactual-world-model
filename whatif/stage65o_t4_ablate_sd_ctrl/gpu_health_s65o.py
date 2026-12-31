"""Stage 65o Live All-GPU ECC & CUDA Health Policy (`gpu_health_s65o.py`).

Implements the user's 2026-12-31 GPU policy override cleanly in Stage 65o without modifying `gpu_health_s65l.py`:
  - NO static historical ban on GPU 8 (`FORBIDDEN_GPUS_S65O = set()`). Every physical GPU `{0..N-1}` is evaluated
    purely by live runtime hardware ECC health (`ecc_uncorr_volatile == 0`, `remapped_rows_pending == 'No'`,
    `remapped_rows_failure == 'No'`) and live CUDA functionality.
  - Any GPU exhibiting live ECC faults (currently GPUs 2, 5, 8 have `ecc_uncorr_volatile > 0` and
    `remapped_rows_pending == 'Yes'`) is strictly skipped with full UUID & ECC reason recorded; NEVER forced to run!
  - Never kills or disturbs other users' or other projects' processes.
  - Strict integer / Yes-No parsing; persists full anomaly JSON BEFORE raising `RuntimeError` on any ECC/telemetry fault.
"""
import json
import os
import subprocess
import time
from pathlib import Path
from typing import List, Optional

FORBIDDEN_GPUS_S65O = set()  # 2026-12-31 user policy: NO static GPU ban; live ECC/CUDA health decides!


def _strict_nonneg_int(s: str, field_name: str) -> int:
    val_s = str(s).strip()
    if not val_s.isdigit():
        raise ValueError(f'Unparseable GPU telemetry integer for {field_name}: {s!r}')
    return int(val_s)


def _strict_yes_no(s: str, field_name: str) -> str:
    val_s = str(s).strip()
    if val_s not in ('Yes', 'No'):
        raise ValueError(f'Unparseable GPU telemetry flag for {field_name}: {s!r}')
    return val_s


def query_all_gpus_s65o() -> List[dict]:
    """Query live status, UUID, VRAM, utilization, and STRICT ECC/remapped-row telemetry for ALL GPUs."""
    out = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index,name,uuid,memory.used,memory.free,memory.total,utilization.gpu,'
            'ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,'
            'ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,'
            'remapped_rows.correctable,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure',
            '--format=csv,noheader,nounits',
        ],
        text=True,
    )
    rows = []
    ts = time.strftime('%Y-%m-%d %H:%M:%S +08')
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        p = [x.strip() for x in line.split(',')]
        if len(p) != 15:
            raise ValueError(f'Unexpected nvidia-smi column count ({len(p)} != 15): {line!r}')
        idx = _strict_nonneg_int(p[0], 'index')
        ecc_cv = _strict_nonneg_int(p[7], 'ecc_corr_volatile')
        ecc_uv = _strict_nonneg_int(p[8], 'ecc_uncorr_volatile')
        ecc_ca = _strict_nonneg_int(p[9], 'ecc_corr_aggregate')
        ecc_ua = _strict_nonneg_int(p[10], 'ecc_uncorr_aggregate')
        rm_c = _strict_nonneg_int(p[11], 'remapped_rows_correctable')
        rm_u = _strict_nonneg_int(p[12], 'remapped_rows_uncorrectable')
        rm_pend = _strict_yes_no(p[13], 'remapped_rows_pending')
        rm_fail = _strict_yes_no(p[14], 'remapped_rows_failure')
        user_forbidden = idx in FORBIDDEN_GPUS_S65O
        ecc_healthy = (ecc_uv == 0 and rm_pend == 'No' and rm_fail == 'No')
        reason = None
        if user_forbidden:
            reason = f'user_forbidden_gpu{idx}'
        elif not ecc_healthy:
            reason = f'live_ecc_fault(volatile_uncorr={ecc_uv},pending={rm_pend},failure={rm_fail})'
        rows.append(dict(
            timestamp=ts,
            index=idx,
            name=p[1],
            uuid=p[2],
            mem_used_mib=_strict_nonneg_int(p[3], 'memory.used'),
            mem_free_mib=_strict_nonneg_int(p[4], 'memory.free'),
            mem_total_mib=_strict_nonneg_int(p[5], 'memory.total'),
            util_pct=_strict_nonneg_int(p[6], 'utilization.gpu'),
            ecc_corr_volatile=ecc_cv,
            ecc_uncorr_volatile=ecc_uv,
            ecc_corr_aggregate=ecc_ca,
            ecc_uncorr_aggregate=ecc_ua,
            remapped_rows_correctable=rm_c,
            remapped_rows_uncorrectable=rm_u,
            remapped_rows_pending=rm_pend,
            remapped_rows_failure=rm_fail,
            user_forbidden=user_forbidden,
            ecc_healthy=ecc_healthy,
            usable=(not user_forbidden) and ecc_healthy,
            skip_reason=reason,
        ))
    return rows


def get_actual_cuda_device_uuid_s65o(device) -> str:
    import torch
    dev = torch.device(device)
    if dev.type != 'cuda':
        raise ValueError(f'Expected CUDA device, got {dev}')
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    raw_u = str(props.uuid)
    return raw_u if raw_u.startswith('GPU-') else f'GPU-{raw_u}'


def _persist_anomaly_trace(anomaly_save_path: Optional[Path], payload: dict):
    if anomaly_save_path is None:
        return
    p = Path(anomaly_save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f'{p.name}.pid{os.getpid()}.tmp')
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp_p, p)


def resolve_and_assert_cuda_gpu_s65o(
    device,
    gpu_uuid: Optional[str] = None,
    event: str = 'start',
    step: Optional[int] = None,
    ecc_trace: Optional[List[dict]] = None,
    anomaly_save_path: Optional[Path] = None,
    context: str = '',
) -> Optional[dict]:
    """Bind actual PyTorch CUDA device UUID, verify match with requested `gpu_uuid`, assert live ECC-healthy
    (no static GPU-index ban), append to `ecc_trace`, and persist anomaly JSON BEFORE raising on any fault."""
    import torch
    dev = torch.device(device)
    if dev.type != 'cuda':
        return None

    actual_uuid = None
    try:
        actual_uuid = get_actual_cuda_device_uuid_s65o(dev)
        all_g = query_all_gpus_s65o()
        by_uuid = {g['uuid']: g for g in all_g}
        by_idx = {str(g['index']): g for g in all_g}

        if gpu_uuid is not None and str(gpu_uuid).strip():
            req = str(gpu_uuid).strip()
            req_info = by_uuid.get(req) or by_idx.get(req)
            req_uuid = req_info['uuid'] if req_info is not None else req
            if actual_uuid != req_uuid:
                raise RuntimeError(
                    f'CUDA device UUID mismatch ({context}): actual={actual_uuid} vs requested={req} ({req_uuid})'
                )

        info = by_uuid.get(actual_uuid)
        if info is None:
            raise RuntimeError(
                f'Failed to resolve nvidia-smi ECC telemetry for actual CUDA GPU {actual_uuid} ({context})'
            )

        rec = dict(event=event, **info)
        if step is not None:
            rec['step'] = int(step)
        if ecc_trace is not None:
            ecc_trace.append(rec)

        if not info['usable']:
            raise RuntimeError(
                f'Live ECC/health check failed ({context}) on GPU {info["index"]} ({info["uuid"]}): {info["skip_reason"]}'
            )
        return rec
    except Exception as exc:
        err_rec = dict(
            event=event,
            step=(int(step) if step is not None else None),
            context=context,
            actual_cuda_uuid=actual_uuid,
            requested_gpu_ref=gpu_uuid,
            error_type=type(exc).__name__,
            error_message=str(exc),
            timestamp=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        )
        if ecc_trace is not None and (not ecc_trace or ecc_trace[-1].get('error_message') != str(exc)):
            ecc_trace.append(err_rec)
        _persist_anomaly_trace(
            anomaly_save_path,
            dict(
                aborted_due_to_ecc=True,
                context=context,
                failed_record=err_rec,
                ecc_trace=(list(ecc_trace) if ecc_trace is not None else [err_rec]),
            ),
        )
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f'GPU ECC telemetry/verification error ({context}): {exc}') from exc


def ecc_trace_valid_s65o(trace, expected_final_uuid: Optional[str] = None) -> bool:
    """Validate complete segment-ordered ECC trace (live ECC healthy, zero static GPU-8 ban!)."""
    if not isinstance(trace, list) or len(trace) < 2:
        return False
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        return False
    if not isinstance(trace[-1], dict) or trace[-1].get('event') != 'end':
        return False
    cur_seg = None
    segments = []
    for e in trace:
        if not isinstance(e, dict):
            return False
        ev = e.get('event')
        if ev not in ('start', 'checkpoint', 'end'):
            return False
        uid = e.get('uuid')
        if not isinstance(uid, str) or not uid.startswith('GPU-') or len(uid) < 12:
            return False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return False
        if int(e['ecc_uncorr_volatile']) != 0:
            return False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            return False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            return False
        if ev == 'start':
            cur_seg = [e]
            segments.append(cur_seg)
        else:
            if cur_seg is None or cur_seg[-1].get('event') == 'end':
                return False
            if e['uuid'] != cur_seg[0]['uuid'] or int(e['index']) != int(cur_seg[0]['index']):
                return False
            cur_seg.append(e)
    if not segments or len(segments[-1]) < 2 or segments[-1][-1]['event'] != 'end':
        return False
    if expected_final_uuid is not None and segments[-1][-1]['uuid'] != str(expected_final_uuid):
        return False
    return True
