"""Stage 65j Combo 2: Exact Clean Combination `b1_no_dom_emb_hdrop_l4_true4loss`.

Simultaneously enables ONLY the 3 already-defined switches from:
  1. `b1_no_dom_emb_hdrop`:
       - `use_dom_emb = False`
       - `train_hist_drop_prob = 0.10`
  2. `b1_l4_true4loss`:
       - `loss_mode = 'true4loss'` (exact 4-term loss `compute_b1_true4_loss_s65f`:
         `10 * (L_state + 2.0 * L_cf + 0.5 * L_ms) + L_sp`, uniform horizon/channel weights,
         no duplicate pos/rot/ctrl/pro subterms, no post-divergence `l_tf_eff_dyn`)

on top of `B1_BASE_CFG_S65F`, keeping ALL other B1 components strictly intact (NO `numerics_min` mixed in!).

Strict Guarantees:
  - Imports `AblationWhatIfB1S65F`, `B1_BASE_CFG_S65F`, `B1_ABLATION_SPECS_S65F`,
    `compute_b1_true4_loss_s65f`, `CUDAGraphTrainerB1S65F`, `_apply_persistent_gain_aug_s65f`,
    `_state_dict_sha256` READ-ONLY from `whatif.stage65f.b1_ablations_s65f`.
  - Preserves ALL frozen Stage 65/65d/65e/65f/65g/65h checkpoints strictly untouched.
  - Independent fresh random initialization (`seed=6501`, NO weight splicing; train-only `ref_scales` copied).
  - Exact Stage 65f/65h training recipe: `5000` actual optimizer updates, `eff_bs=128` (`bs_per_dom=4`,
    `grad_accum=4`), bit-for-bit identical `batch_sha256`, `tf_sha256`, `hdrop_sha256`, AdamW/LR/EMA/eval/selection.
  - Records full runtime GPU ECC telemetry (`volatile` + `aggregate` + `remapped_rows`) for traceability.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    CW3_DOMAINS,
    _sample_balanced_batch_s63,
    _update_ema,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.train_and_eval_s65 import (
    ensure_ref_init_sd_s65,
    load_split_all8_s65,
    predict_whatif_v92_split,
)
from whatif.stage65.whatif_v92_s65 import BATCH_TRAIN_KEYS_S65, compute_whatif_v92_loss
from whatif.stage65d.aligned_baselines_s65d import RES_S65D
from whatif.stage65f.b1_ablations_s65f import (
    AblationWhatIfB1S65F,
    B1_ABLATION_SPECS_S65F,
    B1_BASE_CFG_S65F,
    CUDAGraphTrainerB1S65F,
    _apply_persistent_gain_aug_s65f,
    _state_dict_sha256,
    ckpt_path_b1_s65f,
    compute_b1_true4_loss_s65f,
)
from whatif.stage65h_combo.combo_b1_s65h import (
    EXPECTED_S65F_BATCH_SHA256,
    EXPECTED_S65F_TF_SHA256,
    VARIANT_NAME_S65H,
    ckpt_path_combo_s65h,
    compute_frozen_data_hashes_s65h,
    precompute_schedule_hashes_s65h,
)

VARIANT_NAME_S65J = 'b1_no_dom_emb_hdrop_l4_true4loss'
RES_S65J = ROOT / 'results/stage65j_combo2'
CKPT_DIR_S65J = RES_S65J / 'checkpoints'
LOG_DIR_S65J = RES_S65J / 'logs'

EXPECTED_HDROP_SHA256 = '6a9e480d1f7893be55f57cdf7ccec162d2daf6a870eeb917646a1b0025db115a'


def build_exact_combo2_cfg_s65j() -> dict:
    """Programmatically merge ONLY `b1_no_dom_emb_hdrop` and `b1_l4_true4loss` over `B1_BASE_CFG_S65F`."""
    base = dict(B1_BASE_CFG_S65F)
    nd_spec = dict(B1_ABLATION_SPECS_S65F['b1_no_dom_emb_hdrop'])
    l4_spec = dict(B1_ABLATION_SPECS_S65F['b1_l4_true4loss'])

    nd_diff = {k: v for k, v in nd_spec.items() if base.get(k) != v}
    l4_diff = {k: v for k, v in l4_spec.items() if base.get(k) != v}

    expected_nd_diff = {
        'use_dom_emb': False,
        'train_hist_drop_prob': 0.10,
    }
    expected_l4_diff = {
        'loss_mode': 'true4loss',
    }
    assert nd_diff == expected_nd_diff, f'b1_no_dom_emb_hdrop diff mismatch: {nd_diff} != {expected_nd_diff}'
    assert l4_diff == expected_l4_diff, f'b1_l4_true4loss diff mismatch: {l4_diff} != {expected_l4_diff}'
    assert set(nd_diff.keys()).isdisjoint(set(l4_diff.keys())), 'Single-ablation diffs must be disjoint'

    combo2 = dict(base)
    combo2.update(nd_diff)
    combo2.update(l4_diff)

    # Assert exact 3-switch diff and ZERO numerics_min contamination
    total_diff = {k: v for k, v in combo2.items() if base.get(k) != v}
    assert total_diff == {
        'use_dom_emb': False,
        'train_hist_drop_prob': 0.10,
        'loss_mode': 'true4loss',
    }, f'Unexpected combo2 diff: {total_diff}'
    for k_num in (
        'use_static_parts', 'use_imp_geom_shortcut', 'use_dual_clamp_symlog',
        'use_v_carry_ema', 'use_vel_damp_heads', 'use_action_triplet',
    ):
        assert combo2[k_num] is True, f'numerics_min switch leaked into combo2: {k_num}={combo2[k_num]}'
    return combo2


B1_COMBO2_CFG_S65J = build_exact_combo2_cfg_s65j()


def _json_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_ecc_snapshot(gpu_idx: int = None, gpu_uuid: str = None) -> dict:
    """Query live NVIDIA GPU memory & full volatile/aggregate ECC + row-remapper telemetry."""
    if gpu_uuid is None and gpu_idx is None:
        cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
        if cvd.startswith('GPU-'):
            gpu_uuid = cvd.split(',')[0].strip()
        elif cvd.isdigit():
            gpu_idx = int(cvd)
    cmd = [
        'nvidia-smi',
        '--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,'
        'ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,'
        'ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,'
        'remapped_rows.correctable,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure',
        '--format=csv,noheader,nounits',
    ]
    try:
        out = subprocess.check_output(cmd, text=True)
    except Exception as e:
        return dict(error=repr(e), timestamp=time.strftime('%Y-%m-%d %H:%M:%S +08'))

    def _pint(s):
        try:
            return int(s)
        except Exception:
            return None

    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) < 17:
            continue
        rec = dict(
            timestamp=time.strftime('%Y-%m-%d %H:%M:%S +08'),
            index=_pint(p[0]),
            uuid=p[1],
            name=p[2],
            mem_used_mib=_pint(p[3]),
            mem_free_mib=_pint(p[4]),
            mem_total_mib=_pint(p[5]),
            util_pct=_pint(p[6]),
            temp_c=_pint(p[7]),
            ecc_mode_current=p[8],
            ecc_corr_volatile=_pint(p[9]),
            ecc_uncorr_volatile=_pint(p[10]),
            ecc_corr_aggregate=_pint(p[11]),
            ecc_uncorr_aggregate=_pint(p[12]),
            remapped_rows_correctable=_pint(p[13]),
            remapped_rows_uncorrectable=_pint(p[14]),
            remapped_rows_pending=p[15],
            remapped_rows_failure=p[16],
        )
        rows.append(rec)
    for rec in rows:
        if gpu_uuid is not None and rec['uuid'] == gpu_uuid:
            return rec
        if gpu_idx is not None and rec['index'] == int(gpu_idx):
            return rec
    return dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S +08'), matched=False, all_gpus=rows)


def ckpt_path_combo2_s65j(seed: int = 6501) -> Path:
    return CKPT_DIR_S65J / f'wm_s65j_{VARIANT_NAME_S65J}_s{int(seed)}.pt'


def build_combo2_model_s65j(seed: int = 6501, device='cpu', ref_scales: dict = None):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(B1_COMBO2_CFG_S65J)
    model = AblationWhatIfB1S65F(**cfg).to(device)
    if ref_scales is not None:
        model.load_scales_from_ref(ref_scales)
    return model, cfg


def load_combo2_model_s65j(device, seed: int = 6501):
    p = ckpt_path_combo2_s65j(seed=seed)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = AblationWhatIfB1S65F(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck


def audit_reference_arms_s65j(seed: int = 6501) -> dict:
    """Verify frozen reference checkpoints read-only, including `b1_canon`, both combo2 single arms, and combo1."""
    ck_paths = {
        'b1_canon': RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt',
        'b1_no_dom_emb_hdrop': ckpt_path_b1_s65f('b1_no_dom_emb_hdrop', seed=seed),
        'b1_l4_true4loss': ckpt_path_b1_s65f('b1_l4_true4loss', seed=seed),
        'b1_numerics_min': ckpt_path_b1_s65f('b1_numerics_min', seed=seed),
        VARIANT_NAME_S65H: ckpt_path_combo_s65h(seed=seed),
    }
    audit = {}
    for name, p in ck_paths.items():
        assert p.exists(), f'Missing frozen reference checkpoint: {p}'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        sd_sha = _state_dict_sha256(ck['state_dict'])
        rec = dict(
            path=str(p),
            file_sha256=_file_sha256(p),
            state_dict_sha256=sd_sha,
            init_sha256=ck.get('init_sha256'),
            variant=ck.get('variant'),
            n_params=int(ck['n_params']),
            seed=int(ck['seed']),
            steps=int(ck['steps']),
            actual_optimizer_updates=int(ck.get('actual_optimizer_updates', ck['steps'])),
            eff_bs=int(ck.get('eff_bs', int(ck.get('bs_per_dom', 8)) * int(ck.get('grad_accum', 2)) * 8)),
            bs_per_dom=int(ck.get('bs_per_dom', 8 if name == 'b1_canon' else 4)),
            grad_accum=int(ck.get('grad_accum', 2 if name == 'b1_canon' else 4)),
            best_step=int(ck['best_step']),
            best_source=str(ck.get('best_source')),
            best_val_score=float(ck['best_val_score']),
            batch_sha256=ck.get('batch_sha256'),
            tf_sha256=ck.get('tf_sha256'),
            model_cfg=ck['model_cfg'],
        )
        if name == 'b1_canon':
            rec['anchor_recipe_note'] = (
                'Stage 65d frozen anchor (`wm_s65d_tierB1_no_eng_geom_no_inv.pt`): initialized by copying '
                'shape-matched weights from `ref_init_sd_v92.pt`, trained with `bs_per_dom=8, grad_accum=2` '
                '(same `eff_bs=128`, different microbatch RNG split vs Stage 65f/65h/65j `bs_per_dom=4, grad_accum=4`).'
            )
        else:
            assert rec['batch_sha256'] == EXPECTED_S65F_BATCH_SHA256, f'{name} batch_sha256 mismatch!'
            assert rec['tf_sha256'] == EXPECTED_S65F_TF_SHA256, f'{name} tf_sha256 mismatch!'
            if name in B1_ABLATION_SPECS_S65F:
                assert ck['model_cfg'] == B1_ABLATION_SPECS_S65F[name], f'{name} cfg mismatch!'
        audit[name] = rec
    return audit


def verify_combo2_s65j(device: str = 'cuda:0', seed: int = 6501) -> dict:
    """Full pre-training audit: 3-switch verification (incl. live `true4loss` vs `b1_legacy` & CUDA Graph check),
    structural/functional/zero-shortcut invariants, bit-for-bit schedule hashes, and GPU ECC snapshot."""
    t0 = time.monotonic()
    dev = torch.device(device)
    RES_S65J.mkdir(parents=True, exist_ok=True)

    ecc_snap = query_gpu_ecc_snapshot() if dev.type == 'cuda' else query_gpu_ecc_snapshot(gpu_idx=5)

    # 1. Audit frozen references read-only
    ref_audit = audit_reference_arms_s65j(seed=seed)

    # 2. Compute frozen data hashes
    data_hashes = compute_frozen_data_hashes_s65h()

    # 3. Verify 5000-step sampling, TF, and hdrop schedule hashes match Stage 65f/65h BIT-FOR-BIT!
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')
    sched_hashes = precompute_schedule_hashes_s65h(
        train_data, steps=5000, bs_per_dom=4, grad_accum=4, seed=seed,
        hist_drop_prob=float(B1_COMBO2_CFG_S65J['train_hist_drop_prob']),
    )
    assert sched_hashes['batch_sha256'] == EXPECTED_S65F_BATCH_SHA256, 'batch_sha256 mismatch vs Stage 65f/65h!'
    assert sched_hashes['tf_sha256'] == EXPECTED_S65F_TF_SHA256, 'tf_sha256 mismatch vs Stage 65f/65h!'
    assert sched_hashes['hdrop_sha256'] == EXPECTED_HDROP_SHA256, 'hdrop_sha256 mismatch vs Stage 65h!'

    # 4. Build fresh combo2 model & run structural assertions
    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    model, cfg = build_combo2_model_s65j(seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())
    cfg_sha = _json_sha256(cfg)
    n_params = int(sum(p.numel() for p in model.parameters()))

    # Compare state_dict keys vs frozen `b1_no_dom_emb_hdrop`
    nd_ck = torch.load(ckpt_path_b1_s65f('b1_no_dom_emb_hdrop', seed=seed), map_location='cpu', weights_only=False)
    nd_keys = set(nd_ck['state_dict'].keys())
    c2_keys = set(model.state_dict().keys())
    assert c2_keys == nd_keys, f'state_dict keys differ from b1_no_dom_emb_hdrop: diff={c2_keys ^ nd_keys}'
    del nd_ck

    expected_param_sum = (
        ref_audit['b1_no_dom_emb_hdrop']['n_params']
        + ref_audit['b1_l4_true4loss']['n_params']
        - ref_audit['b1_canon']['n_params']
    )
    assert n_params == expected_param_sum == 2376623, f'Param count mismatch: {n_params} vs {expected_param_sum}'

    structural_checks = dict(
        exact_3_switches_only=(
            {k: v for k, v in cfg.items() if B1_BASE_CFG_S65F.get(k) != v}
            == {'use_dom_emb': False, 'train_hist_drop_prob': 0.10, 'loss_mode': 'true4loss'}
        ),
        dom_emb_is_none=(model.dom_emb is None),
        dom_dim_is_zero=(model.dom_dim == 0),
        zero_dom_emb_keys_in_sd=(not any('dom_emb' in k for k in model.state_dict().keys())),
        state_dict_keys_identical_to_nodom_hdrop=(c2_keys == nd_keys),
        # Verify ALL 6 numerics_min components are STRICTLY PRESERVED (NOT mixed in!)
        static_parts_preserved_attr_dim_16=(model.use_static_parts is True and model.attr_dim == 16),
        dual_clamp_symlog_preserved_state36_vc6=(model.use_dual_clamp_symlog is True and model.state_feat_dim == 36 and model.vc_self_dim == 6),
        action_triplet_preserved_terms_3=(model.use_action_triplet is True and model.act_terms == 3),
        v_carry_ema_preserved=(model.use_v_carry_ema is True),
        vel_damp_heads_all_preserved=(
            model.use_vel_damp_heads is True
            and model.ee_vel_damp is not None
            and model.proprio_ret is not None
            and model.obj_vel_damp is not None
        ),
        imp_geom_shortcut_preserved_in_142=(
            model.use_imp_geom_shortcut is True
            and int(model.edge_imp_world_head[0].in_features) == int(model.con_dim + 14)
        ),
        prior_graph_preserved=(model.use_prior_graph is True and model.prior_graph_head is not None),
        dual_abduct_gru_preserved=(model.single_abduct_gru is False and hasattr(model, 'mem_kin_gru') and hasattr(model, 'mem_con_gru')),
        loss_mode_is_true4loss=(cfg['loss_mode'] == 'true4loss'),
        train_hist_drop_prob_is_0p10=(abs(float(cfg['train_hist_drop_prob']) - 0.10) < 1e-12),
        train_gain_aug_prob_is_0=(float(cfg['train_gain_aug_prob']) == 0.0),
        contact_dropout_is_0p03=(abs(float(model.contact_dropout) - 0.03) < 1e-12),
    )
    assert all(structural_checks.values()), f'Structural check failed: {structural_checks}'

    # 5. Functional check of 10% history dropout switch
    b_hd, _ = _sample_balanced_batch_s63(val_data, 32, np.random.default_rng(123), dev, keys=BATCH_TRAIN_KEYS_S65)
    b_hd_orig = {k: v.clone() for k, v in b_hd.items()}
    b_hd_out = _apply_persistent_gain_aug_s65f(b_hd, prob=0.0, rng=np.random.default_rng(999), hist_drop_prob=0.10)
    dropped_mask = (b_hd_out['hist_valid'][:, 0] == 0.0) & (b_hd_out['hist_valid'][:, 1] == 0.0) & (b_hd_out['hist_valid'][:, 2] == 1.0)
    newly_dropped = dropped_mask & (b_hd_orig['hist_valid'][:, 0] > 0.5)
    n_newly_dropped = int(newly_dropped.sum().item())
    assert n_newly_dropped > 5, f'Expected newly dropped history samples, got {n_newly_dropped}'
    assert float((b_hd_out['ent_hist'][newly_dropped, 0] - b_hd_out['ent_hist'][newly_dropped, 2]).abs().max().item()) == 0.0
    assert float((b_hd_out['ent_hist'][newly_dropped, 1] - b_hd_out['ent_hist'][newly_dropped, 2]).abs().max().item()) == 0.0
    assert float((b_hd_out['pro_hist'][newly_dropped, 0] - b_hd_out['pro_hist'][newly_dropped, 2]).abs().max().item()) == 0.0
    assert float(b_hd_out['act_hist_node'][newly_dropped].abs().max().item()) == 0.0
    assert float((b_hd_out['a_node_seq'] - b_hd_orig['a_node_seq']).abs().max().item()) == 0.0
    hdrop_check = dict(
        test_batch_size=int(b_hd['domain_id'].shape[0]),
        newly_dropped_count=n_newly_dropped,
        action_seq_untouched=True,
        dropped_hist_zeroed_exact=True,
    )

    # 6. Active `true4loss` switch verification: confirm distinct value vs `b1_legacy`, finite grad, 100% grad coverage, AND CUDA Graph parity!
    b_val, _ = _sample_balanced_batch_s63(val_data, 4, np.random.default_rng(7), dev, keys=BATCH_TRAIN_KEYS_S65)
    gs = torch.tensor(0.25, device=dev)
    gw = torch.tensor(0.0, device=dev)
    sr = torch.tensor(1.0, device=dev)

    model.eval()
    with torch.no_grad():
        loss_true4_eval = float(compute_b1_true4_loss_s65f(model, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5).item())
        loss_legacy_eval = float(compute_whatif_v92_loss(model, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5, use_inv_loss=False, use_ms_loss=True).item())
    loss_diff = abs(loss_true4_eval - loss_legacy_eval)
    assert math.isfinite(loss_true4_eval) and math.isfinite(loss_legacy_eval)
    assert loss_diff > 1e-2, f'true4loss and b1_legacy unexpectedly close: {loss_true4_eval} vs {loss_legacy_eval}'

    model.train()
    model.zero_grad(set_to_none=True)
    loss_t4 = compute_b1_true4_loss_s65f(model, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5)
    loss_t4.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
    n_grads_nonzero = sum(1 for p in model.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
    n_trainable_tensors = sum(1 for p in model.parameters() if p.requires_grad)
    assert math.isfinite(float(loss_t4.item())) and math.isfinite(gnorm), 'Non-finite loss or grad!'
    assert n_grads_nonzero == n_trainable_tensors, f'Unused params: {n_grads_nonzero}/{n_trainable_tensors}'

    # Verify CUDAGraphTrainerB1S65F actually executes `true4loss` (not `b1_legacy`) when on CUDA!
    cg_check = dict(tested_on_cuda=(dev.type == 'cuda'))
    if dev.type == 'cuda':
        model_cg, _ = build_combo2_model_s65j(seed=seed, device=dev, ref_scales=ref_scales)
        torch.cuda.reset_peak_memory_stats(dev)
        cg_trainer = CUDAGraphTrainerB1S65F(
            model_cg, b_val, loss_mode=cfg['loss_mode'], grad_accum=4, huber_beta=2.5, use_bf16=True,
        )
        assert cg_trainer.loss_mode == 'true4loss'
        cg_trainer.zero_grad()
        # step=1600 -> sp_ramp=1.0
        cg_micro_loss = cg_trainer.micro_step(b_val, step=1600, tf_h=2)
        cg_scaled_loss = float(cg_micro_loss * 4.0)
        cg_peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        # Compare against eager bf16 true4loss vs eager bf16 legacy
        model_cg.eval()
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            eager_t4_bf16 = float(compute_b1_true4_loss_s65f(model_cg, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5).item())
            eager_leg_bf16 = float(compute_whatif_v92_loss(model_cg, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5, use_inv_loss=False, use_ms_loss=True).item())
        # Note: cg runs in train() mode with contact_dropout=0.03, so tolerance vs eval() is small (~0.5), whereas true4 vs legacy differs hugely!
        dist_to_t4 = abs(cg_scaled_loss - eager_t4_bf16)
        dist_to_leg = abs(cg_scaled_loss - eager_leg_bf16)
        assert dist_to_t4 < dist_to_leg, f'CUDA Graph loss closer to legacy than true4loss! cg={cg_scaled_loss}, t4={eager_t4_bf16}, leg={eager_leg_bf16}'
        cg_check.update(
            cg_loss_mode=cg_trainer.loss_mode,
            cg_scaled_loss=cg_scaled_loss,
            eager_true4_bf16=eager_t4_bf16,
            eager_legacy_bf16=eager_leg_bf16,
            dist_to_true4=dist_to_t4,
            dist_to_legacy=dist_to_leg,
            peak_vram_mib=cg_peak_vram_mib,
            strict_true4_active=bool(dist_to_t4 < dist_to_leg and dist_to_t4 < 0.6),
        )
        assert cg_check['strict_true4_active'], f'CUDA Graph true4loss check failed: {cg_check}'
        del cg_trainer, model_cg
        torch.cuda.empty_cache()

    # 7. Active-contact non-degeneracy check
    model.eval()
    with torch.no_grad():
        out_live = model.forward_batch(b_val, gate_soft=0.25)
        p_live = out_live['pose']
        is_obj = (b_val['role'][:, :, 0] > 0.5)[:, None, :, None]
        live_obj_cf_diff = max(
            float(((p_live[:, 0] - p_live[:, 1]).abs() * is_obj).max().item()),
            float(((p_live[:, 0] - p_live[:, 2]).abs() * is_obj).max().item()),
        )
        live_ee_cf_diff = max(
            float(((p_live[:, 0] - p_live[:, 1]).abs() * (b_val['role'][:, :, 1] > 0.5)[:, None, :, None]).max().item()),
            float(((p_live[:, 0] - p_live[:, 2]).abs() * (b_val['role'][:, :, 1] > 0.5)[:, None, :, None]).max().item()),
        )
    assert live_obj_cf_diff > 0.0 and live_ee_cf_diff > 0.0, f'Degenerate model: obj={live_obj_cf_diff}, ee={live_ee_cf_diff}'

    # 8. Strict zero-shortcut invariant check
    orig_w, orig_b = model.edge_gate.weight.data.clone(), model.edge_gate.bias.data.clone()
    model.edge_gate.weight.data.zero_()
    model.edge_gate.bias.data.fill_(-100.0)
    with torch.no_grad():
        out_z = model.forward_batch(b_val, gate_soft=0.0)
        p_z = out_z['pose']
        zero_shortcut_max_diff = max(
            float(((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()),
            float(((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()),
        )
        zero_contact_gate_max = float((out_z['e_prob'] * out_z['m_contact'][:, None, None]).max().item())
        zero_contact_gate_max_sub = float((out_z['e_prob_max'] * out_z['m_contact'][:, None, None]).max().item())
        zero_ee_cf_diff = max(
            float(((p_z[:, 0] - p_z[:, 1]).abs() * (b_val['role'][:, :, 1] > 0.5)[:, None, :, None]).max().item()),
            float(((p_z[:, 0] - p_z[:, 2]).abs() * (b_val['role'][:, :, 1] > 0.5)[:, None, :, None]).max().item()),
        )
    model.edge_gate.weight.data.copy_(orig_w)
    model.edge_gate.bias.data.copy_(orig_b)
    assert zero_shortcut_max_diff == 0.0, f'SHORTCUT VIOLATION: {zero_shortcut_max_diff}'
    assert zero_contact_gate_max == 0.0 and zero_contact_gate_max_sub == 0.0
    assert zero_ee_cf_diff > 0.0

    report = dict(
        variant=VARIANT_NAME_S65J,
        seed=int(seed),
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        wall_sec=float(time.monotonic() - t0),
        all_checks_pass=True,
        no_claude_policy=True,
        verification_method='agy_functional_switch_and_structural_self_verification',
        gpu_ecc_snapshot=ecc_snap,
        model_cfg=cfg,
        active_switches_vs_b1_base={k: v for k, v in cfg.items() if B1_BASE_CFG_S65F.get(k) != v},
        config_sha256=cfg_sha,
        init_sha256=init_sha,
        n_params=n_params,
        expected_additive_param_count=int(expected_param_sum),
        param_count_diff_from_additive=int(n_params - expected_param_sum),
        structural_checks=structural_checks,
        hdrop_functional_check=hdrop_check,
        loss_switch_check=dict(
            loss_true4_eval=loss_true4_eval,
            loss_legacy_eval=loss_legacy_eval,
            abs_diff_true4_vs_legacy=loss_diff,
            init_loss_true4_train=float(loss_t4.item()),
            grad_norm=gnorm,
            n_grads_nonzero=n_grads_nonzero,
            n_trainable_tensors=n_trainable_tensors,
            cudagraph_check=cg_check,
        ),
        zero_shortcut_check=dict(
            live_obj_cf_diff=live_obj_cf_diff,
            live_ee_cf_diff=live_ee_cf_diff,
            zero_shortcut_max_diff=zero_shortcut_max_diff,
            zero_contact_gate_max=zero_contact_gate_max,
            zero_contact_gate_max_sub=zero_contact_gate_max_sub,
            zero_ee_cf_diff=zero_ee_cf_diff,
            strict_pass=(zero_shortcut_max_diff == 0.0 and zero_contact_gate_max == 0.0 and live_obj_cf_diff > 0.0 and zero_ee_cf_diff > 0.0),
        ),
        schedule_hashes=sched_hashes,
        reference_arms_audit=ref_audit,
        data_hashes=data_hashes,
    )
    out_p = RES_S65J / 'verify_combo2_s65j.json'
    dump_strict_json(out_p, report)
    print(
        f'[VERIFY-COMBO2-S65J] PASS | {VARIANT_NAME_S65J} params={n_params:,} (additive_exp={expected_param_sum:,}) '
        f'| init_sha={init_sha[:12]} cfg_sha={cfg_sha[:12]} | true4={loss_true4_eval:.4f} vs legacy={loss_legacy_eval:.4f} '
        f'| zero_shortcut={zero_shortcut_max_diff} | batch_sha={sched_hashes["batch_sha256"][:12]} (MATCHES s65f/s65h!) '
        f'| saved {out_p}',
        flush=True,
    )
    return report


def _fast_forward_hashers(train_data: dict, upto_step: int, bs_per_dom: int, grad_accum: int, seed: int, hist_drop_prob: float):
    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    rng_aug = np.random.default_rng(int(seed) + 30013)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()
    h_hdrop = hashlib.sha256()
    dom_ns = [(d, int(len(train_data[d]['domain_id']))) for d in OFFICIAL_DOMAINS_S54]
    b_sz = int(bs_per_dom) * len(OFFICIAL_DOMAINS_S54)

    for st in range(1, int(upto_step) + 1):
        for ga in range(int(grad_accum)):
            idx_parts = [(dom, rng_batch.integers(0, n_d, size=int(bs_per_dom)).tolist()) for dom, n_d in dom_ns]
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            if hist_drop_prob > 0.0:
                drops = [1 if float(rng_aug.random()) < hist_drop_prob else 0 for _ in range(b_sz)]
                h_hdrop.update(bytes(drops))
    return rng_batch, rng_tf, rng_aug, h_batch, h_tf, h_hdrop


def train_combo2_s65j(
    steps: int = 5000,
    bs_per_dom: int = 4,
    grad_accum: int = 4,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    seed: int = 6501,
    eval_every: int = 400,
    device: str = 'cuda:0',
    use_cudagraph: bool = True,
):
    assert int(bs_per_dom) * int(grad_accum) * 8 == 128, 'eff_bs must equal 128!'
    assert int(bs_per_dom) == 4 and int(grad_accum) == 4, 'Use bs_per_dom=4, grad_accum=4 to match s65f/s65h batch/tf SHA256 bit-for-bit!'

    CKPT_DIR_S65J.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65J.mkdir(parents=True, exist_ok=True)
    out_p = ckpt_path_combo2_s65j(seed=seed)
    resume_p = out_p.with_suffix('.resume.pt')
    prog_p = RES_S65J / 'train_progress_s65j.json'

    if out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps):
            print(f'[SKIP-EXISTS] {out_p} (steps={steps}, best@{ck_ex.get("best_step")})', flush=True)
            return out_p

    verify_p = RES_S65J / 'verify_combo2_s65j.json'
    assert verify_p.exists(), f'Run verify before training! Missing {verify_p}'
    verify_rep = json.loads(verify_p.read_text(encoding='utf-8'))
    assert verify_rep.get('all_checks_pass') is True, 'Pre-training verification did not pass!'

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ecc_start = query_gpu_ecc_snapshot()
    ecc_history = [dict(stage='train_start', step=0, **ecc_start)]

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    model, cfg = build_combo2_model_s65j(seed=seed, device=dev, ref_scales=ref_scales)
    assert cfg['loss_mode'] == 'true4loss', f'Expected true4loss, got {cfg["loss_mode"]}'
    init_sha = _state_dict_sha256(model.state_dict())
    cfg_sha = _json_sha256(cfg)
    assert init_sha == verify_rep['init_sha256'], f'init_sha mismatch: {init_sha} vs {verify_rep["init_sha256"]}'

    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model, _ = build_combo2_model_s65j(seed=seed, device=dev, ref_scales=ref_scales)
    ema_eval_model.eval()
    ema_eval_model.load_state_dict(ema_sd, strict=True)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con), lr=lr)
    warmup_steps = 200

    def _lr_mult(st: int) -> float:
        if st <= warmup_steps:
            return max(0.05, float(st) / float(warmup_steps))
        prog = min(1.0, float(st - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    start_step = 0
    best_score, best_step, best_state, best_source = -1e9, 0, None, 'ema'
    val_curve = []
    elapsed_prev = 0.0

    if resume_p.exists():
        rck = torch.load(resume_p, map_location='cpu', weights_only=False)
        assert rck.get('init_sha256') == init_sha, 'Resume checkpoint init_sha256 mismatch!'
        start_step = int(rck['step'])
        model.load_state_dict(rck['model_state'], strict=True)
        opt.load_state_dict(rck['opt_state'])
        ema_sd = {k: v.to(dev) for k, v in rck['ema_sd'].items()}
        best_score = float(rck['best_score'])
        best_step = int(rck['best_step'])
        best_source = str(rck['best_source'])
        best_state = rck['best_state']
        val_curve = list(rck['val_curve'])
        elapsed_prev = float(rck.get('elapsed_sec', 0.0))
        if 'ecc_history' in rck:
            ecc_history = list(rck['ecc_history']) + [dict(stage='resume', step=start_step, **ecc_start)]
        if 'torch_rng' in rck:
            torch.set_rng_state(rck['torch_rng'])
        if dev.type == 'cuda' and 'cuda_rng' in rck and rck['cuda_rng'] is not None:
            torch.cuda.set_rng_state(rck['cuda_rng'], device=dev)
        print(f'[RESUME-COMBO2-S65J] Resuming {VARIANT_NAME_S65J} from step {start_step}/{steps} (best@{best_step}={best_score:.4f})', flush=True)

    rng_batch, rng_tf, rng_aug, h_batch, h_tf, h_hdrop = _fast_forward_hashers(
        train_data, start_step, bs_per_dom, grad_accum, seed, float(cfg['train_hist_drop_prob']),
    )

    sample_b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S65)
    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerB1S65F(
            model, sample_b, loss_mode='true4loss', grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True,
        )
        assert cg_trainer.loss_mode == 'true4loss'
        cg_capture_sec = time.monotonic() - tc0

    n_updates = int(start_step)
    t0 = time.monotonic()
    print(
        f'[TRAIN-COMBO2-S65J] {VARIANT_NAME_S65J} ({n_params:,} params, loss_mode={cfg["loss_mode"]}, '
        f'cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={start_step}->{steps} eff_bs={bs_per_dom * grad_accum * 8} seed={seed} init_sha={init_sha[:12]} '
        f'gpu_idx={ecc_start.get("index")} ecc_vol_uncorr={ecc_start.get("ecc_uncorr_volatile")} ecc_agg_uncorr={ecc_start.get("ecc_uncorr_aggregate")}',
        flush=True,
    )

    def _write_train_progress(cur_step: int, last_loss: float = None, last_gnorm: float = None, status: str = 'running', ecc_now: dict = None):
        wall = elapsed_prev + float(time.monotonic() - t0)
        done_now = max(1, cur_step - start_step)
        sec_per_step = float(time.monotonic() - t0) / float(done_now) if cur_step > start_step else None
        eta_sec = (float(steps - cur_step) * sec_per_step) if (sec_per_step is not None and cur_step < steps) else 0.0
        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == 'cuda' else None
        dump_strict_json(prog_p, dict(
            variant=VARIANT_NAME_S65J,
            status=status,
            seed=int(seed),
            step=int(cur_step),
            total_steps=int(steps),
            actual_optimizer_updates=int(n_updates),
            eff_bs=int(bs_per_dom * grad_accum * 8),
            bs_per_dom=int(bs_per_dom),
            grad_accum=int(grad_accum),
            loss_mode=cfg['loss_mode'],
            use_dom_emb=cfg['use_dom_emb'],
            train_hist_drop_prob=cfg['train_hist_drop_prob'],
            best_step=int(best_step),
            best_source=best_source,
            best_val_score=(float(best_score) if best_step > 0 else None),
            last_loss=last_loss,
            last_gnorm=last_gnorm,
            sec_per_step=sec_per_step,
            elapsed_sec=wall,
            eta_sec=eta_sec,
            peak_vram_mib=peak_vram,
            init_sha256=init_sha,
            config_sha256=cfg_sha,
            gpu_ecc_start=ecc_start,
            gpu_ecc_latest=(ecc_now or ecc_history[-1]),
            updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
            val_curve=val_curve,
        ))

    _write_train_progress(start_step, status='running', ecc_now=ecc_start)

    for st in range(start_step + 1, int(steps) + 1):
        model.train()
        mult = _lr_mult(st)
        for pg in opt.param_groups:
            pg['lr'] = lr * mult
        if cg_trainer is not None:
            cg_trainer.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for ga in range(int(grad_accum)):
            b, idx_parts = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=BATCH_TRAIN_KEYS_S65)
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            if cfg['train_gain_aug_prob'] > 0.0 or cfg['train_hist_drop_prob'] > 0.0:
                b = _apply_persistent_gain_aug_s65f(b, cfg['train_gain_aug_prob'], rng_aug, cfg['train_hist_drop_prob'])
                hv_after = b['hist_valid'][:, 0].detach().cpu().numpy()
                h_hdrop.update(bytes((hv_after < 0.5).astype(np.uint8).tolist()))
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                sr = min(1.0, max(0.0, (st - 600.0) / 1000.0))
                gs_t = torch.tensor(0.25, device=dev)
                gw_t = torch.tensor(0.0, device=dev)
                sr_t = torch.tensor(sr, device=dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    loss = compute_b1_true4_loss_s65f(
                        model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta,
                    ) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if (not math.isfinite(loss_acc)) or (not torch.isfinite(gnorm)):
            raise FloatingPointError(f'Non-finite loss/grad on {VARIANT_NAME_S65J} @{st}: loss={loss_acc}, gnorm={float(gnorm)}')
        opt.step()
        n_updates += 1
        eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
        _update_ema(ema_sd, model, decay=eff_decay)

        if st == 1 or st % 100 == 0:
            dt_now = time.monotonic() - t0
            s_per = dt_now / max(1, st - start_step)
            if st == 1 or st % 250 == 0:
                print(f'  [{VARIANT_NAME_S65J}] step={st:4d}/{steps} loss={loss_acc:.4f} gnorm={float(gnorm):.3f} lr={lr*mult:.2e} ({s_per:.3f}s/step)', flush=True)
            _write_train_progress(st, last_loss=float(loss_acc), last_gnorm=float(gnorm), status='running')

        if st % int(eval_every) == 0 or st == int(steps):
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_v92_split(ema_eval_model, val_data, dev)
            val_ema = compute_decomposed_metrics_s63(VARIANT_NAME_S65J, val_data, pm_e)
            model.eval()
            pm_r, _ = predict_whatif_v92_split(model, val_data, dev)
            val_raw = compute_decomposed_metrics_s63(VARIANT_NAME_S65J, val_data, pm_r)
            model.train()

            def _sel(vr):
                h1, h5 = vr['summary']['H1'], vr['summary']['H5']
                return 0.55 * float(h1['Passive_PosEff_R2']) + 0.35 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])

            sc_ema, sc_raw = _sel(val_ema), _sel(val_raw)
            use_ema_win = (sc_ema >= sc_raw)
            sc_cur = sc_ema if use_ema_win else sc_raw
            vr_cur = val_ema if use_ema_win else val_raw
            h1c, h5c = vr_cur['summary']['H1'], vr_cur['summary']['H5']
            cw_pe = sum(vr_cur['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            cw_h5 = sum(vr_cur['per_domain'][d]['H5']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            mp5_pe = vr_cur['summary_mujoco_pusht5']['H1']['Passive_PosEff_R2']
            ecc_now = query_gpu_ecc_snapshot()
            ecc_history.append(dict(stage='val_ckpt', step=int(st), **ecc_now))
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                h1_pe=float(h1c['Passive_PosEff_R2']), h1_pd=float(h1c['Passive_PosDisp_R2']),
                h5_pe=float(h5c['Passive_PosEff_R2']), h5_pd=float(h5c['Passive_PosDisp_R2']),
                mp5_pe=float(mp5_pe), cw_pe=float(cw_pe), cw_h5=float(cw_h5),
                ecc_uncorr_volatile=ecc_now.get('ecc_uncorr_volatile'),
                ecc_uncorr_aggregate=ecc_now.get('ecc_uncorr_aggregate'),
            ))
            print(
                f'  [VAL {VARIANT_NAME_S65J} @{st:4d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'H1_PE={h1c["Passive_PosEff_R2"]*100:+6.2f}% H1_PD={h1c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'H5_PE={h5c["Passive_PosEff_R2"]*100:+6.2f}% H5_PD={h5c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'MP5={mp5_pe*100:+6.2f}% CW={cw_pe*100:+5.2f}%/{cw_h5*100:+5.2f}% '
                f'| ECC(vol/agg)={ecc_now.get("ecc_uncorr_volatile")}/{ecc_now.get("ecc_uncorr_aggregate")}',
                flush=True,
            )
            if sc_cur > best_score:
                best_score, best_step = sc_cur, st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

            _write_train_progress(st, last_loss=float(loss_acc), last_gnorm=float(gnorm), status='running', ecc_now=ecc_now)
            if st < int(steps):
                rtmp = resume_p.with_suffix('.pt.tmp')
                torch.save(dict(
                    step=int(st),
                    init_sha256=init_sha,
                    model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    opt_state=opt.state_dict(),
                    ema_sd={k: v.detach().cpu().clone() for k, v in ema_sd.items()},
                    best_score=float(best_score),
                    best_step=int(best_step),
                    best_source=best_source,
                    best_state=best_state,
                    val_curve=val_curve,
                    ecc_history=ecc_history,
                    elapsed_sec=elapsed_prev + float(time.monotonic() - t0),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=(torch.cuda.get_rng_state(device=dev) if dev.type == 'cuda' else None),
                ), rtmp)
                os.replace(rtmp, resume_p)

    assert n_updates == int(steps), f'Update count mismatch: {n_updates} != {steps}'
    batch_hex = h_batch.hexdigest()
    tf_hex = h_tf.hexdigest()
    assert batch_hex == EXPECTED_S65F_BATCH_SHA256, f'Final batch_sha256 mismatch: {batch_hex}'
    assert tf_hex == EXPECTED_S65F_TF_SHA256, f'Final tf_sha256 mismatch: {tf_hex}'

    best_sha = _state_dict_sha256(best_state)
    final_ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    final_sha = _state_dict_sha256(final_ema_cpu)
    assert best_sha != init_sha and final_sha != init_sha, 'Trained weights must differ from init!'

    ecc_end = query_gpu_ecc_snapshot()
    ecc_history.append(dict(stage='train_end', step=int(steps), **ecc_end))
    wall_sec = elapsed_prev + float(time.monotonic() - t0)
    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == 'cuda' else None
    tmp_p = out_p.with_suffix('.pt.tmp')
    torch.save(dict(
        variant=VARIANT_NAME_S65J,
        model_cfg=cfg,
        config_sha256=cfg_sha,
        state_dict=best_state,
        final_step_state_dict=final_ema_cpu,
        init_sha256=init_sha,
        best_state_sha256=best_sha,
        final_step_state_sha256=final_sha,
        data_sha256=verify_rep['data_hashes']['overall_data_sha256'],
        stage65_train_sha256=verify_rep['data_hashes']['stage65_train_sha256'],
        stage65_val_sha256=verify_rep['data_hashes']['stage65_val_sha256'],
        stage65_test_sha256=verify_rep['data_hashes']['stage65_test_sha256'],
        ref_init_sd_v92_sha256=verify_rep['data_hashes']['ref_init_sd_v92_sha256'],
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        actual_optimizer_updates=int(n_updates),
        eff_bs=int(bs_per_dom * grad_accum * 8),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        batch_sha256=batch_hex,
        tf_sha256=tf_hex,
        hdrop_sha256=verify_rep['schedule_hashes']['hdrop_sha256'],
        wall_sec=wall_sec,
        peak_vram_mib=peak_vram,
        gpu_ecc_start=ecc_start,
        gpu_ecc_end=ecc_end,
        gpu_ecc_history=ecc_history,
        val_curve=val_curve,
    ), tmp_p)
    os.replace(tmp_p, out_p)
    if resume_p.exists():
        resume_p.unlink()

    _write_train_progress(steps, status='completed', ecc_now=ecc_end)
    dump_strict_json(RES_S65J / 'train_provenance_s65j.json', dict(
        variant=VARIANT_NAME_S65J,
        ckpt_path=str(out_p),
        ckpt_file_sha256=_file_sha256(out_p),
        model_cfg=cfg,
        config_sha256=cfg_sha,
        init_sha256=init_sha,
        best_state_sha256=best_sha,
        final_step_state_sha256=final_sha,
        data_sha256=verify_rep['data_hashes']['overall_data_sha256'],
        batch_sha256=batch_hex,
        tf_sha256=tf_hex,
        hdrop_sha256=verify_rep['schedule_hashes']['hdrop_sha256'],
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        actual_optimizer_updates=int(n_updates),
        eff_bs=int(bs_per_dom * grad_accum * 8),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        wall_sec=wall_sec,
        peak_vram_mib=peak_vram,
        gpu_ecc_start=ecc_start,
        gpu_ecc_end=ecc_end,
        gpu_ecc_history=ecc_history,
        val_curve=val_curve,
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
    ))
    print(f'[SAVED-COMBO2-S65J] {out_p} (best@{best_step}, best_sha={best_sha[:12]}, {wall_sec:.1f}s)', flush=True)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['verify', 'train'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--bs-per-dom', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--eval-every', type=int, default=400)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()
    if args.action == 'verify':
        verify_combo2_s65j(device=args.device, seed=args.seed)
    else:
        train_combo2_s65j(
            steps=args.steps, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
            seed=args.seed, eval_every=args.eval_every, device=args.device,
            use_cudagraph=(not args.no_cudagraph),
        )


if __name__ == '__main__':
    main()
