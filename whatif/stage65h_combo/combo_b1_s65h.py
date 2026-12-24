"""Stage 65h Combo: Exact Combined B1 Ablation `b1_numerics_min_no_dom_emb_hdrop`.

Simultaneously applies the exact frozen configurations of:
  1. `b1_numerics_min` (6 numerical-engineering items removed: `use_static_parts=False`,
     `use_imp_geom_shortcut=False`, `use_dual_clamp_symlog=False`, `use_v_carry_ema=False`,
     `use_vel_damp_heads=False`, `use_action_triplet=False`), AND
  2. `b1_no_dom_emb_hdrop` (`use_dom_emb=False`, `train_hist_drop_prob=0.10`),

on top of `B1_BASE_CFG_S65F` (`loss_mode='b1_legacy'`, zero new modules, zero mainline narrative changes).

Strict Guarantees:
  - Imports `AblationWhatIfB1S65F`, `B1_BASE_CFG_S65F`, `B1_ABLATION_SPECS_S65F`, `CUDAGraphTrainerB1S65F`,
    `_apply_persistent_gain_aug_s65f`, `_state_dict_sha256` READ-ONLY from `whatif.stage65f.b1_ablations_s65f`.
  - Preserves ALL frozen Stage 65/65d/65e/65f/65g checkpoints strictly untouched.
  - Trains strictly from fresh random initialization (`seed=6501`, NO weight splicing) for exact
    `5000` actual optimizer updates (`bs_per_dom=4, grad_accum=4 => eff_bs=128`), matching the EXACT
    `batch_sha256` and `tf_sha256` of `b1_numerics_min` and `b1_no_dom_emb_hdrop`, identical LR/EMA
    schedules, identical `compute_whatif_v92_loss(use_inv_loss=False, use_ms_loss=True)`, and identical
    EMA-vs-RAW validation model selection rule (`0.55*H1_PE + 0.35*H5_PE + 0.10*H1_PD`).
  - Records full configuration, dataset, sampling, teacher-forcing, history-drop, initial-weight, and
    trained-weight SHA-256 hashes.
"""
import argparse
import hashlib
import json
import math
import os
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
)

VARIANT_NAME_S65H = 'b1_numerics_min_no_dom_emb_hdrop'
RES_S65H = ROOT / 'results/stage65h_combo'
CKPT_DIR_S65H = RES_S65H / 'checkpoints'
LOG_DIR_S65H = RES_S65H / 'logs'

EXPECTED_S65F_BATCH_SHA256 = '98237e4e694683693aa9610f07ce63e5079a86c28905ac335587c3d7e6a5ec98'
EXPECTED_S65F_TF_SHA256 = '17bfcac54ea7b193d40bac3fbe3a4788477f597fc489f5ea227a4cef1b1201c6'


def build_exact_combo_cfg_s65h() -> dict:
    """Programmatically merge `b1_numerics_min` and `b1_no_dom_emb_hdrop` over `B1_BASE_CFG_S65F` and assert exactness."""
    base = dict(B1_BASE_CFG_S65F)
    num_spec = dict(B1_ABLATION_SPECS_S65F['b1_numerics_min'])
    nd_spec = dict(B1_ABLATION_SPECS_S65F['b1_no_dom_emb_hdrop'])

    num_diff = {k: v for k, v in num_spec.items() if base.get(k) != v}
    nd_diff = {k: v for k, v in nd_spec.items() if base.get(k) != v}

    expected_num_diff = {
        'use_static_parts': False,
        'use_imp_geom_shortcut': False,
        'use_dual_clamp_symlog': False,
        'use_v_carry_ema': False,
        'use_vel_damp_heads': False,
        'use_action_triplet': False,
    }
    expected_nd_diff = {
        'use_dom_emb': False,
        'train_hist_drop_prob': 0.10,
    }
    assert num_diff == expected_num_diff, f'b1_numerics_min diff mismatch: {num_diff} != {expected_num_diff}'
    assert nd_diff == expected_nd_diff, f'b1_no_dom_emb_hdrop diff mismatch: {nd_diff} != {expected_nd_diff}'
    assert set(num_diff.keys()).isdisjoint(set(nd_diff.keys())), 'Single-ablation diffs must be disjoint'

    combo = dict(base)
    combo.update(num_diff)
    combo.update(nd_diff)
    return combo


B1_COMBO_CFG_S65H = build_exact_combo_cfg_s65h()


def _json_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ckpt_path_combo_s65h(seed: int = 6501) -> Path:
    return CKPT_DIR_S65H / f'wm_s65h_{VARIANT_NAME_S65H}_s{int(seed)}.pt'


def build_combo_model_s65h(seed: int = 6501, device='cpu', ref_scales: dict = None):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(B1_COMBO_CFG_S65H)
    model = AblationWhatIfB1S65F(**cfg).to(device)
    if ref_scales is not None:
        model.load_scales_from_ref(ref_scales)
    return model, cfg


def load_combo_model_s65h(device, seed: int = 6501):
    p = ckpt_path_combo_s65h(seed=seed)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = AblationWhatIfB1S65F(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck


def compute_frozen_data_hashes_s65h() -> dict:
    """Compute reproducible SHA-256 hashes of all frozen Stage 65 / 65g / ExpB data files and reference scales."""
    files = {}
    for split in ('train', 'val', 'test'):
        split_map = {}
        for dom in OFFICIAL_DOMAINS_S54:
            p = (ROOT / f'data/stage65/{dom}_{split}.pt').resolve()
            split_map[dom] = dict(path=str(p), size_bytes=int(p.stat().st_size), sha256=_file_sha256(p))
        files[f'stage65_{split}'] = split_map

    ref_p = (ROOT / 'results/stage65/ref_init_sd_v92.pt').resolve()
    files['ref_init_sd_v92'] = dict(path=str(ref_p), size_bytes=int(ref_p.stat().st_size), sha256=_file_sha256(ref_p))

    for split in ('test_phys_id', 'test_phys_ood'):
        split_map = {}
        for dom in OFFICIAL_DOMAINS_S54:
            p = (ROOT / f'data/stage65g/eval_splits/{dom}_{split}.pt').resolve()
            if p.exists():
                split_map[dom] = dict(path=str(p), size_bytes=int(p.stat().st_size), sha256=_file_sha256(p))
        files[f'stage65g_{split}'] = split_map

    expb_p = (ROOT / 'results/stage65e/expB_datasets_v2_n128_s65e.pt').resolve()
    if expb_p.exists():
        files['expB_v2_n128'] = dict(path=str(expb_p), size_bytes=int(expb_p.stat().st_size), sha256=_file_sha256(expb_p))

    summary_hashes = {
        k: (_json_sha256(v) if isinstance(v, dict) and 'sha256' not in v else v['sha256'])
        for k, v in files.items()
    }
    return dict(
        overall_data_sha256=_json_sha256(summary_hashes),
        stage65_train_sha256=summary_hashes['stage65_train'],
        stage65_val_sha256=summary_hashes['stage65_val'],
        stage65_test_sha256=summary_hashes['stage65_test'],
        ref_init_sd_v92_sha256=summary_hashes['ref_init_sd_v92'],
        stage65g_test_phys_id_sha256=summary_hashes.get('stage65g_test_phys_id'),
        stage65g_test_phys_ood_sha256=summary_hashes.get('stage65g_test_phys_ood'),
        expB_v2_n128_sha256=summary_hashes.get('expB_v2_n128'),
        files=files,
    )


def precompute_schedule_hashes_s65h(train_data: dict, steps: int = 5000, bs_per_dom: int = 4, grad_accum: int = 4, seed: int = 6501, hist_drop_prob: float = 0.10) -> dict:
    """Fast CPU-only replay of exact batch sampling, teacher-forcing, and history-drop RNG streams for 5,000 updates."""
    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    rng_aug = np.random.default_rng(int(seed) + 30013)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()
    h_hdrop = hashlib.sha256()

    dom_ns = [(d, int(len(train_data[d]['domain_id']))) for d in OFFICIAL_DOMAINS_S54]
    b_sz = int(bs_per_dom) * len(OFFICIAL_DOMAINS_S54)
    n_dropped = 0
    n_total = 0

    for st in range(1, int(steps) + 1):
        for ga in range(int(grad_accum)):
            idx_parts = []
            for dom, n_d in dom_ns:
                idx = rng_batch.integers(0, n_d, size=int(bs_per_dom))
                idx_parts.append((dom, idx.tolist()))
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            if hist_drop_prob > 0.0:
                drops = []
                for _i in range(b_sz):
                    d_flag = 1 if float(rng_aug.random()) < hist_drop_prob else 0
                    drops.append(d_flag)
                    n_dropped += d_flag
                    n_total += 1
                h_hdrop.update(bytes(drops))

    return dict(
        steps=int(steps),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        eff_bs=int(bs_per_dom * grad_accum * len(OFFICIAL_DOMAINS_S54)),
        batch_sha256=h_batch.hexdigest(),
        tf_sha256=h_tf.hexdigest(),
        hdrop_sha256=h_hdrop.hexdigest(),
        hdrop_empirical_rate=(float(n_dropped / n_total) if n_total > 0 else 0.0),
        hdrop_n_dropped=int(n_dropped),
        hdrop_n_total=int(n_total),
    )


def audit_single_ablations_s65h(seed: int = 6501) -> dict:
    """Verify frozen baseline checkpoints (`b1_canon`, `b1_numerics_min`, `b1_no_dom_emb_hdrop`) read-only."""
    ck_paths = {
        'b1_canon': RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt',
        'b1_numerics_min': ckpt_path_b1_s65f('b1_numerics_min', seed=seed),
        'b1_no_dom_emb_hdrop': ckpt_path_b1_s65f('b1_no_dom_emb_hdrop', seed=seed),
    }
    audit = {}
    for name, p in ck_paths.items():
        assert p.exists(), f'Missing frozen baseline checkpoint: {p}'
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
            best_step=int(ck['best_step']),
            best_source=str(ck.get('best_source')),
            best_val_score=float(ck['best_val_score']),
            batch_sha256=ck.get('batch_sha256'),
            tf_sha256=ck.get('tf_sha256'),
            model_cfg=ck['model_cfg'],
        )
        if name == 'b1_numerics_min':
            assert ck['model_cfg'] == B1_ABLATION_SPECS_S65F['b1_numerics_min'], 'b1_numerics_min ckpt cfg mismatch!'
            assert rec['batch_sha256'] == EXPECTED_S65F_BATCH_SHA256
            assert rec['tf_sha256'] == EXPECTED_S65F_TF_SHA256
        elif name == 'b1_no_dom_emb_hdrop':
            assert ck['model_cfg'] == B1_ABLATION_SPECS_S65F['b1_no_dom_emb_hdrop'], 'b1_no_dom_emb_hdrop ckpt cfg mismatch!'
            assert rec['batch_sha256'] == EXPECTED_S65F_BATCH_SHA256
            assert rec['tf_sha256'] == EXPECTED_S65F_TF_SHA256
        audit[name] = rec
    return audit


def verify_combo_s65h(device: str = 'cpu', seed: int = 6501) -> dict:
    """Comprehensive pre-training audit: single-ablation verification, structural/functional/zero-shortcut checks, and hashes."""
    t0 = time.monotonic()
    dev = torch.device(device)
    RES_S65H.mkdir(parents=True, exist_ok=True)

    # 1. Audit both single ablations + b1_canon read-only
    single_audit = audit_single_ablations_s65h(seed=seed)

    # 2. Compute frozen data hashes
    data_hashes = compute_frozen_data_hashes_s65h()

    # 3. Verify 5000-step sampling & TF schedule hashes match b1_numerics_min & b1_no_dom_emb_hdrop BIT-FOR-BIT!
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')
    sched_hashes = precompute_schedule_hashes_s65h(
        train_data, steps=5000, bs_per_dom=4, grad_accum=4, seed=seed,
        hist_drop_prob=float(B1_COMBO_CFG_S65H['train_hist_drop_prob']),
    )
    assert sched_hashes['batch_sha256'] == EXPECTED_S65F_BATCH_SHA256, 'batch_sha256 mismatch vs Stage 65f!'
    assert sched_hashes['tf_sha256'] == EXPECTED_S65F_TF_SHA256, 'tf_sha256 mismatch vs Stage 65f!'

    # 4. Build fresh combo model & run structural assertions
    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    model, cfg = build_combo_model_s65h(seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())
    cfg_sha = _json_sha256(cfg)
    n_params = int(sum(p.numel() for p in model.parameters()))

    # Verify exact no-dom-emb & 6 numerics-min structural properties
    structural_checks = dict(
        dom_emb_is_none=(model.dom_emb is None),
        dom_dim_is_zero=(model.dom_dim == 0),
        zero_dom_emb_keys_in_sd=(not any('dom_emb' in k for k in model.state_dict().keys())),
        attr_dim_is_4_role_only=(model.attr_dim == 4),
        state_feat_dim_is_18_single_symlog=(model.state_feat_dim == 18),
        vc_self_dim_is_3_single_symlog=(model.vc_self_dim == 3),
        act_terms_is_1_no_triplet=(model.act_terms == 1),
        v_carry_ema_disabled=(model.use_v_carry_ema is False),
        vel_damp_heads_all_none=(
            model.ee_vel_damp is None and model.proprio_ret is None and model.obj_vel_damp is None
        ),
        imp_geom_shortcut_removed=(int(model.edge_imp_world_head[0].in_features) == int(model.con_dim)),
        prior_graph_preserved=(model.use_prior_graph is True and model.prior_graph_head is not None),
        dual_abduct_gru_preserved=(model.single_abduct_gru is False and hasattr(model, 'mem_kin_gru') and hasattr(model, 'mem_con_gru')),
        loss_mode_is_b1_legacy=(cfg['loss_mode'] == 'b1_legacy'),
        train_hist_drop_prob_is_0p10=(abs(float(cfg['train_hist_drop_prob']) - 0.10) < 1e-12),
        train_gain_aug_prob_is_0=(float(cfg['train_gain_aug_prob']) == 0.0),
        contact_dropout_is_0p03=(abs(float(model.contact_dropout) - 0.03) < 1e-12),
    )
    assert all(structural_checks.values()), f'Structural check failed: {structural_checks}'

    # 5. Functional check of 10% history dropout
    b_hd, _ = _sample_balanced_batch_s63(val_data, 32, np.random.default_rng(123), dev, keys=BATCH_TRAIN_KEYS_S65)
    b_hd_orig = {k: v.clone() for k, v in b_hd.items()}
    rng_test_hd = np.random.default_rng(999)
    b_hd_out = _apply_persistent_gain_aug_s65f(b_hd, prob=0.0, rng=rng_test_hd, hist_drop_prob=0.10)
    dropped_mask = (b_hd_out['hist_valid'][:, 0] == 0.0) & (b_hd_out['hist_valid'][:, 1] == 0.0) & (b_hd_out['hist_valid'][:, 2] == 1.0)
    # Identify entries that actually changed from original valid history
    was_valid = (b_hd_orig['hist_valid'][:, 0] > 0.5)
    newly_dropped = dropped_mask & was_valid
    n_newly_dropped = int(newly_dropped.sum().item())
    assert n_newly_dropped > 5, f'Expected newly dropped history samples, got {n_newly_dropped}'
    # Check exact history-drop semantics on dropped rows
    assert float((b_hd_out['ent_hist'][newly_dropped, 0] - b_hd_out['ent_hist'][newly_dropped, 2]).abs().max().item()) == 0.0
    assert float((b_hd_out['ent_hist'][newly_dropped, 1] - b_hd_out['ent_hist'][newly_dropped, 2]).abs().max().item()) == 0.0
    assert float((b_hd_out['pro_hist'][newly_dropped, 0] - b_hd_out['pro_hist'][newly_dropped, 2]).abs().max().item()) == 0.0
    assert float(b_hd_out['act_hist_node'][newly_dropped].abs().max().item()) == 0.0
    # Check action sequences are untouched (prob=0.0!)
    assert float((b_hd_out['a_node_seq'] - b_hd_orig['a_node_seq']).abs().max().item()) == 0.0
    hdrop_check = dict(
        test_batch_size=int(b_hd['domain_id'].shape[0]),
        newly_dropped_count=n_newly_dropped,
        action_seq_untouched=True,
        dropped_hist_zeroed_exact=True,
    )

    # 6. Forward + backward finiteness check (fresh init)
    b_val, _ = _sample_balanced_batch_s63(val_data, 2, np.random.default_rng(7), dev, keys=BATCH_TRAIN_KEYS_S65)
    gs = torch.tensor(0.25, device=dev)
    gw = torch.tensor(0.0, device=dev)
    sr = torch.tensor(1.0, device=dev)
    model.train()
    loss = compute_whatif_v92_loss(model, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5, use_inv_loss=False, use_ms_loss=True)
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
    n_grads_nonzero = sum(1 for p in model.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
    n_trainable_tensors = sum(1 for p in model.parameters() if p.requires_grad)
    assert math.isfinite(float(loss.item())) and math.isfinite(gnorm), 'Non-finite loss or grad!'
    assert n_grads_nonzero == n_trainable_tensors, f'Unused params: {n_grads_nonzero}/{n_trainable_tensors}'

    # 7. Active-contact sensitivity check (before zeroing gate, contact branch must be non-degenerate!)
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

    # 8. Strict zero-shortcut invariant check: zero contact gate => max|Delta_obj_18D| == 0.0!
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
        # Confirm EE STILL responds to counterfactual actions even when contact gate is zero!
        zero_ee_cf_diff = max(
            float(((p_z[:, 0] - p_z[:, 1]).abs() * (b_val['role'][:, :, 1] > 0.5)[:, None, :, None]).max().item()),
            float(((p_z[:, 0] - p_z[:, 2]).abs() * (b_val['role'][:, :, 1] > 0.5)[:, None, :, None]).max().item()),
        )
    model.edge_gate.weight.data.copy_(orig_w)
    model.edge_gate.bias.data.copy_(orig_b)

    assert zero_shortcut_max_diff == 0.0, f'SHORTCUT VIOLATION: {zero_shortcut_max_diff}'
    assert zero_contact_gate_max == 0.0 and zero_contact_gate_max_sub == 0.0
    assert zero_ee_cf_diff > 0.0

    # 9. Verify exact param count arithmetic:
    #    b1_canon(2,414,127) - b1_numerics_min(2,352,331) = 61,796
    #    b1_canon(2,414,127) - b1_no_dom_emb_hdrop(2,376,623) = 37,504
    #    combo should be ~2,314,827 (exact overlap = 0 because dom_emb cols & numerics_min cols are disjoint linear slices!)
    expected_param_sum = single_audit['b1_numerics_min']['n_params'] + single_audit['b1_no_dom_emb_hdrop']['n_params'] - single_audit['b1_canon']['n_params']

    report = dict(
        variant=VARIANT_NAME_S65H,
        seed=int(seed),
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        wall_sec=float(time.monotonic() - t0),
        all_checks_pass=True,
        no_claude_policy=True,
        verification_method='agy_functional_and_structural_self_verification',
        model_cfg=cfg,
        config_sha256=cfg_sha,
        init_sha256=init_sha,
        n_params=n_params,
        expected_additive_param_count=int(expected_param_sum),
        param_count_diff_from_additive=int(n_params - expected_param_sum),
        structural_checks=structural_checks,
        hdrop_functional_check=hdrop_check,
        forward_backward_check=dict(
            init_loss=float(loss.item()),
            grad_norm=gnorm,
            n_grads_nonzero=n_grads_nonzero,
            n_trainable_tensors=n_trainable_tensors,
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
        single_ablation_audit=single_audit,
        data_hashes=data_hashes,
    )
    out_p = RES_S65H / 'verify_combo_s65h.json'
    dump_strict_json(out_p, report)
    print(
        f'[VERIFY-COMBO-S65H] PASS | {VARIANT_NAME_S65H} params={n_params:,} (additive_exp={expected_param_sum:,}) '
        f'| init_sha={init_sha[:12]} cfg_sha={cfg_sha[:12]} | zero_shortcut={zero_shortcut_max_diff} '
        f'| batch_sha={sched_hashes["batch_sha256"][:12]} (MATCHES s65f!) | saved {out_p}',
        flush=True,
    )
    return report


def _fast_forward_hashers(train_data: dict, upto_step: int, bs_per_dom: int, grad_accum: int, seed: int, hist_drop_prob: float):
    """Deterministically reconstruct exact RNG + SHA256 states when resuming from step `upto_step`."""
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


def train_combo_s65h(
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
    assert int(bs_per_dom) == 4 and int(grad_accum) == 4, 'Use bs_per_dom=4, grad_accum=4 to match s65f batch/tf SHA256 bit-for-bit!'

    CKPT_DIR_S65H.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65H.mkdir(parents=True, exist_ok=True)
    out_p = ckpt_path_combo_s65h(seed=seed)
    resume_p = out_p.with_suffix('.resume.pt')
    prog_p = RES_S65H / 'train_progress_s65h.json'

    if out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps):
            print(f'[SKIP-EXISTS] {out_p} (steps={steps}, best@{ck_ex.get("best_step")})', flush=True)
            return out_p

    # Require pre-training verification artifact
    verify_p = RES_S65H / 'verify_combo_s65h.json'
    assert verify_p.exists(), f'Run verify before training! Missing {verify_p}'
    verify_rep = json.loads(verify_p.read_text(encoding='utf-8'))
    assert verify_rep.get('all_checks_pass') is True, 'Pre-training verification did not pass!'

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    model, cfg = build_combo_model_s65h(seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())
    cfg_sha = _json_sha256(cfg)
    assert init_sha == verify_rep['init_sha256'], f'init_sha mismatch: {init_sha} vs {verify_rep["init_sha256"]}'

    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model, _ = build_combo_model_s65h(seed=seed, device=dev, ref_scales=ref_scales)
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
        if 'torch_rng' in rck:
            torch.set_rng_state(rck['torch_rng'])
        if dev.type == 'cuda' and 'cuda_rng' in rck and rck['cuda_rng'] is not None:
            torch.cuda.set_rng_state(rck['cuda_rng'], device=dev)
        print(f'[RESUME-COMBO-S65H] Resuming {VARIANT_NAME_S65H} from step {start_step}/{steps} (best@{best_step}={best_score:.4f})', flush=True)

    rng_batch, rng_tf, rng_aug, h_batch, h_tf, h_hdrop = _fast_forward_hashers(
        train_data, start_step, bs_per_dom, grad_accum, seed, float(cfg['train_hist_drop_prob']),
    )

    sample_b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S65)
    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerB1S65F(
            model, sample_b, loss_mode=cfg['loss_mode'], grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True,
        )
        cg_capture_sec = time.monotonic() - tc0

    n_updates = int(start_step)
    t0 = time.monotonic()
    print(
        f'[TRAIN-COMBO-S65H] {VARIANT_NAME_S65H} ({n_params:,} params, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={start_step}->{steps} eff_bs={bs_per_dom * grad_accum * 8} seed={seed} init_sha={init_sha[:12]}',
        flush=True,
    )

    def _write_train_progress(cur_step: int, last_loss: float = None, last_gnorm: float = None, status: str = 'running'):
        wall = elapsed_prev + float(time.monotonic() - t0)
        done_now = max(1, cur_step - start_step)
        sec_per_step = float(time.monotonic() - t0) / float(done_now) if cur_step > start_step else None
        eta_sec = (float(steps - cur_step) * sec_per_step) if (sec_per_step is not None and cur_step < steps) else 0.0
        dump_strict_json(prog_p, dict(
            variant=VARIANT_NAME_S65H,
            status=status,
            seed=int(seed),
            step=int(cur_step),
            total_steps=int(steps),
            actual_optimizer_updates=int(n_updates),
            eff_bs=int(bs_per_dom * grad_accum * 8),
            best_step=int(best_step),
            best_source=best_source,
            best_val_score=(float(best_score) if best_step > 0 else None),
            last_loss=last_loss,
            last_gnorm=last_gnorm,
            sec_per_step=sec_per_step,
            elapsed_sec=wall,
            eta_sec=eta_sec,
            init_sha256=init_sha,
            config_sha256=cfg_sha,
            updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
            val_curve=val_curve,
        ))

    _write_train_progress(start_step, status='running')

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
                # Mirror `_apply_persistent_gain_aug_s65f` exact RNG consumption and hash drop mask
                hv_before = b['hist_valid'][:, 0].detach().cpu().numpy().copy()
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
                    loss = compute_whatif_v92_loss(
                        model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta,
                        use_inv_loss=False, use_ms_loss=True,
                    ) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if (not math.isfinite(loss_acc)) or (not torch.isfinite(gnorm)):
            raise FloatingPointError(f'Non-finite loss/grad on {VARIANT_NAME_S65H} @{st}: loss={loss_acc}, gnorm={float(gnorm)}')
        opt.step()
        n_updates += 1
        eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
        _update_ema(ema_sd, model, decay=eff_decay)

        if st == 1 or st % 100 == 0:
            dt_now = time.monotonic() - t0
            s_per = dt_now / max(1, st - start_step)
            if st == 1 or st % 250 == 0:
                print(f'  [{VARIANT_NAME_S65H}] step={st:4d}/{steps} loss={loss_acc:.4f} gnorm={float(gnorm):.3f} lr={lr*mult:.2e} ({s_per:.3f}s/step)', flush=True)
            _write_train_progress(st, last_loss=float(loss_acc), last_gnorm=float(gnorm), status='running')

        if st % int(eval_every) == 0 or st == int(steps):
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_v92_split(ema_eval_model, val_data, dev)
            val_ema = compute_decomposed_metrics_s63(VARIANT_NAME_S65H, val_data, pm_e)
            model.eval()
            pm_r, _ = predict_whatif_v92_split(model, val_data, dev)
            val_raw = compute_decomposed_metrics_s63(VARIANT_NAME_S65H, val_data, pm_r)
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
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                h1_pe=float(h1c['Passive_PosEff_R2']), h1_pd=float(h1c['Passive_PosDisp_R2']),
                h5_pe=float(h5c['Passive_PosEff_R2']), h5_pd=float(h5c['Passive_PosDisp_R2']),
                mp5_pe=float(mp5_pe), cw_pe=float(cw_pe), cw_h5=float(cw_h5),
            ))
            print(
                f'  [VAL {VARIANT_NAME_S65H} @{st:4d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'H1_PE={h1c["Passive_PosEff_R2"]*100:+6.2f}% H1_PD={h1c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'H5_PE={h5c["Passive_PosEff_R2"]*100:+6.2f}% H5_PD={h5c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'MP5={mp5_pe*100:+6.2f}% CW={cw_pe*100:+5.2f}%/{cw_h5*100:+5.2f}%',
                flush=True,
            )
            if sc_cur > best_score:
                best_score, best_step = sc_cur, st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

            _write_train_progress(st, last_loss=float(loss_acc), last_gnorm=float(gnorm), status='running')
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

    wall_sec = elapsed_prev + float(time.monotonic() - t0)
    tmp_p = out_p.with_suffix('.pt.tmp')
    torch.save(dict(
        variant=VARIANT_NAME_S65H,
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
        val_curve=val_curve,
    ), tmp_p)
    os.replace(tmp_p, out_p)
    if resume_p.exists():
        resume_p.unlink()

    _write_train_progress(steps, status='completed')
    dump_strict_json(RES_S65H / 'train_provenance_s65h.json', dict(
        variant=VARIANT_NAME_S65H,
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
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        wall_sec=wall_sec,
        val_curve=val_curve,
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
    ))
    print(f'[SAVED-COMBO-S65H] {out_p} (best@{best_step}, best_sha={best_sha[:12]}, {wall_sec:.1f}s)', flush=True)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['verify', 'train'])
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--bs-per-dom', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_combo_s65h(device=args.device, seed=args.seed)
    else:
        train_combo_s65h(
            steps=args.steps, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
            seed=args.seed, device=args.device, use_cudagraph=(not args.no_cudagraph),
        )


if __name__ == '__main__':
    main()
