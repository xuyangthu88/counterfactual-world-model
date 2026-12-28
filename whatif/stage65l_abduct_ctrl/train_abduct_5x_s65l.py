"""Stage 65l Workstream 3: 5x Phys-Rand 20k Trainer for 3 New Isolated Arms (Seed 6501).

Three strictly isolated new training arms on exact 5x randomized-physics data
(`data/stage65g/train_5x/`, EXACTLY 327,680 roots = 40,960/domain x 8 domains — NEVER 1M!):

  1. `b1_nodom_hdrop_5xphys_20k_abduct` (PRIORITY #1):
       Exact base variant `B1_ABLATION_SPECS_S65F['b1_no_dom_emb_hdrop']`
       (`use_dom_emb=False`, `train_hist_drop_prob=0.10`, `loss_mode='b1_legacy'`)
       + cross-branch factual-conditioned abduction loss `L_abduct = E_{b!=f}[ell(s_hat_{t+1}^b, s_{t+1}^b)]`
       with consistent `prior_g^{(f)}` recomputation and strict separation of online vs post-hoc info.
  2. `b1_nodom_hdrop_5xphys_20k` (Matched same-budget baseline WITHOUT `L_abduct`):
       Exact base variant `B1_ABLATION_SPECS_S65F['b1_no_dom_emb_hdrop']`
       (`use_dom_emb=False`, `train_hist_drop_prob=0.10`, `abduct_loss_weight=0.0`).
       NOTE: Strictly uses `train_hist_drop_prob=0.10` — NEVER confuses `nodom` (hdrop=0) with `nodom_hdrop`!
  3. `b1_s65h_combo_5xphys_20k`:
       Exact Stage 65h combo variant `B1_COMBO_CFG_S65H` (`b1_numerics_min_no_dom_emb_hdrop`:
       `use_dom_emb=False`, `train_hist_drop_prob=0.10`, plus all 6 `numerics_min` flags `False`,
       `abduct_loss_weight=0.0`).

Strict Invariants:
  - Does NOT touch or re-launch any existing Stage 65g arms (`b1_nodom_5xphys_20k`, `b1_5xphys_20k`, `b1_nodom_oldfixed_20k`).
  - `phys_params` NEVER enters any model batch (`assert 'phys_params' not in batch`).
  - Validation early stopping uses ONLY strictly prospective online `model.forward_batch` on nominal `val` + `val_phys_id`
    (ZERO access to future branches, `val_phys_ood`, `test*`, or `ExpB_v2`!).
  - Supports clean checkpoint resumption every 2,000 steps and records GPU UUID/ECC telemetry at start, checkpoints, and end.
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
from whatif.stage63.train_and_eval_s63 import _update_ema, compute_decomposed_metrics_s63
from whatif.stage65.train_and_eval_s65 import (
    ensure_ref_init_sd_s65,
    load_split_all8_s65,
)
from whatif.stage65.whatif_v92_s65 import BATCH_TRAIN_KEYS_S65
from whatif.stage65f.b1_ablations_s65f import (
    AblationWhatIfB1S65F,
    B1_ABLATION_SPECS_S65F,
    _apply_persistent_gain_aug_s65f,
    _state_dict_sha256,
)
from whatif.stage65g.collect_physrand_1m_s65g import DATA_S65G
from whatif.stage65g.train_scale_phys_s65g import (
    CompactShardPoolS65G,
    load_stage65g_eval_split,
)
from whatif.stage65h_combo.combo_b1_s65h import B1_COMBO_CFG_S65H
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    UNOBS_BRANCH_IDX_K3,
    compute_cross_branch_abduct_loss_s65l,
    compute_total_loss_s65l,
    predict_whatif_prospective_strict_s65l,
    recompute_prior_g_s65l,
    rollout_cross_branch_given_f_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import (
    assert_gpu_healthy_s65l,
    query_gpu_by_uuid_or_index_s65l,
    resolve_and_assert_cuda_gpu_s65l,
)

RES_S65L = ROOT / 'results/stage65l_abduct_ctrl'
CKPT_DIR_S65L = RES_S65L / 'checkpoints'
LOG_DIR_S65L = RES_S65L / 'logs'


def _build_arm_specs_s65l() -> dict:
    nodom_hdrop_cfg = dict(B1_ABLATION_SPECS_S65F['b1_no_dom_emb_hdrop'])
    assert nodom_hdrop_cfg['use_dom_emb'] is False
    assert abs(float(nodom_hdrop_cfg['train_hist_drop_prob']) - 0.10) < 1e-12
    assert float(nodom_hdrop_cfg['train_gain_aug_prob']) == 0.0
    assert nodom_hdrop_cfg['use_static_parts'] is True

    s65h_cfg = dict(B1_COMBO_CFG_S65H)
    assert s65h_cfg['use_dom_emb'] is False
    assert abs(float(s65h_cfg['train_hist_drop_prob']) - 0.10) < 1e-12
    assert s65h_cfg['use_static_parts'] is False
    assert s65h_cfg['use_imp_geom_shortcut'] is False
    assert s65h_cfg['use_dual_clamp_symlog'] is False
    assert s65h_cfg['use_v_carry_ema'] is False
    assert s65h_cfg['use_vel_damp_heads'] is False
    assert s65h_cfg['use_action_triplet'] is False

    return {
        'b1_nodom_hdrop_5xphys_20k_abduct': dict(
            base_variant='b1_no_dom_emb_hdrop',
            model_cfg=dict(nodom_hdrop_cfg),
            data_regime='phys_5x',
            steps=20000,
            abduct_loss_weight=1.0,
            priority=1,
        ),
        'b1_nodom_hdrop_5xphys_20k': dict(
            base_variant='b1_no_dom_emb_hdrop',
            model_cfg=dict(nodom_hdrop_cfg),
            data_regime='phys_5x',
            steps=20000,
            abduct_loss_weight=0.0,
            priority=2,
        ),
        'b1_s65h_combo_5xphys_20k': dict(
            base_variant='b1_numerics_min_no_dom_emb_hdrop',
            model_cfg=dict(s65h_cfg),
            data_regime='phys_5x',
            steps=20000,
            abduct_loss_weight=0.0,
            priority=3,
        ),
    }


ARMS_S65L = _build_arm_specs_s65l()


def ckpt_path_s65l(arm_name: str, seed: int = 6501) -> Path:
    return CKPT_DIR_S65L / f'wm_s65l_{arm_name}_s{int(seed)}.pt'


def build_model_s65l(arm_name: str, seed: int, device, ref_scales: dict):
    assert arm_name in ARMS_S65L, f'Unknown Stage 65l arm: {arm_name}'
    spec = ARMS_S65L[arm_name]
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(spec['model_cfg'])
    model = AblationWhatIfB1S65F(**cfg).to(device)
    model.load_scales_from_ref(ref_scales)
    assert model.dom_emb is None and not any('dom_emb' in k for k in model.state_dict().keys())
    return model, cfg


def load_model_s65l(arm_name: str, device, seed: int = 6501):
    p = ckpt_path_s65l(arm_name, seed=seed)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = AblationWhatIfB1S65F(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck


class CUDAGraphTrainerAbductS65L:
    """CUDA-Graph trainer for Stage 65l supporting exact B1 prospective loss + optional cross-branch `L_abduct`."""

    def __init__(
        self,
        model: AblationWhatIfB1S65F,
        sample_batch: dict,
        grad_accum: int = 4,
        huber_beta: float = 2.5,
        abduct_loss_weight: float = 0.0,
        use_bf16: bool = True,
    ):
        self.model = model
        self.dev = next(model.parameters()).device
        self.grad_accum = int(grad_accum)
        self.huber_beta = float(huber_beta)
        self.abduct_loss_weight = float(abduct_loss_weight)
        self.use_bf16 = bool(use_bf16)
        self.tf_h_choices = (1, 2, 3)

        self.static_batch = {k: sample_batch[k].detach().clone().to(self.dev) for k in BATCH_TRAIN_KEYS_S65}
        self.gate_soft_t = torch.tensor(0.25, device=self.dev, dtype=torch.float32)
        self.gate_warmup_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.sp_ramp_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.static_losses = {}
        self.graphs = {}

        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        self._capture_all()

    def _compute_loss(self, h_tf: int):
        return compute_total_loss_s65l(
            self.model,
            self.static_batch,
            self.gate_soft_t,
            self.gate_warmup_t,
            self.sp_ramp_t,
            tf_h=h_tf,
            huber_beta=self.huber_beta,
            abduct_loss_weight=self.abduct_loss_weight,
            return_parts=False,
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
        for k in BATCH_TRAIN_KEYS_S65:
            self.static_batch[k].copy_(batch[k])
        self.gate_warmup_t.fill_(0.0)
        self.gate_soft_t.fill_(0.25)
        sr = min(1.0, max(0.0, (float(step) - 600.0) / 1000.0))
        self.sp_ramp_t.fill_(sr)
        self.graphs[int(tf_h)].replay()
        return float(self.static_losses[int(tf_h)].item())


def verify_workstream3_s65l(device: str = 'cuda:0', seed: int = 6501, gpu_uuid: str = None) -> dict:
    """Comprehensive pre-training verification of all 3 arms, `L_abduct` invariants, `prior_g` consistency,
    strict exclusion `b != f`, zero-shortcut invariance (prospective & cross-branch), and CUDA graph parity."""
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)
    verify_ecc_p = RES_S65L / f'ecc_trace_verify_ws3_s{int(seed)}.json'
    ecc_trace = []
    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=verify_ecc_p, context='ws3_verify_start',
    )
    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    val_nom = load_split_all8_s65('val')
    val_pid_full = load_stage65g_eval_split('val_phys_id')
    val_nom_tiny = {
        d: {k: (v[:4] if torch.is_tensor(v) and v.shape[0] >= 4 else v) for k, v in val_nom[d].items()}
        for d in OFFICIAL_DOMAINS_S54
    }
    val_pid_tiny = {
        d: {k: (v[:4] if torch.is_tensor(v) and v.shape[0] >= 4 else v) for k, v in val_pid_full[d].items()}
        for d in OFFICIAL_DOMAINS_S54
    }
    assert all('phys_params' in val_pid_tiny[d] for d in OFFICIAL_DOMAINS_S54)

    # Construct a balanced mini-batch (bs_per_dom=2 => B=16) strictly without phys_params
    from whatif.stage63.train_and_eval_s63 import _sample_balanced_batch_s63
    b_val, _ = _sample_balanced_batch_s63(val_nom, 2, np.random.default_rng(7), dev, keys=BATCH_TRAIN_KEYS_S65)
    assert 'phys_params' not in b_val

    gs = torch.tensor(0.25, device=dev)
    gw = torch.tensor(0.0, device=dev)
    sr = torch.tensor(1.0, device=dev)

    report = dict(seed=int(seed), verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'), arms={})
    for arm_name, spec in ARMS_S65L.items():
        m, cfg = build_model_s65l(arm_name, seed=seed, device=dev, ref_scales=ref_scales)
        init_sha = _state_dict_sha256(m.state_dict())

        # 1. Bit-exact `recompute_prior_g_s65l` parity against `model.abduct_cached`
        m.eval()
        with torch.no_grad():
            from whatif.stage57.whatif_v8_s57 import extract_attr_s57
            attr, valid = extract_attr_s57(b_val)
            c_pre = m.abduct_cached(
                b_val['ent_hist'], b_val['pro_hist'], b_val['act_hist_node'], attr, valid,
                b_val['domain_id'], prev_mem=None, hist_valid=b_val['hist_valid'],
            )
            pg_re = recompute_prior_g_s65l(
                m, b_val['ent_hist'][:, 2], c_pre['h_con0'], c_pre['z_con'],
                attr, c_pre['dom_emb_bn'], c_pre['m_contact'],
            )
            prior_g_parity_err = float((pg_re - c_pre['prior_g']).abs().max().item())
            assert prior_g_parity_err < 1e-6, f'{arm_name}: prior_g parity mismatch {prior_g_parity_err}'

            # Verify perturbing z_con changes recomputed prior_g (non-degenerate path!)
            pg_pert = recompute_prior_g_s65l(
                m, b_val['ent_hist'][:, 2], c_pre['h_con0'], c_pre['z_con'] + 1.0,
                attr, c_pre['dom_emb_bn'], c_pre['m_contact'],
            )
            prior_g_z_sens = float((pg_pert - c_pre['prior_g']).abs().max().item())
            assert prior_g_z_sens > 1e-4, f'{arm_name}: prior_g insensitive to z_con ({prior_g_z_sens})'

        # 2. Cross-branch cache-surgery & strict exclusion check
        m.eval()
        with torch.no_grad():
            cb0 = rollout_cross_branch_given_f_s65l(m, b_val, factual_branch=0, horizon=1, gate_soft=0.25)
            assert cb0['factual_index'] == 0 and cb0['unobs_indices'] == [1, 2] and 0 not in cb0['unobs_indices']
            # Verify root kinematics preserved bit-for-bit while z_kin/z_con/prior_g updated!
            hk_diff = float((cb0['cache_f']['h_kin0'] - cb0['cache_pre']['h_kin0']).abs().max().item())
            hc_diff = float((cb0['cache_f']['h_con0'] - cb0['cache_pre']['h_con0']).abs().max().item())
            vc_diff = float((cb0['cache_f']['v_carry0'] - cb0['cache_pre']['v_carry0']).abs().max().item())
            z_con_upd = float((cb0['cache_f']['z_con'] - cb0['cache_pre']['z_con']).abs().max().item())
            pg_upd = float((cb0['cache_f']['prior_g'] - cb0['cache_pre']['prior_g']).abs().max().item())
            assert hk_diff == 0.0 and hc_diff == 0.0 and vc_diff == 0.0
            assert z_con_upd > 1e-4 and pg_upd > 1e-5

            # Verify modifying branch 0 future affects ONLY cross-branch z^{(0)} path and NOT online prospective path!
            b_mod = {k: v.clone() if torch.is_tensor(v) else v for k, v in b_val.items()}
            b_mod['ent_fut'][:, 0, 0] = b_mod['ent_fut'][:, 0, 0] + 0.5
            out_prosp_orig = m.forward_batch(b_val, gate_soft=0.25)
            out_prosp_mod = m.forward_batch(b_mod, gate_soft=0.25)
            prosp_fut_leak = float((out_prosp_orig['pose'] - out_prosp_mod['pose']).abs().max().item())
            assert prosp_fut_leak == 0.0, f'Prospective path leaked future branch: {prosp_fut_leak}'

            cb0_mod = rollout_cross_branch_given_f_s65l(m, b_mod, factual_branch=0, horizon=1, gate_soft=0.25)
            cb_fact_resp = float((cb0_mod['pose'] - cb0['pose']).abs().max().item())
            assert cb_fact_resp > 1e-6, f'Cross-branch rollout did not respond to factual transition: {cb_fact_resp}'

        # 3. Forward + backward finiteness & gradient flow into abductor (and specifically `L_abduct` alone!)
        m.train()
        m.zero_grad(set_to_none=True)
        loss_tot, parts = compute_total_loss_s65l(
            m, b_val, gs, gw, sr, tf_h=2, huber_beta=2.5,
            abduct_loss_weight=spec['abduct_loss_weight'], return_parts=True,
        )
        loss_tot.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0).item())
        assert math.isfinite(float(loss_tot.item())) and math.isfinite(gnorm)
        n_grads_nz = sum(1 for p in m.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
        n_params_t = sum(1 for p in m.parameters() if p.requires_grad)
        assert n_grads_nz == n_params_t, f'{arm_name}: {n_grads_nz}/{n_params_t} tensors got gradients'

        # Verify pure L_abduct gradients flow into BOTH abductor GRUs and prior_graph_head
        abd_grad_check = {}
        if float(spec['abduct_loss_weight']) > 0.0:
            m.zero_grad(set_to_none=True)
            l_abd_only, abd_p = compute_cross_branch_abduct_loss_s65l(
                m, b_val, gs, sr, huber_beta=2.5, return_parts=True,
            )
            l_abd_only.backward()
            for pname in ('mem_kin_gru.weight_ih', 'mem_con_gru.weight_ih', 'z_kin_head.weight', 'z_con_head.weight', 'prior_graph_head.0.weight', 'edge_enc.0.weight'):
                p_obj = dict(m.named_parameters())[pname]
                g_max = float(p_obj.grad.abs().max().item()) if p_obj.grad is not None else 0.0
                abd_grad_check[pname] = g_max
                assert g_max > 0.0, f'Zero L_abduct gradient on {pname}!'
            # Verify BOTH loss AND gradient isolation when valid_step_fut[:, 0, 0] == 0.0!
            # Temporarily disable stochastic contact_dropout inside train() mode so deterministic grad diff is exact.
            orig_cd = m.contact_dropout
            m.contact_dropout = 0.0
            m.train()
            try:
                b_v0 = {k: v.clone() if torch.is_tensor(v) else v for k, v in b_val.items()}
                b_v0['valid_step_fut'][:, 0, 0] = 0.0
                b_v0_m = {k: v.clone() if torch.is_tensor(v) else v for k, v in b_v0.items()}
                b_v0_m['ent_fut'][:, 0, 0] = b_v0_m['ent_fut'][:, 0, 0] + 10.0

                m.zero_grad(set_to_none=True)
                l1_t = compute_cross_branch_abduct_loss_s65l(m, b_v0, gs, sr)
                l1_t.backward()
                g1 = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

                m.zero_grad(set_to_none=True)
                l2_t = compute_cross_branch_abduct_loss_s65l(m, b_v0_m, gs, sr)
                l2_t.backward()
                g2 = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

                l1, l2 = float(l1_t.item()), float(l2_t.item())
                grad_max_diff = max(float((g1[k] - g2[k]).abs().max().item()) for k in g1.keys())
            finally:
                m.contact_dropout = orig_cd
            assert abs(l1 - l2) < 1e-6, f'Invalid factual branch 0 leaked into L_abduct loss: {l1} vs {l2}'
            assert grad_max_diff < 1e-5, f'Invalid factual branch 0 leaked into L_abduct grads: {grad_max_diff}'
            abd_grad_check['invalid_branch0_loss_diff'] = abs(l1 - l2)
            abd_grad_check['invalid_branch0_grad_max_diff'] = grad_max_diff
            abd_grad_check['l_abduct_init'] = float(l_abd_only.item())

        # 4. Zero-shortcut invariant on BOTH prospective AND cross-branch paths!
        m.eval()
        orig_w, orig_b = m.edge_gate.weight.data.clone(), m.edge_gate.bias.data.clone()
        m.edge_gate.weight.data.zero_()
        m.edge_gate.bias.data.fill_(-100.0)
        with torch.no_grad():
            is_obj = (b_val['role'][:, :, 0] > 0.5)[:, None, :, None]
            out_z = m.forward_batch(b_val, gate_soft=0.0)
            p_z = out_z['pose']
            z_prosp_diff = max(
                float(((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()),
                float(((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()),
            )
            cb_z = rollout_cross_branch_given_f_s65l(m, b_val, factual_branch=0, horizon=1, gate_soft=0.0)
            p_cbz = cb_z['pose']  # (B, 2, 1, 7, 18) for unobserved branches (1, 2)
            z_cb_diff = float(((p_cbz[:, 0] - p_cbz[:, 1]).abs() * is_obj).max().item())
        m.edge_gate.weight.data.copy_(orig_w)
        m.edge_gate.bias.data.copy_(orig_b)
        assert z_prosp_diff == 0.0 and z_cb_diff == 0.0, f'{arm_name}: shortcut detected prosp={z_prosp_diff}, cb={z_cb_diff}'

        # 5. CUDA Graph capture & numerical parity test (MATCHED train() mode with deterministic contact_dropout=0.0,
        #    verifying BOTH forward loss parity AND backward parameter gradient parity!)
        cg_loss_diff = None
        cg_grad_diff = None
        if dev.type == 'cuda':
            orig_cd_cg = m.contact_dropout
            m.contact_dropout = 0.0
            m.train()
            try:
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                    l_eager = compute_total_loss_s65l(
                        m, b_val, gs, gw, torch.tensor(0.0, device=dev), tf_h=2, huber_beta=2.5,
                        abduct_loss_weight=spec['abduct_loss_weight'],
                    ) / 4.0
                l_eager.backward()
                l_eager_v = float(l_eager.item())
                g_eager = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

                cg = CUDAGraphTrainerAbductS65L(
                    m, b_val, grad_accum=4, huber_beta=2.5,
                    abduct_loss_weight=spec['abduct_loss_weight'], use_bf16=True,
                )
                cg.zero_grad()
                l_cg_v = cg.micro_step(b_val, step=1, tf_h=2)
                g_cg = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
                cg_loss_diff = abs(l_eager_v - l_cg_v)
                cg_grad_diff = max(float((g_eager[k] - g_cg[k]).abs().max().item()) for k in g_eager.keys())
                assert math.isfinite(l_cg_v) and cg_loss_diff < 5e-3, f'{arm_name}: CG loss diff {cg_loss_diff} ({l_eager_v} vs {l_cg_v})'
                assert cg_grad_diff < 2e-2, f'{arm_name}: CG grad diff {cg_grad_diff}'
                del cg
            finally:
                m.contact_dropout = orig_cd_cg

        # 6. Verify strict online prospective whitelist rejects phys_params & future ground truth,
        #    AND end-to-end `(pose, proprio, e_prob)` compatibility with `compute_decomposed_metrics_s63` across all 8 domains!
        pm_nom_chk, ep_nom_chk = predict_whatif_prospective_strict_s65l(m, val_nom_tiny, dev, bs=4)
        pm_pid_chk, ep_pid_chk = predict_whatif_prospective_strict_s65l(m, val_pid_tiny, dev, bs=4)
        for dom_k in OFFICIAL_DOMAINS_S54:
            for pm_d, ep_d in ((pm_nom_chk, ep_nom_chk), (pm_pid_chk, ep_pid_chk)):
                tup = pm_d[dom_k]
                assert isinstance(tup, tuple) and len(tup) == 3, f'Expected 3-tuple (pose, pro, ep), got {type(tup)}'
                assert tup[0].shape[0] == 4 and tup[1].shape[0] == 4 and tup[2].shape[0] == 4
                assert torch.equal(tup[2], ep_d[dom_k])
        vr_nom_chk = compute_decomposed_metrics_s63(arm_name, val_nom_tiny, pm_nom_chk)
        vr_pid_chk = compute_decomposed_metrics_s63(arm_name, val_pid_tiny, pm_pid_chk)
        for vr_c in (vr_nom_chk, vr_pid_chk):
            assert math.isfinite(float(vr_c['summary']['H1']['Passive_PosEff_R2']))
            assert math.isfinite(float(vr_c['summary']['H5']['Passive_PosEff_R2']))
            assert math.isfinite(float(vr_c['summary']['H1']['Passive_PosDisp_R2']))

        report['arms'][arm_name] = dict(
            base_variant=spec['base_variant'],
            abduct_loss_weight=float(spec['abduct_loss_weight']),
            train_hist_drop_prob=float(cfg['train_hist_drop_prob']),
            use_dom_emb=bool(cfg['use_dom_emb']),
            n_params=int(sum(p.numel() for p in m.parameters())),
            init_sha256=init_sha,
            prior_g_parity_err=prior_g_parity_err,
            prior_g_z_sens=prior_g_z_sens,
            root_cache_preservation_exact=True,
            z_con_factual_update_max=z_con_upd,
            prior_g_factual_update_max=pg_upd,
            prospective_future_leak=prosp_fut_leak,
            cross_branch_factual_response=cb_fact_resp,
            init_total_loss=float(loss_tot.item()),
            grad_norm=gnorm,
            zero_shortcut_prospective=z_prosp_diff,
            zero_shortcut_cross_branch=z_cb_diff,
            cudagraph_loss_diff=cg_loss_diff,
            cudagraph_grad_max_diff=cg_grad_diff,
            prospective_whitelist_verified=True,
            abduct_grad_check=abd_grad_check,
        )
        del m
        torch.cuda.empty_cache()

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=verify_ecc_p, context='ws3_verify_end',
    )
    report['ecc_trace'] = ecc_trace
    report['all_checks_pass'] = True
    out_p = RES_S65L / 'verify_workstream3_abduct_s65l.json'
    dump_strict_json(out_p, report)
    print(f'[VERIFY-WS3-S65L] ALL PASS -> {out_p}', flush=True)
    return report


def train_arm_s65l(
    arm_name: str,
    seed: int = 6501,
    bs_per_dom: int = 4,
    grad_accum: int = 4,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    eval_every: int = 1000,
    steps_override: int = None,
    device: str = 'cuda:0',
    gpu_uuid: str = None,
    use_cudagraph: bool = True,
):
    assert arm_name in ARMS_S65L, f'Unknown arm_name={arm_name}'
    spec = ARMS_S65L[arm_name]
    steps = int(steps_override) if steps_override is not None else int(spec['steps'])
    assert int(bs_per_dom) * int(grad_accum) * 8 == 128, 'eff_bs must equal 128 for fair alignment!'

    out_p = ckpt_path_s65l(arm_name, seed=seed)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    resume_p = out_p.with_suffix('.resume.pt')
    if out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps):
            print(f'[SKIP-EXISTS-S65L] {out_p} (steps={steps})', flush=True)
            return out_p

    # Record & bind ACTUAL physical CUDA GPU UUID & ECC health telemetry (aborts if GPU 8 or ECC fault!)
    dev = torch.device(device)
    ecc_p = RES_S65L / f'ecc_trace_{arm_name}_s{int(seed)}.json'
    ecc_trace = []
    ecc_start = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', step=0, ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'ws3_train_start_{arm_name}',
    )
    gpu_ref = ecc_start['uuid'] if ecc_start is not None else gpu_uuid

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    val_nom = load_split_all8_s65('val')
    val_phys_id = load_stage65g_eval_split('val_phys_id')
    pool = CompactShardPoolS65G(spec['data_regime'])
    n_train_roots = pool.total_roots()
    assert n_train_roots == 327680, f'Expected exact 5x = 327,680 roots, got {n_train_roots}!'

    model, cfg = build_model_s65l(arm_name, seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model, _ = build_model_s65l(arm_name, seed=seed, device=dev, ref_scales=ref_scales)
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

    # Deterministic, arm-aligned RNG streams so Arm 1 (+L_abduct) and Arm 2 (baseline) see identical batches/hdrop!
    rng_batch = np.random.default_rng(int(seed) + 65711)
    rng_tf = np.random.default_rng(int(seed) + 65717)
    rng_aug = np.random.default_rng(int(seed) + 65729)
    hist_drop_prob = float(cfg['train_hist_drop_prob'])
    abduct_w = float(spec['abduct_loss_weight'])
    assert abs(hist_drop_prob - 0.10) < 1e-12, f'Expected hdrop=0.10, got {hist_drop_prob}'

    sample_b, _ = pool.sample_balanced_batch(bs_per_dom, np.random.default_rng(0), dev)

    start_step = 0
    best_score, best_step, best_state, best_source = -1e9, 0, None, 'ema'
    val_curve = []
    if resume_p.exists():
        rk = torch.load(resume_p, map_location='cpu', weights_only=False)
        model.load_state_dict(rk['model_state'], strict=True)
        ema_sd = {k: v.to(dev) for k, v in rk['ema_state'].items()}
        opt.load_state_dict(rk['opt_state'])
        start_step = int(rk['step'])
        best_score = float(rk['best_score'])
        best_step = int(rk['best_step'])
        best_state = rk['best_state']
        best_source = rk['best_source']
        val_curve = list(rk['val_curve'])
        rng_batch.bit_generator.state = rk['rng_batch_state']
        rng_tf.bit_generator.state = rk['rng_tf_state']
        rng_aug.bit_generator.state = rk['rng_aug_state']
        if 'ecc_trace' in rk:
            ecc_trace = list(rk['ecc_trace']) + ecc_trace
        print(f'[RESUME-S65L] {arm_name} resuming from step {start_step}/{steps}', flush=True)

    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerAbductS65L(
            model, sample_b, grad_accum=grad_accum, huber_beta=huber_beta,
            abduct_loss_weight=abduct_w, use_bf16=True,
        )
        cg_capture_sec = time.monotonic() - tc0

    t0 = time.monotonic()
    print(
        f'[TRAIN-S65L] {arm_name} (base={spec["base_variant"]}, dom_emb={cfg["use_dom_emb"]}, '
        f'hdrop={hist_drop_prob}, L_abduct_w={abduct_w}, N_roots={n_train_roots:,}, params={n_params:,}, '
        f'cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) steps={start_step}->{steps} eff_bs=128 '
        f'seed={seed} init_sha={init_sha[:12]} gpu={gpu_ref}',
        flush=True,
    )

    def _sel_score(vr_nom, vr_pid):
        h1, h5 = vr_nom['summary']['H1'], vr_nom['summary']['H5']
        s_nom = 0.55 * float(h1['Passive_PosEff_R2']) + 0.35 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])
        p1, p5 = vr_pid['summary']['H1'], vr_pid['summary']['H5']
        s_pid = 0.55 * float(p1['Passive_PosEff_R2']) + 0.35 * float(p5['Passive_PosEff_R2']) + 0.10 * float(p1['Passive_PosDisp_R2'])
        return 0.5 * s_nom + 0.5 * s_pid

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
        for _ga in range(int(grad_accum)):
            b, _ = pool.sample_balanced_batch(bs_per_dom, rng_batch, dev)
            b = _apply_persistent_gain_aug_s65f(b, prob=0.0, rng=rng_aug, hist_drop_prob=hist_drop_prob)
            tf_h = int(rng_tf.integers(1, 4))
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                sr = min(1.0, max(0.0, (st - 600.0) / 1000.0))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    loss = compute_total_loss_s65l(
                        model, b, torch.tensor(0.25, device=dev), torch.tensor(0.0, device=dev),
                        torch.tensor(sr, device=dev), tf_h=tf_h, huber_beta=huber_beta,
                        abduct_loss_weight=abduct_w,
                    ) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if (not math.isfinite(loss_acc)) or (not torch.isfinite(gnorm)):
            raise FloatingPointError(f'Non-finite loss/grad on {arm_name} @{st}: loss={loss_acc}, gnorm={float(gnorm)}')
        opt.step()
        eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
        _update_ema(ema_sd, model, decay=eff_decay)

        if st == start_step + 1 or st % 250 == 0:
            done_st = st - start_step
            dt = time.monotonic() - t0
            print(f'  [{arm_name}] step={st:5d}/{steps} loss={loss_acc:.4f} gnorm={float(gnorm):.3f} lr={lr*mult:.2e} ({dt/done_st:.3f}s/step)', flush=True)

        if st % int(eval_every) == 0 or st == int(steps):
            # Strictly whitelisted prospective online validation (ONLY pre-root H_t; ZERO phys_params/OOD/ExpB!)
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_prospective_strict_s65l(ema_eval_model, val_nom, dev)
            vr_e_nom = compute_decomposed_metrics_s63(arm_name, val_nom, pm_e)
            pm_ep, _ = predict_whatif_prospective_strict_s65l(ema_eval_model, val_phys_id, dev)
            vr_e_pid = compute_decomposed_metrics_s63(arm_name, val_phys_id, pm_ep)

            model.eval()
            pm_r, _ = predict_whatif_prospective_strict_s65l(model, val_nom, dev)
            vr_r_nom = compute_decomposed_metrics_s63(arm_name, val_nom, pm_r)
            pm_rp, _ = predict_whatif_prospective_strict_s65l(model, val_phys_id, dev)
            vr_r_pid = compute_decomposed_metrics_s63(arm_name, val_phys_id, pm_rp)
            model.train()

            sc_e = _sel_score(vr_e_nom, vr_e_pid)
            sc_r = _sel_score(vr_r_nom, vr_r_pid)
            use_ema_win = (sc_e >= sc_r)
            sc_cur = sc_e if use_ema_win else sc_r
            vr_n = vr_e_nom if use_ema_win else vr_r_nom
            vr_p = vr_e_pid if use_ema_win else vr_r_pid

            h1n, h5n = vr_n['summary']['H1'], vr_n['summary']['H5']
            pid_h1 = float(vr_p['summary']['H1']['Passive_PosEff_R2'])
            pid_h5 = float(vr_p['summary']['H5']['Passive_PosEff_R2'])
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                nom_h1_pe=float(h1n['Passive_PosEff_R2']), nom_h5_pe=float(h5n['Passive_PosEff_R2']),
                nom_h1_pd=float(h1n['Passive_PosDisp_R2']),
                phys_id_h1_pe=pid_h1, phys_id_h5_pe=pid_h5,
            ))
            print(
                f'  [VAL-S65L {arm_name} @{st:5d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'Nom H1/H5={h1n["Passive_PosEff_R2"]*100:+6.2f}%/{h5n["Passive_PosEff_R2"]*100:+6.2f}% '
                f'| PhysID H1/H5={pid_h1*100:+5.2f}%/{pid_h5*100:+5.2f}%',
                flush=True,
            )
            if sc_cur > best_score:
                best_score, best_step = sc_cur, st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

        if st % 2000 == 0 and st < int(steps):
            resolve_and_assert_cuda_gpu_s65l(
                dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                anomaly_save_path=ecc_p, context=f'ws3_train_ckpt_{arm_name}_st{st}',
            )
            tmp_r = resume_p.with_suffix('.tmp')
            torch.save(dict(
                step=st, model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                ema_state={k: v.detach().cpu() for k, v in ema_sd.items()},
                opt_state=opt.state_dict(), best_score=best_score, best_step=best_step,
                best_state=best_state, best_source=best_source, val_curve=val_curve,
                rng_batch_state=rng_batch.bit_generator.state, rng_tf_state=rng_tf.bit_generator.state,
                rng_aug_state=rng_aug.bit_generator.state, ecc_trace=ecc_trace,
            ), tmp_r)
            os.replace(tmp_r, resume_p)

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', step=int(steps), ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'ws3_train_end_{arm_name}',
    )

    wall_sec = float(time.monotonic() - t0)
    # Persist final ECC trace atomically BEFORE publishing final checkpoint so checkpoint never outruns ECC record
    ecc_p = RES_S65L / f'ecc_trace_{arm_name}_s{int(seed)}.json'
    ecc_tmp = ecc_p.with_name(f'{ecc_p.name}.pid{os.getpid()}.tmp')
    from whatif.stage62.official_rewards_s62 import sanitize_strict_json
    ecc_payload = sanitize_strict_json(dict(arm_name=arm_name, seed=int(seed), gpu_ref=gpu_ref, ecc_trace=ecc_trace))
    ecc_tmp.write_text(json.dumps(ecc_payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(ecc_tmp, ecc_p)

    tmp_p = out_p.with_suffix('.pt.tmp')
    torch.save(dict(
        arm_name=arm_name,
        spec=spec,
        model_cfg=cfg,
        state_dict=best_state,
        final_step_state_dict={k: v.detach().cpu().clone() for k, v in ema_sd.items()},
        init_sha256=init_sha,
        n_params=n_params,
        n_train_roots=n_train_roots,
        seed=int(seed),
        steps=int(steps),
        actual_optimizer_updates=int(steps),
        eff_bs=128,
        abduct_loss_weight=abduct_w,
        train_hist_drop_prob=hist_drop_prob,
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        wall_sec=wall_sec,
        val_curve=val_curve,
        ecc_trace=ecc_trace,
    ), tmp_p)
    os.replace(tmp_p, out_p)
    if resume_p.exists():
        resume_p.unlink()
    print(f'[SAVED-S65L] {out_p} (best@{best_step}, {wall_sec:.1f}s)', flush=True)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['verify', 'train'])
    ap.add_argument('--arm', default='b1_nodom_hdrop_5xphys_20k_abduct', choices=list(ARMS_S65L.keys()))
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--bs-per-dom', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--steps-override', type=int, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_workstream3_s65l(device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    else:
        train_arm_s65l(
            args.arm, seed=args.seed, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
            eval_every=args.eval_every, steps_override=args.steps_override,
            device=args.device, gpu_uuid=args.gpu_uuid, use_cudagraph=(not args.no_cudagraph),
        )


if __name__ == '__main__':
    main()
