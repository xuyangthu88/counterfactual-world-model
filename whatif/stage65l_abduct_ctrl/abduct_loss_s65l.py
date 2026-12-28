"""Stage 65l Cross-Branch Physical Abduction (`L_abduct`) & Consistent `prior_g` Recomputation.

Implements the exact cross-branch factual-conditioned physical abduction loss requested for
`b1_no_dom_emb_hdrop` on 5x physical randomization data (327,680 roots = 40,960/domain x 8):

    z^{(f)} = A_theta(H_t, a_f, s_{t+1}^f)
    L_abduct = E_{b != f} [ ell( s_hat_{t+1}^b, s_{t+1}^b ) ]

where s_hat_{t+1}^b = F_theta(s_t, a_b, z^{(f)}, G_t^{(b)}) with:
  1. Strict separation between online prospective abduction `Abduct_theta(H_t)` (used during all
     online prospective training terms and all standard prospective evaluations) and post-hoc
     cross-branch abduction `A_theta(H_t, a_f, s_{t+1}^f)` (used strictly inside `L_abduct` and
     explicitly labeled post-hoc cross-branch evaluation).
  2. Strict exclusion of factual branch `f` from the unobserved targets `b != f`:
       UNOBS_BRANCH_IDX = [[1, 2], [0, 2], [0, 1]]  (assert f not in UNOBS_BRANCH_IDX[f]).
  3. Exact root-cache surgery with zero post-hoc kinematic leakage:
       - Keep `h_kin0`, `h_con0`, `v_carry0`, `a_hist_last`, `dom_emb_bn`, `m_kin`, `m_contact`
         strictly from root time `t` (`cache_pre`).
       - Replace ONLY `(z_kin, z_con)` with post-hoc abducted `(z_kin^{(f)}, z_con^{(f)})`.
       - Consistently recompute `prior_g^{(f)}` at root `x_t` via `recompute_prior_g_s65l`
         (differentiably, matching `AblationWhatIfB1S65F.abduct_cached` bit-for-bit!).
  4. Zero-shortcut invariant preserved identically on BOTH prospective (`forward_batch`) and
     post-hoc cross-branch (`rollout_cross_branch_given_f_s65l`) paths: zeroing `edge_gate`
     yields exact `0.0` passive-object counterfactual difference across branches!
"""
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.official_py310_worker_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import BLOCK_STEPS_S57, extract_attr_s57
from whatif.stage60.whatif_v84_s60 import _robust_sq_vec
from whatif.stage65.whatif_v92_s65 import (
    _se2_edge_basis,
    _world_to_se2,
    compute_whatif_v92_loss,
)
from whatif.stage65f.b1_ablations_s65f import AblationWhatIfB1S65F

# Strict online prospective model-input whitelist: NEVER allows `phys_params`, `ent_fut`, `pro_fut`, or `gt_contact_fut`!
PROSPECTIVE_INPUT_WHITELIST_S65L = (
    'ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid',
    'a_node_seq', 'role', 'parts', 'part_mask', 'domain_id',
)

# For K=3 branches sharing the same root & physics, exact unobserved branch indices b != f:
UNOBS_BRANCH_IDX_K3 = ((1, 2), (0, 2), (0, 1))
for _f_i, _bs in enumerate(UNOBS_BRANCH_IDX_K3):
    assert _f_i not in _bs and len(_bs) == 2 and len(set(_bs)) == 2


@torch.no_grad()
def predict_whatif_prospective_strict_s65l(
    model,
    split_dict: dict,
    device: torch.device,
    bs: int = 64,
    gate_soft: float = 0.25,
) -> Tuple[dict, dict]:
    """Strictly whitelisted online prospective rollout (pre-root `H_t` ONLY; ZERO `phys_params` or future tensors!).

    Matches the `pred_map[dom] = (pose, proprio, e_prob)` contract expected by `compute_decomposed_metrics_s63`
    (matching `predict_whatif_v92_split`) while strictly enforcing data-privilege isolation
    (`assert 'phys_params' not in b` and no future target keys in model batch).
    """
    model.eval()
    pred_map, ep_map = {}, {}
    for dom, d in split_dict.items():
        n = int(len(d['domain_id']))
        ps, prs, eps = [], [], []
        for lo in range(0, n, int(bs)):
            hi = min(n, lo + int(bs))
            b = {k: d[k][lo:hi].to(device) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d}
            assert 'phys_params' not in b and 'ent_fut' not in b and 'pro_fut' not in b and 'gt_contact_fut' not in b
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = model.forward_batch(b, gate_soft=gate_soft, gate_warmup=False, return_inv=False)
            ps.append(out['pose'].float().cpu())
            prs.append(out['proprio'].float().cpu())
            eps.append(out['e_prob'].float().cpu())
        p_cat = torch.cat(ps, dim=0)
        pr_cat = torch.cat(prs, dim=0)
        ep_cat = torch.cat(eps, dim=0)
        pred_map[dom] = (p_cat, pr_cat, ep_cat)
        ep_map[dom] = ep_cat
    return pred_map, ep_map


@torch.no_grad()
def predict_whatif_contact_strict_s65l(
    model,
    split_dict: dict,
    device: torch.device,
    gate_soft: float = 0.25,
    bs: int = 64,
) -> dict:
    """Strictly whitelisted online contact-matrix prediction (`ep_mean`, `ep_max`) with ZERO `phys_params`/future keys."""
    model.eval()
    out_map = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        ep_m_l, ep_x_l = [], []
        for lo in range(0, n, int(bs)):
            hi = min(n, lo + int(bs))
            b = {k: d[k][lo:hi].to(device) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d}
            assert 'phys_params' not in b and 'ent_fut' not in b and 'gt_contact_fut' not in b
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = model.forward_batch(b, gate_soft=gate_soft, gate_warmup=False, return_inv=False)
            ep_m_l.append(out['e_prob'].float().cpu())
            ep_x_l.append((out['e_prob_max'] if 'e_prob_max' in out else out['e_prob']).float().cpu())
        out_map[dom] = dict(ep_mean=torch.cat(ep_m_l, dim=0), ep_max=torch.cat(ep_x_l, dim=0))
    return out_map


_UNOBS_IDX_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_unobs_idx_k3(device: torch.device) -> torch.Tensor:
    t = _UNOBS_IDX_CACHE.get(device)
    if t is None:
        t = torch.tensor(UNOBS_BRANCH_IDX_K3, device=device, dtype=torch.long)
        _UNOBS_IDX_CACHE[device] = t
    return t


def recompute_prior_g_s65l(
    model,
    x_root: torch.Tensor,      # (B, N, 18)
    h_con0: torch.Tensor,      # (B, N, con_dim)
    z_con: torch.Tensor,       # (B, N, z_phys_dim)
    attr: torch.Tensor,        # (B, N, attr_full_dim)
    dom_emb_bn: torch.Tensor,  # (B, N, dom_dim)
    m_contact: torch.Tensor,   # (B, N, N)
) -> torch.Tensor:
    """Differentiable, bit-exact `prior_g` recomputation matching B1 / Stage 65f / Stage 65d / v9.2 models.

    Handles both:
      - Raw-world `rel_p / rel_v` models (`AblationWhatIfB1S65F` & `AblationWhatIfV92Tier` with `use_eng_geom=False`), and
      - SE(2)-rotated `rel_p_q / rel_v_q` models (`PureNeuralSCMWhatIfV92` & `use_eng_geom=True`).
    Returns exact zeros if `prior_graph_head is None` or `use_prior_graph is False`.
    """
    b, n, _ = x_root.shape
    use_prior = bool(getattr(model, 'use_prior_graph', True))
    use_graph = bool(getattr(model, 'use_graph', True))
    if (not use_prior) or (not use_graph) or getattr(model, 'prior_graph_head', None) is None:
        return x_root.new_zeros((b, n, n))

    role = attr[..., :ROLE_DIM_S57]
    pos = x_root[:, :, 0:3]
    vel = x_root[:, :, 9:12]
    rel_p = pos[:, None, :, :] - pos[:, :, None, :]
    rel_v = vel[:, None, :, :] - vel[:, :, None, :]
    dist = (rel_p * rel_p).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
    speed = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
    closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist + 0.05)

    use_eng = bool(getattr(model, 'use_eng_geom', not isinstance(model, AblationWhatIfB1S65F)))
    if use_eng:
        er_x, er_y = _se2_edge_basis(rel_p, rel_v)
        rel_p_f = _world_to_se2(rel_p, er_x, er_y)
        rel_v_f = _world_to_se2(rel_v, er_x, er_y)
    else:
        rel_p_f, rel_v_f = rel_p, rel_v

    con_dim = int(h_con0.shape[-1])
    z_dim = int(z_con.shape[-1])
    dom_dim = int(dom_emb_bn.shape[-1])

    hi = h_con0[:, :, None, :].expand(b, n, n, con_dim)
    hj = h_con0[:, None, :, :].expand(b, n, n, con_dim)
    zi = z_con[:, :, None, :].expand(b, n, n, z_dim)
    zj = z_con[:, None, :, :].expand(b, n, n, z_dim)
    ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
    rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)

    parts = [hi, hj, zi, zj, ri, rj, rel_p_f, rel_v_f, dist, speed, closing]
    if dom_dim > 0:
        parts.append(dom_emb_bn[:, :, None, :].expand(b, n, n, dom_dim))
    g_in = torch.cat(parts, dim=-1)
    return torch.sigmoid(model.prior_graph_head(g_in).squeeze(-1)) * m_contact


def abduct_posthoc_factual_cache_s65l(
    model: AblationWhatIfB1S65F,
    x_root: torch.Tensor,          # (B, N, 18)
    pro_root: torch.Tensor,        # (B, 24)
    x_fact_next: torch.Tensor,     # (B, N, 18)   -- s_{t+1}^f
    pro_fact_next: torch.Tensor,   # (B, 24)      -- p_{t+1}^f
    a_fact_blk0: torch.Tensor,     # (B, 5, N, 10)-- a_f^{(0)}
    fact_valid: torch.Tensor,      # (B,)         -- valid_step_fut[:, f, 0]
    attr: torch.Tensor,            # (B, N, attr_full_dim)
    valid: torch.Tensor,           # (B, N)
    dom_id: torch.Tensor,          # (B,)
    cache_pre: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Post-hoc factual-conditioned physical abduction `A_theta(H_t, a_f, s_{t+1}^f) -> z^{(f)}`.

    Continues the EXACT same recurrent abductor GRU (`_abduct_one_transition`) for one factual
    transition `(s_t -> s_{t+1}^f, p_t -> p_{t+1}^f, a_f)` from pre-root memory `cache_pre['mem']`.

    Strict Cache-Surgery Invariant:
      - `h_kin0`, `h_con0`, `v_carry0`, `a_hist_last`, `dom_emb_bn`, `m_kin`, `m_contact` are kept
        STRICTLY from root time `t` (`cache_pre`) so ZERO post-hoc state leaks into root kinematics!
      - ONLY `(z_kin, z_con)` are replaced by `(z_kin^{(f)}, z_con^{(f)})`.
      - `prior_g` is consistently recomputed at root `x_root` with the updated `z_con^{(f)}`!
    """
    fv_mask = fact_valid > 0.5
    fv_node = fv_mask[:, None, None]
    fv_pro = fv_mask[:, None]
    fv_act = fv_mask[:, None, None, None]
    # Strictly prevent invalid/truncated factual frames from ever entering the abductor!
    x_fact_safe = torch.where(fv_node, x_fact_next, x_root)
    pro_fact_safe = torch.where(fv_pro, pro_fact_next, pro_root)
    a_fact_safe = torch.where(fv_act, a_fact_blk0, torch.zeros_like(a_fact_blk0))

    mem_k_pre, mem_c_pre = cache_pre['mem']
    mem_k_step, mem_c_step, _, _, _, _ = model._abduct_one_transition(
        x_root, x_fact_safe, pro_root, pro_fact_safe, a_fact_safe,
        attr, valid, dom_id, cache_pre['m_contact'],
        prev_mem_kin=mem_k_pre, prev_mem_con=mem_c_pre,
        has_prev=fact_valid,
    )
    mem_k_f = torch.where(fv_node, mem_k_step, mem_k_pre)
    mem_c_f = torch.where(fv_node, mem_c_step, mem_c_pre)
    if getattr(model, 'single_abduct_gru', False):
        z_phys_f = model.z_phys_head(mem_k_f) * valid.unsqueeze(-1)
        z_kin_f = z_phys_f
        z_con_f = z_phys_f
    else:
        z_kin_f = model.z_kin_head(mem_k_f) * valid.unsqueeze(-1)
        z_con_f = model.z_con_head(mem_c_f) * valid.unsqueeze(-1)

    prior_g_f = recompute_prior_g_s65l(
        model, x_root, cache_pre['h_con0'], z_con_f, attr, cache_pre['dom_emb_bn'], cache_pre['m_contact'],
    )
    return dict(
        h_kin0=cache_pre['h_kin0'],
        h_con0=cache_pre['h_con0'],
        z_kin=z_kin_f,
        z_con=z_con_f,
        v_carry0=cache_pre['v_carry0'],
        dom_emb_bn=cache_pre['dom_emb_bn'],
        a_hist_last=cache_pre['a_hist_last'],
        m_kin=cache_pre['m_kin'],
        m_contact=cache_pre['m_contact'],
        prior_g=prior_g_f,
        # Strictly preserve pre-root `mem` so ONLY `(z_kin, z_con, prior_g)` differ from `cache_pre`!
        mem=cache_pre['mem'],
    )


def rollout_cross_branch_given_f_s65l(
    model: AblationWhatIfB1S65F,
    batch: dict,
    factual_branch: int = 0,
    horizon: int = 1,
    gate_soft=0.25,
) -> Dict[str, torch.Tensor]:
    """Post-hoc cross-branch prediction given ONE factual branch `f`, predicting ONLY unobserved `b != f`.

    Used for strictly-labeled post-hoc cross-branch evaluation (e.g., given `f=0`, evaluate unobserved
    branches `(1, 2)` — NEVER including `f=0` in targets or metrics!) and for zero-shortcut verification.
    """
    k_cnt = int(batch['a_node_seq'].shape[1])
    assert k_cnt == 3 and 0 <= int(factual_branch) < 3, f'Expected K=3 and f in {{0,1,2}}, got K={k_cnt}, f={factual_branch}'
    f_idx = int(factual_branch)
    unobs_idx = list(UNOBS_BRANCH_IDX_K3[f_idx])
    assert f_idx not in unobs_idx

    attr, valid = extract_attr_s57(batch)
    ent_h = batch['ent_hist']
    pro_h = batch['pro_hist']
    dom_id = batch['domain_id']
    v_step = batch.get('valid_step_fut', None)
    if v_step is None:
        fact_v = ent_h.new_ones((ent_h.shape[0],))
    else:
        fact_v = v_step[:, f_idx, 0].to(ent_h.dtype)

    cache_pre = model.abduct_cached(
        ent_h, pro_h, batch['act_hist_node'], attr, valid, dom_id,
        prev_mem=None, hist_valid=batch.get('hist_valid', None),
    )
    cache_f = abduct_posthoc_factual_cache_s65l(
        model,
        x_root=ent_h[:, 2],
        pro_root=pro_h[:, 2],
        x_fact_next=batch['ent_fut'][:, f_idx, 0],
        pro_fact_next=batch['pro_fut'][:, f_idx, 0],
        a_fact_blk0=batch['a_node_seq'][:, f_idx, 0],
        fact_valid=fact_v,
        attr=attr,
        valid=valid,
        dom_id=dom_id,
        cache_pre=cache_pre,
    )
    a_unobs = batch['a_node_seq'][:, unobs_idx, :int(horizon)]
    out = model.rollout_from_cache(
        ent_h[:, 2], pro_h[:, 2], a_unobs, attr, valid, dom_id, cache_f,
        gate_soft=gate_soft, gate_warmup=False, return_inv=False,
    )
    out['unobs_indices'] = unobs_idx
    out['factual_index'] = f_idx
    out['cache_pre'] = cache_pre
    out['cache_f'] = cache_f
    return out


def compute_cross_branch_abduct_loss_s65l(
    model: AblationWhatIfB1S65F,
    batch: dict,
    gate_soft_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    huber_beta: float = 2.5,
    return_parts: bool = False,
):
    """Exact cross-branch factual-conditioned abduction loss over ALL ordered pairs (f, b) with b != f:

        L_abduct = E_{f in {0,1,2}, b != f} [ ell( s_hat_{t+1}^{b | f}, s_{t+1}^b ) ]

    Properties:
      - 100% deterministic & CUDA-Graph compatible (static shapes `(B*3, 2, 1, ...)`).
      - Strictly excludes factual branch `f` from targets (`b != f`, `UNOBS_BRANCH_IDX_K3`).
      - Keeps root state `(h_kin0, h_con0, v_carry0, a_hist_last)` strictly from pre-root time `t`.
      - Recomputes `prior_g^{(f)}` consistently & differentiably using updated `z_con^{(f)}`.
      - Uses the exact same domain-balanced variance-normalized Huber loss `ell` at H=1 (`h=0`) as B1.
    """
    attr, valid = extract_attr_s57(batch)
    ent_h = batch['ent_hist']
    pro_h = batch['pro_hist']
    dom_id = batch['domain_id']
    role = batch['role']
    b_sz, k_cnt = int(batch['a_node_seq'].shape[0]), int(batch['a_node_seq'].shape[1])
    assert k_cnt == 3, f'compute_cross_branch_abduct_loss_s65l requires K=3 forked branches, got K={k_cnt}'

    # 1. Pre-root online abduction cache from H_t (gives root kinematics & pre-root GRU memory)
    cache_pre = model.abduct_cached(
        ent_h, pro_h, batch['act_hist_node'], attr, valid, dom_id,
        prev_mem=None, hist_valid=batch.get('hist_valid', None),
    )

    v_step = batch.get('valid_step_fut', None)
    v_h0 = ent_h.new_ones((b_sz, k_cnt)) if v_step is None else v_step[:, :, 0].to(ent_h.dtype)

    # 2. Vectorized post-hoc factual abduction across all f in {0, 1, 2} (batch size B*3)
    def _exp3(t: torch.Tensor) -> torch.Tensor:
        return t[:, None].expand(b_sz, 3, *t.shape[1:]).reshape(b_sz * 3, *t.shape[1:])

    x_root_3 = _exp3(ent_h[:, 2])
    pro_root_3 = _exp3(pro_h[:, 2])
    attr_3 = _exp3(attr)
    valid_3 = _exp3(valid)
    dom_3 = _exp3(dom_id)
    cache_pre_3 = dict(
        h_kin0=_exp3(cache_pre['h_kin0']),
        h_con0=_exp3(cache_pre['h_con0']),
        v_carry0=_exp3(cache_pre['v_carry0']),
        dom_emb_bn=_exp3(cache_pre['dom_emb_bn']),
        a_hist_last=_exp3(cache_pre['a_hist_last']),
        m_kin=_exp3(cache_pre['m_kin']),
        m_contact=_exp3(cache_pre['m_contact']),
        mem=(_exp3(cache_pre['mem'][0]), _exp3(cache_pre['mem'][1])),
    )

    x_fact_next_3 = batch['ent_fut'][:, :, 0].reshape(b_sz * 3, N_SLOTS_S57, STATE_DIM_S57)
    pro_fact_next_3 = batch['pro_fut'][:, :, 0].reshape(b_sz * 3, PROPRIO_DIM_S57)
    a_fact_blk0_3 = batch['a_node_seq'][:, :, 0].reshape(b_sz * 3, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
    fact_valid_3 = v_h0.reshape(b_sz * 3)

    cache_f_3 = abduct_posthoc_factual_cache_s65l(
        model,
        x_root=x_root_3,
        pro_root=pro_root_3,
        x_fact_next=x_fact_next_3,
        pro_fact_next=pro_fact_next_3,
        a_fact_blk0=a_fact_blk0_3,
        fact_valid=fact_valid_3,
        attr=attr_3,
        valid=valid_3,
        dom_id=dom_3,
        cache_pre=cache_pre_3,
    )

    # 3. Roll out ONLY unobserved branches b != f for 1 block (s_{t+1}^b)
    # Use pre-cached device index tensor (zero H2D copy inside CUDA graph capture!)
    unobs_idx = _get_unobs_idx_k3(ent_h.device)  # (3, 2)
    a_unobs = batch['a_node_seq'][:, unobs_idx, 0:1]  # (B, 3, 2, 1, 5, N, 10)
    a_unobs_3 = a_unobs.reshape(b_sz * 3, 2, 1, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)

    out_unobs = model.rollout_from_cache(
        x_root_3, pro_root_3, a_unobs_3, attr_3, valid_3, dom_3, cache_f_3,
        gate_soft=gate_soft_t, gate_warmup=False, return_inv=False,
    )
    # Reshape to (B, 6, N, 18) and (B, 6, 24) over all 6 ordered pairs (f, b), b != f
    pose_hat = out_unobs['pose'][:, :, 0].reshape(b_sz, 6, N_SLOTS_S57, STATE_DIM_S57)
    pro_hat = out_unobs['proprio'][:, :, 0].reshape(b_sz, 6, PROPRIO_DIM_S57)

    pose_true = batch['ent_fut'][:, unobs_idx, 0].reshape(b_sz, 6, N_SLOTS_S57, STATE_DIM_S57)
    pro_true = batch['pro_fut'][:, unobs_idx, 0].reshape(b_sz, 6, PROPRIO_DIM_S57)

    # Valid iff BOTH factual branch f (block 0) and unobserved branch b (block 0) are valid
    v_fb = (v_h0[:, :, None] * v_h0[:, unobs_idx]).reshape(b_sz, 6)  # (B, 6)
    v_fb_4d = v_fb[:, :, None, None]

    # 4. Domain-balanced variance-normalized Huber loss ell(s_hat_{t+1}^b, s_{t+1}^b) at H=1 (h=0)
    is_obj = (role[:, :, 0] > 0.5).to(pose_hat.dtype)
    is_ee = (role[:, :, 1] > 0.5).to(pose_hat.dtype)
    has_pro = (role[:, 6, 3] > 0.5).to(pose_hat.dtype)

    sc_ctrl_h0 = model.scale_ctrl_h[dom_id, 0][:, None, None, :]  # (B, 1, 1, 18)
    sc_dyn_h0 = model.scale_dyn_h[dom_id, 0][:, None, None, :]    # (B, 1, 1, 18)
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, :]        # (B, 1, 1, 18)
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, :]          # (B, 1, 1, 18)
    pro_sd = model.pro_std[dom_id][:, None, :]                    # (B, 1, 24)
    cw = model._loss_cw.to(pose_hat.dtype).view(1, 1, 1, STATE_DIM_S57)
    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_hat.dtype)

    def _dom_weighted_mean(val_t: torch.Tensor, wt_t: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, val_t.ndim))
        num_b = (val_t * wt_t).sum(dim=dims)
        den_b = wt_t.sum(dim=dims)
        dom_num = (num_b[:, None] * dom_oh).sum(dim=0)
        dom_den = (den_b[:, None] * dom_oh).sum(dim=0)
        has_d = (dom_den > 1e-6).to(val_t.dtype)
        return ((dom_num / dom_den.clamp_min(1e-6)) * has_d).sum() / has_d.sum().clamp_min(1.0)

    err = pose_hat - pose_true
    w_ee = is_ee[:, None, :, None] * cw * cm_ctrl * v_fb_4d
    w_obj = is_obj[:, None, :, None] * cw * cm_dyn * v_fb_4d
    w_pos_obj = is_obj[:, None, :, None] * cm_dyn[..., :3] * v_fb_4d
    w_pro = (has_pro[:, None, None] * v_fb[:, :, None]).expand_as(pro_hat)

    l_abd_ctrl = _dom_weighted_mean(_robust_sq_vec(err / sc_ctrl_h0, beta=huber_beta), w_ee)
    l_abd_dyn = _dom_weighted_mean(_robust_sq_vec(err / sc_dyn_h0, beta=huber_beta), w_obj)
    l_abd_pos_dyn = _dom_weighted_mean(_robust_sq_vec(err[..., :3] / sc_dyn_h0[..., :3], beta=huber_beta), w_pos_obj)
    l_abd_pro = _dom_weighted_mean(_robust_sq_vec((pro_hat - pro_true) / pro_sd, beta=huber_beta), w_pro)

    # Gentle sparsity regularization on recomputed `prior_g^{(f)}` (matches B1's `prior_g` scale)
    if model.use_prior_graph:
        prior_g_f = cache_f_3['prior_g'].reshape(b_sz, 3, N_SLOTS_S57, N_SLOTS_S57)
        mc_4d = cache_pre['m_contact'][:, None] * v_h0[:, :, None, None]
        gp_num_b = (prior_g_f * mc_4d).sum(dim=(1, 2, 3))
        gp_den_b = mc_4d.sum(dim=(1, 2, 3))
        d_gp_den = (gp_den_b[:, None] * dom_oh).sum(dim=0)
        has_gp = (d_gp_den > 1e-6).to(pose_hat.dtype)
        m_gp_d = (gp_num_b[:, None] * dom_oh).sum(dim=0) / d_gp_den.clamp_min(1.0)
        gp_pen = (m_gp_d * has_gp).sum() / has_gp.sum().clamp_min(1.0)
        gp_l2 = (prior_g_f.pow(2) * mc_4d).sum() / mc_4d.sum().clamp_min(1.0)
        l_abd_prior_sp = sp_ramp_t * 0.004 * gp_pen + 1e-4 * gp_l2
    else:
        l_abd_prior_sp = pose_hat.new_zeros(())

    # Pure cross-branch prediction loss L_abduct_pred = E_{b != f}[ell(s_hat_{t+1}^b, s_{t+1}^b)]
    l_abduct_pred = (
        1.5 * l_abd_ctrl
        + 2.5 * l_abd_dyn
        + 4.0 * l_abd_pos_dyn
        + 1.5 * l_abd_pro
    )
    # Combined cross-branch abduction objective = prediction loss + prior_g^{(f)} sparsity regularizer
    l_abduct = l_abduct_pred + l_abd_prior_sp
    if return_parts:
        return l_abduct, dict(
            l_abd_ctrl=l_abd_ctrl,
            l_abd_dyn=l_abd_dyn,
            l_abd_pos_dyn=l_abd_pos_dyn,
            l_abd_pro=l_abd_pro,
            l_abduct_pred=l_abduct_pred,
            l_abd_prior_sp=l_abd_prior_sp,
            l_abduct=l_abduct,
        )
    return l_abduct


def compute_total_loss_s65l(
    model: AblationWhatIfB1S65F,
    batch: dict,
    gate_soft_t: torch.Tensor,
    gate_warmup_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    tf_h: int = 1,
    huber_beta: float = 2.5,
    abduct_loss_weight: float = 0.0,
    return_parts: bool = False,
):
    """Combined prospective B1 loss + optional cross-branch factual abduction loss `abduct_loss_weight * L_abduct`."""
    if return_parts:
        l_base, parts = compute_whatif_v92_loss(
            model, batch, gate_soft_t, gate_warmup_t, sp_ramp_t,
            tf_h=tf_h, huber_beta=huber_beta, return_parts=True,
            use_inv_loss=False, use_ms_loss=True,
        )
        if float(abduct_loss_weight) > 0.0:
            l_abd, abd_parts = compute_cross_branch_abduct_loss_s65l(
                model, batch, gate_soft_t, sp_ramp_t, huber_beta=huber_beta, return_parts=True,
            )
            parts = dict(parts, **abd_parts)
            return l_base + float(abduct_loss_weight) * l_abd, parts
        return l_base, parts

    l_base = compute_whatif_v92_loss(
        model, batch, gate_soft_t, gate_warmup_t, sp_ramp_t,
        tf_h=tf_h, huber_beta=huber_beta, return_parts=False,
        use_inv_loss=False, use_ms_loss=True,
    )
    if float(abduct_loss_weight) > 0.0:
        l_abd = compute_cross_branch_abduct_loss_s65l(
            model, batch, gate_soft_t, sp_ramp_t, huber_beta=huber_beta, return_parts=False,
        )
        return l_base + float(abduct_loss_weight) * l_abd
    return l_base
