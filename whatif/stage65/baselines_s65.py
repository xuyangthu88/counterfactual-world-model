"""Stage 65 Fixed Mixed-History-Length Paper-Aligned Baselines (`Fork-JEPA`, `LeWM`, `CF-JEPA`).

Fixes the Stage 64 Codex audit finding:
  - In mixed replay batches (e.g., `Block-CF-CAPPO` online+offline batches where rows have distinct valid history
    lengths `t_eff in {1, 2, 3}`), Stage 63 `PaperAlignedCFJEPAS63.rollout_cf` read `hist_valid[0]` for the entire
    batch, and Stage 55 `PaperAlignedJEPAS55.rollout_latents` fell back to `L=3` for the entire batch (feeding
    zero-padded frames to `t=0/1` samples).
  - Here, BOTH `rollout_jepa_grouped_s65` (used by `Fork-JEPA` & `LeWM`) and `PaperAlignedCFJEPAS65.rollout_cf`
    group indices by `t_eff in {1, 2, 3}`, run each homogeneous sub-batch with its exact prefix length `t_eff`,
    and scatter outputs back in original batch order (bit-identical to per-sample single-item rollout!).
"""
import torch

from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59
from whatif.stage63.baselines_s63 import (
    FrozenRidgeStateDecoderS63,
    PaperAlignedCFJEPAS63,
    compute_cf_jepa_factual_loss_s63,
    compute_jepa_loss_s63,
    fit_jepa_norms_s63,
    flatten_action_block,
)


def rollout_jepa_grouped_s65(
    jepa_model: PaperAlignedJEPAS59,
    obs_hist: torch.Tensor,
    act_hist_raw: torch.Tensor,
    a_seq_raw: torch.Tensor,
    obs_mask: torch.Tensor,
    dom_id: torch.Tensor,
    hist_valid=None,
):
    """Exact mixed-`hist_valid`-safe autoregressive latent rollout for `Fork-JEPA` & `LeWM`.

    Groups rows by `t_eff = clamp(sum(hist_valid > 0.5), 1, L)` so EVERY sample sees its EXACT valid prefix
    length without ever reading zero-padded dummy frames or dropping valid history!
    """
    b, k_cnt, h_len = a_seq_raw.shape[:3]
    a_hist_f = flatten_action_block(act_hist_raw)
    a_seq_f = flatten_action_block(a_seq_raw)

    if hist_valid is None:
        return jepa_model.rollout_latents(obs_hist, a_hist_f, a_seq_f, obs_mask, dom_id, hist_valid=None)

    t_lens = (hist_valid > 0.5).sum(dim=-1).clamp(1, jepa_model.history_size)
    if bool((t_lens == t_lens[0]).all().item()):
        return jepa_model.rollout_latents(obs_hist, a_hist_f, a_seq_f, obs_mask, dom_id, hist_valid=hist_valid)

    # Heterogeneous batch: group by exact `t_eff in {1, 2, ..., L}` and scatter back!
    h_seq_out = None
    h_t_out = None
    for t_val in range(1, jepa_model.history_size + 1):
        idx = torch.nonzero(t_lens == t_val, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        sub = jepa_model.rollout_latents(
            obs_hist[idx], a_hist_f[idx], a_seq_f[idx], obs_mask[idx], dom_id[idx],
            hist_valid=hist_valid[idx],
        )
        if h_seq_out is None:
            h_seq_out = sub['h_seq'].new_empty((b, k_cnt, h_len, sub['h_seq'].shape[-1]))
            h_t_out = sub['h_t'].new_empty((b, sub['h_t'].shape[-1]))
        h_seq_out[idx] = sub['h_seq']
        h_t_out[idx] = sub['h_t']
    return dict(h_seq=h_seq_out, h_t=h_t_out)


@torch.no_grad()
def decode_jepa_rollout_s65(
    jepa_model: PaperAlignedJEPAS59,
    ridge_dec: FrozenRidgeStateDecoderS63,
    obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None,
):
    ro = rollout_jepa_grouped_s65(
        jepa_model, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=hist_valid,
    )
    h_seq = ro['h_seq'].float()
    o_norm = ridge_dec(h_seq, obs_mask, dom_id)
    o_raw = jepa_model.denormalize_obs(o_norm, obs_mask, dom_id)
    return dict(h_seq=h_seq, h_t=ro['h_t'].float(), obs_seq=o_raw)


class PaperAlignedCFJEPAS65(PaperAlignedCFJEPAS63):
    """Exact CF-JEPA App. B.2–B.3 with per-sample `hist_valid` length-grouped rollout."""

    def _rollout_cf_homogeneous(
        self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id,
        t_eff: int, mode: str = 'prospective', obs_fut_b0_h1=None,
    ):
        b, k_cnt, h_len = a_seq_raw.shape[:3]
        a_hist_f = flatten_action_block(act_hist_raw)
        a_seq_f = flatten_action_block(a_seq_raw)
        z_hist = self.encode_frozen(obs_hist, obs_mask, dom_id)  # (B, 3, 84)

        u_res_z = torch.zeros((b, self.obs_dim), device=obs_hist.device, dtype=z_hist.dtype)
        if mode == 'prospective' and t_eff >= 2:
            z_prev_ctx = z_hist[:, 3 - t_eff:2]
            a_prev_ctx = a_hist_f[:, 3 - t_eff:2]
            z_hat_t = self.predict_next_z(z_prev_ctx, a_prev_ctx, obs_mask, dom_id)[:, -1]
            u_res_z = (z_hist[:, 2] - z_hat_t) * obs_mask

        bk = b * k_cnt
        z_ctx = z_hist[:, 3 - t_eff:3][:, None].expand(b, k_cnt, t_eff, self.obs_dim).reshape(bk, t_eff, self.obs_dim)
        a_h_bk = a_hist_f[:, 3 - t_eff:2][:, None].expand(b, k_cnt, t_eff - 1, self.act_block_dim).reshape(bk, t_eff - 1, self.act_block_dim)
        a_seq_bk = a_seq_f.reshape(bk, h_len, self.act_block_dim)
        om_bk = obs_mask[:, None].expand(b, k_cnt, self.obs_dim).reshape(bk, self.obs_dim)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)

        z_outs = []
        a_win_hist = a_h_bk
        for hi in range(h_len):
            a_cur = a_seq_bk[:, hi:hi + 1]
            a_win = torch.cat([a_win_hist, a_cur], dim=1) if a_win_hist.size(1) > 0 else a_cur
            z_nxt = self.predict_next_z(z_ctx, a_win, om_bk, dom_bk)[:, -1]
            if hi == 0:
                if mode == 'prospective':
                    u_bk = u_res_z[:, None].expand(b, k_cnt, self.obs_dim).reshape(bk, self.obs_dim)
                    z_nxt = z_nxt + u_bk
                elif mode == 'eq6_hindsight' and obs_fut_b0_h1 is not None:
                    z_b0_true = self.encode_frozen(obs_fut_b0_h1, obs_mask, dom_id)
                    z_nxt_bk = z_nxt.unflatten(0, (b, k_cnt))
                    u_eq6 = (z_b0_true - z_nxt_bk[:, 0]) * obs_mask
                    z_nxt = (z_nxt_bk + u_eq6[:, None, :]).reshape(bk, self.obs_dim)
            z_outs.append(z_nxt)
            z_ctx = torch.cat([z_ctx, z_nxt[:, None, :]], dim=1)[:, -self.history_size:]
            a_win_hist = a_win[:, -(self.history_size - 1):] if self.history_size > 1 else a_win[:, :0]

        z_seq = torch.stack(z_outs, dim=1).unflatten(0, (b, k_cnt))
        o_seq = self.decode_frozen(z_seq, obs_mask, dom_id)
        return dict(z_seq=z_seq, obs_seq=o_seq)

    def rollout_cf(
        self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id,
        hist_valid=None, mode: str = 'prospective', obs_fut_b0_h1=None,
    ):
        b, k_cnt, h_len = a_seq_raw.shape[:3]
        if hist_valid is None:
            return self._rollout_cf_homogeneous(
                obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id,
                t_eff=self.history_size, mode=mode, obs_fut_b0_h1=obs_fut_b0_h1,
            )

        t_lens = (hist_valid > 0.5).sum(dim=-1).clamp(1, self.history_size)
        if bool((t_lens == t_lens[0]).all().item()):
            return self._rollout_cf_homogeneous(
                obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id,
                t_eff=int(t_lens[0].item()), mode=mode, obs_fut_b0_h1=obs_fut_b0_h1,
            )

        z_out, o_out = None, None
        for t_val in range(1, self.history_size + 1):
            idx = torch.nonzero(t_lens == t_val, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            sub_b0 = obs_fut_b0_h1[idx] if obs_fut_b0_h1 is not None else None
            sub = self._rollout_cf_homogeneous(
                obs_hist[idx], act_hist_raw[idx], a_seq_raw[idx], obs_mask[idx], dom_id[idx],
                t_eff=t_val, mode=mode, obs_fut_b0_h1=sub_b0,
            )
            if z_out is None:
                z_out = sub['z_seq'].new_empty((b, k_cnt, h_len, self.obs_dim))
                o_out = sub['obs_seq'].new_empty((b, k_cnt, h_len, self.obs_dim))
            z_out[idx] = sub['z_seq']
            o_out[idx] = sub['obs_seq']
        return dict(z_seq=z_out, obs_seq=o_out)


__all__ = [
    'FrozenRidgeStateDecoderS63',
    'PaperAlignedCFJEPAS65',
    'compute_cf_jepa_factual_loss_s63',
    'compute_jepa_loss_s63',
    'decode_jepa_rollout_s65',
    'fit_jepa_norms_s63',
    'rollout_jepa_grouped_s65',
]
