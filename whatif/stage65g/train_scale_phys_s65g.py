"""Stage 65g Part 2: Controlled 5x Scaling & Passive-Object Physics-Randomization Trainer (B1 & B1-NoDomEmb).

Clean 2x2+1 Factorial Control Arms (Seed 6501, eff_bs=128, strictly preserving B1 & B1-NoDomEmb mainline;
total expanded scale = EXACTLY 5x old Stage 65 = 327,680 roots = 40,960/domain x 8 domains, NOT 1M roots!):
  - `b1_oldfixed_20k`        : B1 (`use_dom_emb=True`)  | Old Stage 65 65,536 fixed-phys | 20,000 steps
  - `b1_nodom_oldfixed_20k`  : B1 (`use_dom_emb=False`) | Old Stage 65 65,536 fixed-phys | 20,000 steps
  - `b1_oldphys_5k`          : B1 (`use_dom_emb=True`)  | Matched 65,536 (1x) phys-rand  |  5,000 steps
  - `b1_nodom_oldphys_5k`    : B1 (`use_dom_emb=False`) | Matched 65,536 (1x) phys-rand  |  5,000 steps
  - `b1_5xphys_5k`           : B1 (`use_dom_emb=True`)  | Expanded 327,680 (5x) phys-rand|  5,000 steps
  - `b1_nodom_5xphys_5k`     : B1 (`use_dom_emb=False`) | Expanded 327,680 (5x) phys-rand|  5,000 steps
  - `b1_5xphys_20k`          : B1 (`use_dom_emb=True`)  | Expanded 327,680 (5x) phys-rand| 20,000 steps
  - `b1_nodom_5xphys_20k`    : B1 (`use_dom_emb=False`) | Expanded 327,680 (5x) phys-rand| 20,000 steps

Strict Invariants:
  - Imports `AblationWhatIfB1S65F` & `CUDAGraphTrainerB1S65F` READ-ONLY from `whatif/stage65f/b1_ablations_s65f.py`.
  - Passive-object `phys_params` are NEVER passed into any model (`assert 'phys_params' not in batch`).
  - Early stopping uses ONLY nominal Stage 65 `val` + Stage 65g `val_phys_id` (NEVER touches `val_phys_ood`,
    `test`, `test_phys_id`, `test_phys_ood`, or frozen Experiment B v2!).
  - Supports clean checkpoint resumption every 2,000 steps.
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
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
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
from whatif.stage65f.b1_ablations_s65f import (
    AblationWhatIfB1S65F,
    B1_BASE_CFG_S65F,
    CUDAGraphTrainerB1S65F,
    _state_dict_sha256,
)
from whatif.stage65g.collect_physrand_1m_s65g import (
    DATA_S65G,
    MATCHED_65K_PER_DOM_S65G,
    OLD_TRAIN_ROOTS_TOTAL_S65,
    RES_S65G,
    SHARDS_PER_DOM_S65G,
    TRAIN_5X_PER_DOM_S65G,
    TRAIN_5X_TOTAL_S65G,
    raw_actions_to_node_torch_s65g,
)

# Clean specification of all Stage 65g Part 2 factorial control arms (5x total = 327,680 roots!)
SCALE_ARMS_S65G = {
    'b1_oldfixed_20k':       dict(use_dom_emb=True,  data_regime='old_fixed_65k', steps=20000),
    'b1_nodom_oldfixed_20k': dict(use_dom_emb=False, data_regime='old_fixed_65k', steps=20000),
    'b1_oldphys_5k':         dict(use_dom_emb=True,  data_regime='old_phys_65k',  steps=5000),
    'b1_nodom_oldphys_5k':   dict(use_dom_emb=False, data_regime='old_phys_65k',  steps=5000),
    'b1_5xphys_5k':          dict(use_dom_emb=True,  data_regime='phys_5x',       steps=5000),
    'b1_nodom_5xphys_5k':    dict(use_dom_emb=False, data_regime='phys_5x',       steps=5000),
    'b1_5xphys_20k':         dict(use_dom_emb=True,  data_regime='phys_5x',       steps=20000),
    'b1_nodom_5xphys_20k':   dict(use_dom_emb=False, data_regime='phys_5x',       steps=20000),
}


def ckpt_path_s65g(arm_name: str, seed: int = 6501) -> Path:
    return RES_S65G / 'checkpoints' / f'wm_s65g_{arm_name}_s{int(seed)}.pt'


class CompactShardPoolS65G:
    """In-memory multi-shard compact pool (~4.3 GB RAM for 5x = 327,680 roots) with O(1) balanced batch sampling
    and on-the-fly vectorized `a_raw_seq -> a_node_seq` expansion (strictly NEVER exposing `phys_params`!).
    Enforces exact 1x (65,536) or 5x (327,680) totals from `data/stage65g/train_5x/` — NEVER trains on 1M!
    """

    def __init__(self, data_regime: str):
        assert data_regime in ('old_phys_65k', 'phys_5x'), (
            f'Unsupported data_regime={data_regime!r}; 1M regime is disabled (use old_phys_65k or phys_5x).'
        )
        self.data_regime = data_regime
        self.dom_data = {}
        train_dir = DATA_S65G / 'train_5x'
        for dom in OFFICIAL_DOMAINS_S54:
            if data_regime == 'old_phys_65k':
                sh0 = torch.load(train_dir / f'{dom}_shard0.pt', map_location='cpu', weights_only=False)
                n_take = int(MATCHED_65K_PER_DOM_S65G)
                assert int(sh0['n_roots']) >= n_take, f'{dom}: shard0 has only {sh0["n_roots"]} < {n_take} roots'
                d = {
                    'domain': dom,
                    'domain_id': int(sh0['domain_id']),
                    'role': sh0['role'].float(),
                    'parts': sh0['parts'].float(),
                    'part_mask': sh0['part_mask'].float(),
                    'n_roots': n_take,
                }
                for k in ('ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid', 'a_raw_seq', 'ent_fut', 'pro_fut', 'valid_step_fut'):
                    d[k] = sh0[k][:n_take].clone()
                self.dom_data[dom] = d
            else:
                shards = [
                    torch.load(train_dir / f'{dom}_shard{i}.pt', map_location='cpu', weights_only=False)
                    for i in range(SHARDS_PER_DOM_S65G)
                ]
                dom_n = int(sum(int(sh['n_roots']) for sh in shards))
                assert dom_n == int(TRAIN_5X_PER_DOM_S65G), (
                    f'{dom}: expected exact 5x ({TRAIN_5X_PER_DOM_S65G}) roots, got {dom_n}!'
                )
                d = {
                    'domain': dom,
                    'domain_id': int(shards[0]['domain_id']),
                    'role': shards[0]['role'].float(),
                    'parts': shards[0]['parts'].float(),
                    'part_mask': shards[0]['part_mask'].float(),
                    'n_roots': dom_n,
                }
                for k in ('ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid', 'a_raw_seq', 'ent_fut', 'pro_fut', 'valid_step_fut'):
                    d[k] = torch.cat([sh[k] for sh in shards], dim=0)
                self.dom_data[dom] = d

        expected_tot = int(OLD_TRAIN_ROOTS_TOTAL_S65) if data_regime == 'old_phys_65k' else int(TRAIN_5X_TOTAL_S65G)
        assert self.total_roots() == expected_tot, (
            f'Pool total roots mismatch for {data_regime}: got {self.total_roots()}, expected {expected_tot}!'
        )

    def total_roots(self) -> int:
        return int(sum(d['n_roots'] for d in self.dom_data.values()))

    def sample_balanced_batch(self, bs_per_dom: int, rng: np.random.Generator, device: torch.device):
        parts = {k: [] for k in BATCH_TRAIN_KEYS_S65}
        idx_log = []
        for dom in OFFICIAL_DOMAINS_S54:
            d = self.dom_data[dom]
            n = d['n_roots']
            idx = rng.integers(0, n, size=int(bs_per_dom))
            idx_t = torch.from_numpy(idx).long()
            idx_log.append(idx.tolist())

            eh = d['ent_hist'][idx_t].float()
            ph = d['pro_hist'][idx_t].float()
            ahr = d['act_hist_raw'][idx_t].float()
            hv = d['hist_valid'][idx_t].float()
            ars = d['a_raw_seq'][idx_t].float()
            ef = d['ent_fut'][idx_t].float()
            pf = d['pro_fut'][idx_t].float()
            vsf = d['valid_step_fut'][idx_t].float()

            ahn = raw_actions_to_node_torch_s65g(dom, ahr)
            ans = raw_actions_to_node_torch_s65g(dom, ars)
            role = d['role'][None].expand(bs_per_dom, -1, -1)
            pts = d['parts'][None].expand(bs_per_dom, -1, -1, -1)
            pmk = d['part_mask'][None].expand(bs_per_dom, -1, -1)
            did = torch.full((bs_per_dom,), int(d['domain_id']), dtype=torch.long)

            parts['ent_hist'].append(eh)
            parts['pro_hist'].append(ph)
            parts['act_hist_node'].append(ahn)
            parts['hist_valid'].append(hv)
            parts['a_node_seq'].append(ans)
            parts['ent_fut'].append(ef)
            parts['pro_fut'].append(pf)
            parts['valid_step_fut'].append(vsf)
            parts['role'].append(role)
            parts['parts'].append(pts)
            parts['part_mask'].append(pmk)
            parts['domain_id'].append(did)

        batch = {k: torch.cat(parts[k], dim=0).to(device, non_blocking=True) for k in BATCH_TRAIN_KEYS_S65}
        assert 'phys_params' not in batch, 'SAFETY VIOLATION: phys_params must NEVER enter model batch!'
        return batch, idx_log


def load_stage65g_eval_split(split_name: str) -> dict:
    assert split_name in ('val_phys_id', 'val_phys_ood', 'test_phys_id', 'test_phys_ood')
    eval_dir = DATA_S65G / 'eval_splits'
    return {
        dom: torch.load(eval_dir / f'{dom}_{split_name}.pt', map_location='cpu', weights_only=False)
        for dom in OFFICIAL_DOMAINS_S54
    }


def build_b1_model_s65g(use_dom_emb: bool, seed: int, device, ref_scales: dict):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(B1_BASE_CFG_S65F, use_dom_emb=bool(use_dom_emb))
    model = AblationWhatIfB1S65F(**cfg).to(device)
    model.load_scales_from_ref(ref_scales)
    if not use_dom_emb:
        assert model.dom_emb is None and not any('dom_emb' in k for k in model.state_dict().keys())
    return model, cfg


def train_scale_arm_s65g(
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
    use_cudagraph: bool = True,
):
    assert arm_name in SCALE_ARMS_S65G, f'Unknown arm_name={arm_name}'
    spec = SCALE_ARMS_S65G[arm_name]
    steps = int(steps_override) if steps_override is not None else int(spec['steps'])
    assert int(bs_per_dom) * int(grad_accum) * 8 == 128, 'eff_bs must equal 128 for fair alignment!'

    out_p = ckpt_path_s65g(arm_name, seed=seed)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    resume_p = out_p.with_suffix('.resume.pt')
    if out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps):
            print(f'[SKIP-EXISTS] {out_p} (steps={steps})', flush=True)
            return out_p

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    val_nom = load_split_all8_s65('val')
    val_phys_id = load_stage65g_eval_split('val_phys_id') if (DATA_S65G / 'eval_splits' / 'fetch_push_val_phys_id.pt').exists() else None

    if spec['data_regime'] == 'old_fixed_65k':
        train_old = load_split_all8_s65('train')
        pool = None
        n_train_roots = int(sum(len(train_old[d]['domain_id']) for d in OFFICIAL_DOMAINS_S54))
    else:
        train_old = None
        pool = CompactShardPoolS65G(spec['data_regime'])
        n_train_roots = pool.total_roots()

    model, cfg = build_b1_model_s65g(spec['use_dom_emb'], seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model, _ = build_b1_model_s65g(spec['use_dom_emb'], seed=seed, device=dev, ref_scales=ref_scales)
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

    rng_batch = np.random.default_rng(int(seed) + 65711)
    rng_tf = np.random.default_rng(int(seed) + 65717)

    # Sample one batch for CUDA graph capture
    if pool is not None:
        sample_b, _ = pool.sample_balanced_batch(bs_per_dom, np.random.default_rng(0), dev)
    else:
        sample_b, _ = _sample_balanced_batch_s63(train_old, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S65)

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
        print(f'[RESUME-S65G] {arm_name} resuming from step {start_step}/{steps}', flush=True)

    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerB1S65F(
            model, sample_b, loss_mode='b1_legacy', grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True,
        )
        cg_capture_sec = time.monotonic() - tc0

    t0 = time.monotonic()
    print(
        f'[TRAIN-S65G] {arm_name} (dom_emb={spec["use_dom_emb"]}, data={spec["data_regime"]}, '
        f'N_roots={n_train_roots:,}, params={n_params:,}, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={start_step}->{steps} eff_bs=128 seed={seed} init_sha={init_sha[:12]}',
        flush=True,
    )

    def _sel_score(vr_nom, vr_pid=None):
        h1, h5 = vr_nom['summary']['H1'], vr_nom['summary']['H5']
        s_nom = 0.55 * float(h1['Passive_PosEff_R2']) + 0.35 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])
        if vr_pid is None or spec['data_regime'] == 'old_fixed_65k':
            return s_nom
        p1, p5 = vr_pid['summary']['H1'], vr_pid['summary']['H5']
        s_pid = 0.55 * float(p1['Passive_PosEff_R2']) + 0.35 * float(p5['Passive_PosEff_R2']) + 0.10 * float(p1['Passive_PosDisp_R2'])
        # Equal weighting of nominal val & in-distribution physics val (NEVER touches OOD or Exp B!)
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
            if pool is not None:
                b, _ = pool.sample_balanced_batch(bs_per_dom, rng_batch, dev)
            else:
                b, _ = _sample_balanced_batch_s63(train_old, bs_per_dom, rng_batch, dev, keys=BATCH_TRAIN_KEYS_S65)
            tf_h = int(rng_tf.integers(1, 4))
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                sr = min(1.0, max(0.0, (st - 600.0) / 1000.0))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    loss = compute_whatif_v92_loss(
                        model, b, torch.tensor(0.25, device=dev), torch.tensor(0.0, device=dev),
                        torch.tensor(sr, device=dev), tf_h=tf_h, huber_beta=huber_beta,
                        use_inv_loss=False, use_ms_loss=True,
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
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_v92_split(ema_eval_model, val_nom, dev)
            vr_e_nom = compute_decomposed_metrics_s63(arm_name, val_nom, pm_e)
            vr_e_pid = None
            if val_phys_id is not None:
                pm_ep, _ = predict_whatif_v92_split(ema_eval_model, val_phys_id, dev)
                vr_e_pid = compute_decomposed_metrics_s63(arm_name, val_phys_id, pm_ep)

            model.eval()
            pm_r, _ = predict_whatif_v92_split(model, val_nom, dev)
            vr_r_nom = compute_decomposed_metrics_s63(arm_name, val_nom, pm_r)
            vr_r_pid = None
            if val_phys_id is not None:
                pm_rp, _ = predict_whatif_v92_split(model, val_phys_id, dev)
                vr_r_pid = compute_decomposed_metrics_s63(arm_name, val_phys_id, pm_rp)
            model.train()

            sc_e = _sel_score(vr_e_nom, vr_e_pid)
            sc_r = _sel_score(vr_r_nom, vr_r_pid)
            use_ema_win = (sc_e >= sc_r)
            sc_cur = sc_e if use_ema_win else sc_r
            vr_n = vr_e_nom if use_ema_win else vr_r_nom
            vr_p = vr_e_pid if use_ema_win else vr_r_pid

            h1n, h5n = vr_n['summary']['H1'], vr_n['summary']['H5']
            pid_h1 = float(vr_p['summary']['H1']['Passive_PosEff_R2']) if vr_p is not None else None
            pid_h5 = float(vr_p['summary']['H5']['Passive_PosEff_R2']) if vr_p is not None else None
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                nom_h1_pe=float(h1n['Passive_PosEff_R2']), nom_h5_pe=float(h5n['Passive_PosEff_R2']),
                nom_h1_pd=float(h1n['Passive_PosDisp_R2']),
                phys_id_h1_pe=pid_h1, phys_id_h5_pe=pid_h5,
            ))
            pid_str = f' | PhysID H1/H5={pid_h1*100:+5.2f}%/{pid_h5*100:+5.2f}%' if pid_h1 is not None else ''
            print(
                f'  [VAL-S65G {arm_name} @{st:5d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'Nom H1/H5={h1n["Passive_PosEff_R2"]*100:+6.2f}%/{h5n["Passive_PosEff_R2"]*100:+6.2f}%{pid_str}',
                flush=True,
            )
            if sc_cur > best_score:
                best_score, best_step = sc_cur, st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

            if st % 2000 == 0 and st < int(steps):
                tmp_r = resume_p.with_suffix('.tmp')
                torch.save(dict(
                    step=st, model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    ema_state={k: v.detach().cpu() for k, v in ema_sd.items()},
                    opt_state=opt.state_dict(), best_score=best_score, best_step=best_step,
                    best_state=best_state, best_source=best_source, val_curve=val_curve,
                    rng_batch_state=rng_batch.bit_generator.state, rng_tf_state=rng_tf.bit_generator.state,
                ), tmp_r)
                os.replace(tmp_r, resume_p)

    wall_sec = float(time.monotonic() - t0)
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
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        wall_sec=wall_sec,
        val_curve=val_curve,
    ), tmp_p)
    os.replace(tmp_p, out_p)
    if resume_p.exists():
        resume_p.unlink()
    print(f'[SAVED-S65G] {out_p} (best@{best_step}, {wall_sec:.1f}s)', flush=True)
    return out_p


def load_scale_arm_s65g(arm_name: str, device, seed: int = 6501):
    p = ckpt_path_s65g(arm_name, seed=seed)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = AblationWhatIfB1S65F(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=list(SCALE_ARMS_S65G.keys()))
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--bs-per-dom', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--steps-override', type=int, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()
    train_scale_arm_s65g(
        args.arm, seed=args.seed, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
        eval_every=args.eval_every, steps_override=args.steps_override,
        device=args.device, use_cudagraph=(not args.no_cudagraph),
    )


if __name__ == '__main__':
    main()
