"""Independent Package 1 verification probe (zhy, Stage 0.5).

Covers: T01-T05, D01-D06, P01, P05, Q02, Q03.
Strictly read-only against Cosmo/sample-code-UTD and paper/.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch

from probe_runtime import start_run

ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "Cosmo" / "sample-code-UTD"
PAPER_DIR = ROOT / "paper"
AUDIT_DIR = ROOT / "workspace" / "audit"


@contextmanager
def use_pkg(subdir):
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    local_names = [
        "util", "data_pre", "cosmo_model_guide", "cosmo_design",
        "cmc_model", "cmc_design", "attnsense_model", "deepsense_model",
        "single_model", "main_linear_iterative", "main_linear",
    ]
    old_mods = {n: sys.modules.pop(n) for n in local_names if n in sys.modules}
    sys.path.insert(0, str(SAMPLE_DIR / subdir))
    os.chdir(str(SAMPLE_DIR / subdir))
    try:
        yield
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        for n in local_names:
            sys.modules.pop(n, None)
        sys.modules.update(old_mods)


def build_cosmo_classifier_isolating_r05(cmg, num_classes=27, guide=1):
    """Instantiate Cosmo's LinearClassifierAttn isolating ONLY R05 in Attn.__init__.
    Preserves Cosmo's exact Attn.forward, weight_revise, GRU, and classifier layers.
    """
    attn = cmg.Attn.__new__(cmg.Attn)
    torch.nn.Module.__init__(attn)
    attn.reduce_d1 = torch.nn.Linear(7552, 1280)
    attn.reduce_d2 = torch.nn.Linear(2688, 1280)
    attn.weight = torch.nn.Sequential(
        torch.nn.Linear(2560, 1280),
        torch.nn.BatchNorm1d(1280),
        torch.nn.Tanh(),
        torch.nn.Linear(1280, 128),
        torch.nn.BatchNorm1d(128),
        torch.nn.Tanh(),
        torch.nn.Linear(128, 2),
        torch.nn.BatchNorm1d(2),
        torch.nn.Tanh(),
    )
    attn.guide_flag = guide

    orig_attn_cls = cmg.Attn
    cmg.Attn = lambda g: attn
    try:
        clf = cmg.LinearClassifierAttn(num_classes=num_classes, guide=guide)
    finally:
        cmg.Attn = orig_attn_cls
    return clf


def state_hash(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def run_c2_probes():
    """T01, T02, T03, T04, T05 on real UTD 5% supervised batch with real Cosmo train()."""
    out = {}
    with use_pkg("Cosmo"):
        import data_pre as dp
        import cosmo_model_guide as cmg
        import util as c_util
        import main_linear_iterative as mli

        # Load real 5% labeled training data (27 samples)
        num_train = (1 * 5 / 5 * np.ones(27)).astype(int)
        x1, x2, y = dp.load_data(27, num_train, 1, 5)
        ds = dp.Multimodal_dataset(x1, x2, y)
        b_x1 = torch.stack([ds[i][0] for i in range(16)], dim=0)
        b_x2 = torch.stack([ds[i][1] for i in range(16)], dim=0)
        b_y = torch.stack([ds[i][2] for i in range(16)], dim=0)
        one_batch_loader = [(b_x1, b_x2, b_y)]

        def make_setup(seed=42, method="iterative", iterative_epochs=5, cosine=False):
            torch.manual_seed(seed)
            model = cmg.MyUTDModelFeature(input_size=1)
            clf = build_cosmo_classifier_isolating_r05(cmg, num_classes=27, guide=1)
            for name, param in model.named_parameters():
                if "head" in name:
                    param.requires_grad = False
            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(
                [
                    {"params": model.parameters(), "lr": 1e-4},
                    {"params": clf.parameters(), "lr": 1e-3},
                ],
                momentum=0.9,
                weight_decay=1e-4,
            )
            opt = argparse.Namespace(
                iterative_epochs=iterative_epochs,
                print_freq=999,
                learning_rate=1e-3,
                cosine=cosine,
                lr_decay_epochs=[350, 400, 450],
                lr_decay_rate=0.9,
                epochs=500,
                method=method,
            )
            return model, clf, criterion, optimizer, opt

        # T01: Check parameter updates & BN buffers BOTH with adjust_learning_rate (main() order) and without
        t01 = {}
        for call_adjust, prefix in [(True, "main_order_after_adjust_lr"), (False, "isolated_before_adjust_lr")]:
            sub = {}
            for label, ep in [("epoch1_model_train_clf_eval", 1), ("epoch5_model_eval_clf_train", 5)]:
                model, clf, crit, optim, opt = make_setup(seed=123)
                if call_adjust:
                    c_util.adjust_learning_rate(opt, optim, ep)
                lrs = [g["lr"] for g in optim.param_groups]
                enc_before = {k: v.detach().clone() for k, v in model.named_parameters() if "head" not in k}
                head_before = {k: v.detach().clone() for k, v in model.named_parameters() if "head" in k}
                clf_before = {k: v.detach().clone() for k, v in clf.named_parameters()}
                enc_bn_before = {k: v.detach().clone() for k, v in model.named_buffers() if "running_" in k}
                clf_bn_before = {k: v.detach().clone() for k, v in clf.named_buffers() if "running_" in k}

                loss_val, acc_val = mli.train(one_batch_loader, model, clf, crit, optim, ep, opt)

                enc_changed = [k for k, v in model.named_parameters() if "head" not in k and not torch.equal(v.detach(), enc_before[k])]
                enc_unchanged = [
                    (k, float(v.grad.abs().max()) if v.grad is not None else None)
                    for k, v in model.named_parameters()
                    if "head" not in k and torch.equal(v.detach(), enc_before[k])
                ]
                head_changed = [k for k, v in model.named_parameters() if "head" in k and not torch.equal(v.detach(), head_before[k])]
                clf_changed = [k for k, v in clf.named_parameters() if not torch.equal(v.detach(), clf_before[k])]
                enc_bn_changed = [k for k, v in model.named_buffers() if "running_" in k and not torch.equal(v.detach(), enc_bn_before[k])]
                clf_bn_changed = [k for k, v in clf.named_buffers() if "running_" in k and not torch.equal(v.detach(), clf_bn_before[k])]
                max_enc_grad = max(float(v.grad.abs().max()) for k, v in model.named_parameters() if "head" not in k and v.grad is not None)
                max_clf_grad = max(float(v.grad.abs().max()) for k, v in clf.named_parameters() if v.grad is not None)
                max_enc_delta = max(float((v.detach() - enc_before[k]).abs().max()) for k, v in model.named_parameters() if "head" not in k)
                max_clf_delta = max(float((v.detach() - clf_before[k]).abs().max()) for k, v in clf.named_parameters())

                sub[label] = {
                    "lrs": lrs,
                    "model_training_flag": model.training,
                    "clf_training_flag": clf.training,
                    "loss": float(loss_val),
                    "encoder_params_total": len(enc_before),
                    "encoder_params_changed": len(enc_changed),
                    "encoder_params_unchanged": enc_unchanged,
                    "head_params_total": len(head_before),
                    "head_params_changed": len(head_changed),
                    "clf_params_total": len(clf_before),
                    "clf_params_changed": len(clf_changed),
                    "active_supervised_params_changed": len(enc_changed) + len(clf_changed),
                    "active_supervised_params_total": len(enc_before) + len(clf_before),
                    "enc_bn_running_changed": len(enc_bn_changed),
                    "clf_bn_running_changed": len(clf_bn_changed),
                    "max_enc_grad": max_enc_grad,
                    "max_clf_grad": max_clf_grad,
                    "max_enc_delta": max_enc_delta,
                    "max_clf_delta": max_clf_delta,
                }
            t01[prefix] = sub

        # T01 zero-learning mode-toggle counterexample (NO weight updates)
        # Variant A: BN running stats evolve as in normal forward; Variant B: BN running stats strictly frozen (momentum=0)
        for variant, freeze_bn_stats in [("zero_learning_mode_toggle_20ep_bn_evolve", False), ("zero_learning_mode_toggle_20ep_bn_frozen", True)]:
            model, clf, crit, _, opt = make_setup(seed=77)
            # Warm BN running stats once on real batch
            model.train()
            clf.train()
            with torch.no_grad():
                f1, f2 = model.encoder(b_x1, b_x2)
                _ = clf(f1, f2)
            if freeze_bn_stats:
                for mod in list(model.modules()) + list(clf.modules()):
                    if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                        mod.momentum = 0.0
            trace = []
            for ep in range(1, 21):
                if (int(ep / 5) % 2) == 0:
                    model.train()
                    clf.eval()
                    mode = "E_train_C_eval"
                else:
                    model.eval()
                    clf.train()
                    mode = "E_eval_C_train"
                torch.manual_seed(1000 + ep)
                with torch.no_grad():
                    f1, f2 = model.encoder(b_x1, b_x2)
                    logits, _, _ = clf(f1, f2)
                    lv = crit(logits, b_y).item()
                trace.append({"epoch": ep, "mode": mode, "loss": round(lv, 6)})
            e_losses = [r["loss"] for r in trace if r["mode"] == "E_train_C_eval"]
            c_losses = [r["loss"] for r in trace if r["mode"] == "E_eval_C_train"]
            boundary_jumps = {
                f"{a}->{b}": round(trace[b - 1]["loss"] - trace[a - 1]["loss"], 6)
                for a, b in [(4, 5), (9, 10), (14, 15), (19, 20)]
            }
            t01[variant] = {
                "mean_E_train_C_eval_loss": round(float(np.mean(e_losses)), 6),
                "mean_E_eval_C_train_loss": round(float(np.mean(c_losses)), 6),
                "abs_diff": round(abs(float(np.mean(e_losses)) - float(np.mean(c_losses))), 6),
                "boundary_jumps": boundary_jumps,
                "trace": trace,
            }
        out["T01"] = t01

        # T02: LR overwrite in Cosmo (step decay & cosine)
        for cos_flag, key in [(False, "T02_cosmo_step"), (True, "T02_cosmo_cosine")]:
            model, clf, _, optim, opt = make_setup(seed=1, cosine=cos_flag)
            lr_before = [g["lr"] for g in optim.param_groups]
            lr_trace = {}
            for ep in (1, 100, 350, 351, 400, 401, 450, 451, 500):
                c_util.adjust_learning_rate(opt, optim, ep)
                lr_trace[str(ep)] = [g["lr"] for g in optim.param_groups]
            out[key] = {"before_epoch1": lr_before, "after_adjust_by_epoch": lr_trace}

        # T03: method='iterative' vs method='finetune' identical across 10 epochs
        m_a, c_a, cr_a, op_a, opt_a = make_setup(seed=99, method="iterative")
        m_b, c_b, cr_b, op_b, opt_b = make_setup(seed=99, method="finetune")
        losses_a, losses_b = [], []
        for ep in range(1, 11):
            torch.manual_seed(500 + ep)
            c_util.adjust_learning_rate(opt_a, op_a, ep)
            la, _ = mli.train(one_batch_loader, m_a, c_a, cr_a, op_a, ep, opt_a)
            torch.manual_seed(500 + ep)
            c_util.adjust_learning_rate(opt_b, op_b, ep)
            lb, _ = mli.train(one_batch_loader, m_b, c_b, cr_b, op_b, ep, opt_b)
            losses_a.append(la)
            losses_b.append(lb)
        src_mli = (SAMPLE_DIR / "Cosmo" / "main_linear_iterative.py").read_text(encoding="utf-8")
        method_refs = [(i + 1, ln.strip()) for i, ln in enumerate(src_mli.splitlines()) if "method" in ln]
        out["T03"] = {
            "losses_identical": losses_a == losses_b,
            "model_hash_iterative": state_hash(m_a),
            "model_hash_finetune": state_hash(m_b),
            "clf_hash_iterative": state_hash(c_a),
            "clf_hash_finetune": state_hash(c_b),
            "source_method_occurrences": method_refs,
        }

        # T04: iterative_epochs == 0
        m0, c0, cr0, op0, opt0 = make_setup(seed=1, iterative_epochs=0)
        try:
            mli.train(one_batch_loader, m0, c0, cr0, op0, 1, opt0)
            t04 = {"raised": False}
        except Exception as e:
            t04 = {"raised": True, "exc_type": type(e).__name__, "exc_msg": str(e)}
        out["T04"] = t04

        # T05: epoch 1..500 mode schedule across T_iter in (5, 10, 20, 50)
        t05_all = {}
        for t_iter in (5, 10, 20, 50):
            actual = ["E" if (int(ep / t_iter) % 2) == 0 else "C" for ep in range(1, 501)]
            expected = ["E" if (((ep - 1) // t_iter) % 2) == 0 else "C" for ep in range(1, 501)]
            mismatches = [ep for ep in range(1, 501) if actual[ep - 1] != expected[ep - 1]]
            runs = []
            for idx, ch in enumerate(actual, 1):
                if not runs or runs[-1][0] != ch:
                    runs.append([ch, idx, idx, 1])
                else:
                    runs[-1][2] = idx
                    runs[-1][3] += 1
            t05_all[f"T_iter_{t_iter}"] = {
                "first_3_runs": runs[:3],
                "last_3_runs": runs[-3:],
                "total_E_epochs": actual.count("E"),
                "total_C_epochs": actual.count("C"),
                "mismatched_epoch_count_vs_1indexed_blocks": len(mismatches),
                "first_5_mismatched_epochs": mismatches[:5],
            }
        out["T05"] = t05_all

    # T02 for CMC as well
    with use_pkg("CMC"):
        import cmc_model as cm
        import util as cmc_util
        m = cm.MyUTDModelFeature(input_size=1)
        c = cm.LinearClassifierAttn(num_classes=27)
        optim = torch.optim.SGD(
            [{"params": m.parameters(), "lr": 1e-4}, {"params": c.parameters(), "lr": 1e-3}],
            momentum=0.9, weight_decay=1e-4,
        )
        opt = argparse.Namespace(learning_rate=1e-3, cosine=False, lr_decay_epochs=[350, 400, 450], lr_decay_rate=0.9, epochs=500)
        before = [g["lr"] for g in optim.param_groups]
        cmc_util.adjust_learning_rate(opt, optim, 1)
        after = [g["lr"] for g in optim.param_groups]
        out["T02_cmc"] = {"before_epoch1": before, "after_epoch1": after}

    return out


def run_c1_probes():
    """D02, D06 on real UTD batch in float64."""
    out = {}
    with use_pkg("Cosmo"):
        import cosmo_design as cd
        import cosmo_model_guide as cmg
        import data_pre as dp

        # D02: Recover exact weights via orthogonal basis vectors across multiple num_positive values
        e1 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        e2 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        w9_run1 = cd.FeatureConstructor(e1, e2, 9)[0].tolist()
        w9_run2 = cd.FeatureConstructor(e1, e2, 9)[0].tolist()
        by_p = {}
        for p in (5, 9, 10, 12):
            wp = [[round(a, 6), round(b, 6)] for a, b in cd.FeatureConstructor(e1, e2, p)[0].tolist()]
            by_p[str(p)] = {
                "weights": wp,
                "has_negative_weight": any(a < 0 or b < 0 for a, b in wp),
                "has_weight_gt_1": any(a > 1 or b > 1 for a, b in wp),
                "symmetric_around_0_5": all(abs(wp[i][0] - (1.0 - wp[-1 - i][0])) < 1e-9 for i in range(len(wp))),
            }
        out["D02"] = {
            "weights_p9_run1": [[round(a, 6), round(b, 6)] for a, b in w9_run1],
            "deterministic_identical": w9_run1 == w9_run2,
            "by_num_positive": by_p,
        }

        # D06: Independent sample-first Eq.(4) implementation on real UTD batch (N=64, P=9 -> 576 anchors)
        num_unlabel = (1 * (20 - 5 / 5) * np.ones(27)).astype(int)
        x1, x2, y = dp.load_data(27, num_unlabel, 3, 5)
        ds = dp.Multimodal_dataset(x1, x2, y)
        bx1 = torch.stack([ds[i][0] for i in range(64)], dim=0)
        bx2 = torch.stack([ds[i][1] for i in range(64)], dim=0)
        torch.manual_seed(0)
        model = cmg.MyUTDModelFeature(input_size=1)
        model.eval()
        with torch.no_grad():
            f1_raw, f2_raw = model(bx1, bx2)
            feats_raw = cd.FeatureConstructor(f1_raw, f2_raw, 9).double()

        def eq4_independent_mean_and_sum(features, tau=0.07):
            N, P, D = features.shape
            v = torch.nn.functional.normalize(features.reshape(N * P, D), dim=1)
            sim = (v @ v.T) / tau
            total_loss = torch.zeros((), dtype=torch.float64)
            pos_counts, neg_counts, denom_counts = set(), set(), set()
            for i in range(N):
                for k in range(P):
                    s = i * P + k
                    pos_idx = [i * P + kp for kp in range(P) if kp != k]
                    denom_idx = [a for a in range(N * P) if a != s]
                    pos_counts.add(len(pos_idx))
                    denom_counts.add(len(denom_idx))
                    neg_counts.add(len(denom_idx) - len(pos_idx))
                    log_denom = torch.log(torch.exp(sim[s, denom_idx]).sum())
                    anchor_loss = -(sim[s, pos_idx] - log_denom).mean()
                    total_loss = total_loss + anchor_loss
            return total_loss, total_loss / (N * P), (pos_counts, neg_counts, denom_counts)

        f_a = feats_raw.clone().detach().requires_grad_(True)
        f_b = feats_raw.clone().detach().requires_grad_(True)
        crit_def = cd.ConFusionLoss(temperature=0.07, base_temperature=0.07)
        loss_code = crit_def(f_a)
        loss_code.backward()

        loss_eq4_sum, loss_eq4_mean, counts = eq4_independent_mean_and_sum(f_b, tau=0.07)
        loss_eq4_mean.backward()

        grad_diff = (f_a.grad - f_b.grad).abs().max().item()
        crit_scale = cd.ConFusionLoss(temperature=0.1, base_temperature=0.07)
        l_scale = crit_scale(feats_raw.clone().detach()).item()
        _, l_ref_01, _ = eq4_independent_mean_and_sum(feats_raw.clone().detach(), tau=0.1)
        out["D06"] = {
            "N": 64, "P": 9, "total_anchors": 64 * 9,
            "pos_per_anchor": sorted(counts[0]),
            "neg_per_anchor": sorted(counts[1]),
            "denom_terms_per_anchor": sorted(counts[2]),
            "paper_text_claimed_denom_P_times_N_minus_1": 9 * (64 - 1),
            "code_loss_mean": loss_code.item(),
            "eq4_mean_loss": loss_eq4_mean.item(),
            "eq4_sum_loss": loss_eq4_sum.item(),
            "ratio_sum_over_code": loss_eq4_sum.item() / loss_code.item(),
            "abs_diff_mean_loss": abs(loss_code.item() - loss_eq4_mean.item()),
            "max_abs_grad_diff_float64": grad_diff,
            "temp_01_code_over_eq4_mean": l_scale / l_ref_01.item(),
            "expected_temp_ratio_01_over_007": 0.1 / 0.07,
        }
    return out


def group_weighted_centers(rows, profile):
    if len(rows) == 0:
        return []
    groups = [[int(rows[0])]]
    for v in rows[1:]:
        if v <= groups[-1][-1] + 2:
            groups[-1].append(int(v))
        else:
            groups.append([int(v)])
    centers = []
    for g in groups:
        w = np.maximum(255.0 - profile[g], 1e-6)
        centers.append(float(np.sum(np.array(g) * w) / np.sum(w)))
    return centers


def measure_fig15_and_fig16(out_dir):
    """Independent pixel calibration of Fig15.png and Fig16.png, plus annotated verification image."""
    img15 = cv2.imdecode(np.fromfile(str(PAPER_DIR / "original" / "Fig15.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    img16 = cv2.imdecode(np.fromfile(str(PAPER_DIR / "original" / "Fig16.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img15 is not None and img16 is not None

    vis15 = img15.copy()
    H15, W15, _ = img15.shape
    gray15 = img15.mean(axis=2)
    b15, g15, r15 = img15[:, :, 0].astype(int), img15[:, :, 1].astype(int), img15[:, :, 2].astype(int)
    sp15 = (np.abs(r15 - g15) < 15) & (np.abs(g15 - b15) < 15) & (r15 < 220)

    # --- Fig15(a): Ablation Study ---
    sa = sp15[: int(0.7 * H15), : int(0.34 * W15)]
    y_rows_a = np.where(sa.sum(axis=1) > 250)[0]
    yt_a, yb_a = int(y_rows_a[0]), int(y_rows_a[-1])
    x_cols_a = np.where(sa[yt_a : yb_a + 1, :].sum(axis=0) > int(0.8 * (yb_a - yt_a)))[0]
    xl_a, xr_a = int(x_cols_a[0]), int(x_cols_a[-1])
    prof_a = gray15[:, xl_a - 3 : xl_a].mean(axis=1)
    ticks_a = group_weighted_centers(np.where(prof_a[yt_a : yb_a + 1] < 235)[0] + yt_a, prof_a)
    vals_a = np.array([60.0, 50.0, 40.0, 30.0, 20.0, 10.0, 0.0])
    slope_a, inter_a = np.polyfit(ticks_a, vals_a, 1)
    fit_resid_a = float(np.max(np.abs(slope_a * np.array(ticks_a) + inter_a - vals_a)))

    for ty in ticks_a:
        cv2.line(vis15, (xl_a - 12, int(round(ty))), (xl_a + 4, int(round(ty))), (0, 0, 255), 1)

    sub_a = img15[yt_a + 1 : yb_a, xl_a + 1 : xr_a]
    ba, ga, ra = sub_a[:, :, 0].astype(int), sub_a[:, :, 1].astype(int), sub_a[:, :, 2].astype(int)
    teal_a = (ga - ra > 40) & (ga > 150) & (ba > 120)
    bar_cols_a = np.where(teal_a.sum(axis=0) > 50)[0]
    bar_groups_a = []
    for c in bar_cols_a:
        if not bar_groups_a or c > bar_groups_a[-1][-1] + 5:
            bar_groups_a.append([int(c)])
        else:
            bar_groups_a[-1].append(int(c))

    names_a = ["AttnSense", "Cosmo_with_C1", "Cosmo_with_C1_C2", "full_fledged_Cosmo"]
    bars_a = []
    for idx, grp in enumerate(bar_groups_a):
        x0, x1 = grp[0], grp[-1]
        # Sample left side of bar (avoiding central black errorbar)
        ys = np.where(teal_a[:, x0 + 2 : x0 + 10].all(axis=1))[0] + yt_a + 1
        y_top = float(ys[0])
        # Also detect vertical black errorbar bounds near center of bar (within +-45px of bar top)
        xc = (x0 + x1) // 2 + xl_a + 1
        y_lo_search = max(yt_a + 1, int(y_top) - 45)
        y_hi_search = min(yb_a - 2, int(y_top) + 45)
        err_col = (img15[y_lo_search : y_hi_search + 1, xc - 1 : xc + 2].mean(axis=(1, 2)) < 110)
        err_ys = np.where(err_col)[0] + y_lo_search
        err_hi = float(slope_a * err_ys[0] + inter_a) if len(err_ys) > 0 else None
        err_lo = float(slope_a * err_ys[-1] + inter_a) if len(err_ys) > 0 else None
        acc_val = float(slope_a * y_top + inter_a)
        cv2.line(vis15, (x0 + xl_a + 1, int(y_top)), (x1 + xl_a + 1, int(y_top)), (0, 0, 255), 2)
        bars_a.append({
            "bar": names_a[idx] if idx < len(names_a) else f"bar_{idx}",
            "x_range": [x0 + xl_a + 1, x1 + xl_a + 1],
            "y_top_px": y_top,
            "estimated_acc_pct": round(acc_val, 2),
            "errorbar_range_pct": [round(err_lo, 2), round(err_hi, 2)] if err_hi is not None else None,
        })

    # --- Fig15(b) right: Complementary info (10 blue dots) ---
    xo_b = int(0.65 * W15)
    sb = sp15[: int(0.7 * H15), xo_b:]
    y_rows_b = np.where(sb.sum(axis=1) > 250)[0]
    yt_b, yb_b = int(y_rows_b[0]), int(y_rows_b[-1])
    x_cols_b = np.where(sb[yt_b : yb_b + 1, :].sum(axis=0) > int(0.8 * (yb_b - yt_b)))[0]
    xl_b, xr_b = int(x_cols_b[0]) + xo_b, int(x_cols_b[-1]) + xo_b
    prof_b = gray15[:, xr_b + 1 : xr_b + 4].mean(axis=1)
    ticks_b = group_weighted_centers(np.where(prof_b[yt_b : yb_b + 1] < 235)[0] + yt_b, prof_b)
    vals_b = np.array([0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
    slope_b, inter_b = np.polyfit(ticks_b, vals_b, 1)
    fit_resid_b = float(np.max(np.abs(slope_b * np.array(ticks_b) + inter_b - vals_b)))

    for ty in ticks_b:
        cv2.line(vis15, (xr_b - 4, int(round(ty))), (xr_b + 12, int(round(ty))), (0, 0, 255), 1)

    sub_b = img15[yt_b + 1 : yb_b, xl_b + 2 : xr_b - 1]
    bb, gb, rb = sub_b[:, :, 0].astype(int), sub_b[:, :, 1].astype(int), sub_b[:, :, 2].astype(int)
    # Strict tab:blue mask: excludes teal IMU bars (which have G > B) and orange Skeleton bars (R > B)
    blue_only = ((bb > 150) & ((bb - gb) > 35) & ((bb - rb) > 90)).astype(np.uint8)
    # Exclude legend marker in top-left corner of right subplot
    blue_only[:28, :160] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(blue_only, kernel)
    num_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(eroded)
    dots_raw = []
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= 3:
            cx = float(centroids[lbl][0]) + xl_b + 2
            cy = float(centroids[lbl][1]) + yt_b + 1
            dots_raw.append((cx, cy, int(stats[lbl, cv2.CC_STAT_AREA])))
    dots_raw.sort(key=lambda t: t[0])

    acts = ["swipe_left", "arm_cross", "draw_x", "boxing", "tennis_swing", "push", "pickup_throw", "jog", "sit2stand", "stand2sit"]
    measured_dots = []
    for idx, (cx, cy, area) in enumerate(dots_raw):
        w_est = float(slope_b * cy + inter_b)
        cv2.circle(vis15, (int(round(cx)), int(round(cy))), 7, (0, 0, 255), 1)
        measured_dots.append({
            "activity": acts[idx] if idx < len(acts) else f"dot_{idx}",
            "cx_px": round(cx, 2),
            "cy_px": round(cy, 2),
            "area": area,
            "estimated_weight": round(w_est, 4),
        })

    # Save annotated Fig15 verification image
    overlay_path = out_dir / "fig15_calibration_overlay.png"
    ok, buf = cv2.imencode(".png", vis15)
    assert ok
    buf.tofile(str(overlay_path))

    # --- Fig16(a), (b), (c) bar calibration ---
    H16, W16, _ = img16.shape
    gray16 = img16.mean(axis=2)
    b16, g16, r16 = img16[:, :, 0].astype(int), img16[:, :, 1].astype(int), img16[:, :, 2].astype(int)
    sp16 = (np.abs(r16 - g16) < 15) & (np.abs(g16 - b16) < 15) & (r16 < 220)
    fig16_out = {}
    thirds = [
        ("fig16a_sampling_weight", 0, int(0.36 * W16), 65.0, 45.0, ["[0.1,0.9]", "[0.2,0.8]", "[0.3,0.7]", "[0.4,0.6]"]),
        ("fig16b_iterative_epoch", int(0.35 * W16), int(0.67 * W16), 65.0, 45.0, ["None", "5", "10", "20", "50"]),
        ("fig16c_batch_size", int(0.66 * W16), W16, 60.0, 45.0, ["16", "32", "64", "128", "256"]),
    ]
    for key, x0, x1, ymax, ymin, labels in thirds:
        sub = sp16[: int(0.8 * H16), x0:x1]
        y_rows = np.where(sub.sum(axis=1) > int(0.5 * (x1 - x0)))[0]
        yt, yb = int(y_rows[0]), int(y_rows[-1])
        x_cols = np.where(sub[yt : yb + 1, :].sum(axis=0) > int(0.8 * (yb - yt)))[0]
        xl, xr = int(x_cols[0]) + x0, int(x_cols[-1]) + x0
        sl, ic = np.polyfit([float(yt), float(yb)], [ymax, ymin], 1)
        box = img16[yt + 1 : yb, xl + 1 : xr]
        bb, gb, rb = box[:, :, 0].astype(int), box[:, :, 1].astype(int), box[:, :, 2].astype(int)
        teal = (gb - rb > 40) & (gb > 150) & (bb > 120)
        cols = np.where(teal.sum(axis=0) > 20)[0]
        bg = []
        for c in cols:
            if not bg or c > bg[-1][-1] + 5:
                bg.append([int(c)])
            else:
                bg[-1].append(int(c))
        bars = []
        for idx, gr in enumerate(bg):
            bx0, bx1 = gr[0], gr[-1]
            ys = np.where(teal[:, bx0 + 2 : bx0 + 8].all(axis=1))[0] + yt + 1
            ybar = float(ys[0])
            bars.append({
                "label": labels[idx] if idx < len(labels) else f"b{idx}",
                "y_top_px": ybar,
                "estimated_acc_pct": round(float(sl * ybar + ic), 2),
            })
        fig16_out[key] = {"spine_y": [yt, yb], "bars": bars}

    weights = [d["estimated_weight"] for d in measured_dots]
    return {
        "fig15a_ticks_y": [round(t, 3) for t in ticks_a],
        "fig15a_tick_fit_max_resid_pct": round(fit_resid_a, 4),
        "fig15a_bars": bars_a,
        "fig15a_diffs": {
            "C1_minus_AttnSense": round(bars_a[1]["estimated_acc_pct"] - bars_a[0]["estimated_acc_pct"], 2),
            "C1C2_minus_C1": round(bars_a[2]["estimated_acc_pct"] - bars_a[1]["estimated_acc_pct"], 2),
            "Full_minus_C1C2": round(bars_a[3]["estimated_acc_pct"] - bars_a[2]["estimated_acc_pct"], 2),
            "AttnSense_minus_Table2_29_30": round(bars_a[0]["estimated_acc_pct"] - 29.30, 2),
            "Full_minus_Table2_60_93": round(bars_a[3]["estimated_acc_pct"] - 60.93, 2),
        },
        "fig15b_right_ticks_y": [round(t, 3) for t in ticks_b],
        "fig15b_right_tick_fit_max_resid": round(fit_resid_b, 5),
        "fig15b_right_dots_count": len(measured_dots),
        "fig15b_right_dots": measured_dots,
        "fig15b_right_min": min(weights) if weights else None,
        "fig15b_right_max": max(weights) if weights else None,
        "fig15b_right_span": round(max(weights) - min(weights), 4) if weights else None,
        "fig15b_below_0_58384": sum(1 for w in weights if w < 0.58384),
        "fig15b_below_0_56": sum(1 for w in weights if w < 0.56),
        "fig15b_below_0_50": sum(1 for w in weights if w < 0.50),
        "fig16": fig16_out,
        "overlay_saved": str(overlay_path.relative_to(ROOT)).replace("\\", "/"),
    }


def run_c3_and_encoder_probes(out_dir):
    """D01, D03, D04, D05, P01, P05, Q02, Q03."""
    out = {}

    # D01: Search all 20 source files for quality estimation keywords & test q_j = H/c_j boundary
    kw_hits = {}
    pattern = re.compile(r"hopkins|silhouette|kmeans|cluster|quality", re.IGNORECASE)
    py_files = sorted(SAMPLE_DIR.rglob("*.py"))
    for pyf in py_files:
        txt = pyf.read_text(encoding="utf-8")
        hits = [(i + 1, ln.strip()) for i, ln in enumerate(txt.splitlines()) if pattern.search(ln)]
        if hits:
            kw_hits[str(pyf.relative_to(ROOT)).replace("\\", "/")] = hits
    try:
        _ = 0.8513 / abs(27 - 27)
        div0 = {"raised": False}
    except ZeroDivisionError as e:
        div0 = {"raised": True, "exc_type": type(e).__name__, "exc_msg": str(e)}
    out["D01"] = {
        "total_py_files_searched": len(py_files),
        "quality_keyword_hits": kw_hits,
        "hardcoded_init_score_in_cosmo_model_guide": [0.3, 0.7],
        "paper_fig7_utd_imu_depth_weights": [0.26, 0.74],
        "qj_cj_zero_division_check": div0,
    }

    # D04 & P01: weight_revise exact bounds + Eq.(5)-(6) vs joint MLP non-separability counterexample
    with use_pkg("Cosmo"):
        import cosmo_model_guide as cmg

        s_min_tanh = 1.0 / (1.0 + math.exp(2.0))
        s_max_tanh = 1.0 / (1.0 + math.exp(-2.0))
        w_min_tanh = 0.2 * s_min_tanh + 0.8 * 0.7
        w_max_tanh = 0.2 * s_max_tanh + 0.8 * 0.7
        ext_act = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
        ext_soft = torch.nn.functional.softmax(ext_act, dim=1)
        ext_rev = cmg.weight_revise(ext_soft)
        unc_rev = cmg.weight_revise(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32))
        out["P01_weight_revise_bounds"] = {
            "analytic_tanh_softmax_skel_min": s_min_tanh,
            "analytic_tanh_softmax_skel_max": s_max_tanh,
            "analytic_tanh_revised_skel_min": w_min_tanh,
            "analytic_tanh_revised_skel_max": w_max_tanh,
            "analytic_tanh_revised_max_span": w_max_tanh - w_min_tanh,
            "analytic_unconstrained_revised_skel_min": 0.56,
            "analytic_unconstrained_revised_skel_max": 0.76,
            "analytic_max_span_any_shared_prior_lambda08": 0.20,
            "empirical_tanh_extremes_revised": ext_rev.tolist(),
            "empirical_unconstrained_extremes_revised": unc_rev.tolist(),
        }

        # D04: Non-separability of joint MLP vs Eq.(5)-(6) in float64
        torch.manual_seed(2026)
        clf = build_cosmo_classifier_isolating_r05(cmg, num_classes=27, guide=0).double()
        clf.eval()
        attn = clf.attn
        z1_a = torch.randn(1, 16, 472, dtype=torch.float64)
        z1_b = torch.randn(1, 16, 472, dtype=torch.float64)
        z2_a = torch.randn(1, 16, 168, dtype=torch.float64)
        z2_b = torch.randn(1, 16, 168, dtype=torch.float64)

        def log_odds(h1, h2):
            _, w1, w2 = attn(h1, h2)
            return torch.log(w1 / w2).item()

        lo_aa = log_odds(z1_a, z2_a)
        lo_ab = log_odds(z1_a, z2_b)
        lo_ba = log_odds(z1_b, z2_a)
        lo_bb = log_odds(z1_b, z2_b)
        mixed_diff_mlp = (lo_aa - lo_ab) - (lo_ba - lo_bb)

        def eq56_log_odds(h1, h2):
            v1 = h1.reshape(-1)
            v2 = h2.reshape(-1)
            mu1 = torch.tanh(0.01 * v1 + 0.1)
            mu2 = torch.tanh(0.01 * v2 - 0.1)
            return (torch.dot(mu1, v1) - torch.dot(mu2, v2)).item()

        eq_mixed_diff = (eq56_log_odds(z1_a, z2_a) - eq56_log_odds(z1_a, z2_b)) - (eq56_log_odds(z1_b, z2_a) - eq56_log_odds(z1_b, z2_b))

        clf_g1 = build_cosmo_classifier_isolating_r05(cmg, num_classes=27, guide=1)
        clf_g1.eval()
        with torch.no_grad():
            h1 = torch.randn(2, 16, 472)
            h2 = torch.randn(2, 16, 168)
            fused, w1, w2 = clf_g1.attn(h1, h2)
            expected_fused = torch.cat((h1 * w1.view(-1, 1, 1), h2 * w2.view(-1, 1, 1)), dim=2)
            eq9_max_err = (fused - expected_fused).abs().max().item()
            n1 = clf_g1.attn.reduce_d1(h1.view(2, -1))
            n2 = clf_g1.attn.reduce_d2(h2.view(2, -1))
            raw_score = torch.nn.functional.softmax(clf_g1.attn.weight(torch.cat((n1, n2), dim=1)), dim=1)
            exp_w = 0.2 * raw_score + 0.8 * torch.tensor([[0.3, 0.7], [0.3, 0.7]])
            exp_w = exp_w / exp_w.sum(dim=1, keepdim=True)
            eq7_max_err = (torch.stack([w1, w2], dim=1) - exp_w).abs().max().item()

        out["D04"] = {
            "joint_mlp_log_odds": {"aa": lo_aa, "ab": lo_ab, "ba": lo_ba, "bb": lo_bb},
            "joint_mlp_mixed_diff_float64": mixed_diff_mlp,
            "eq56_separable_mixed_diff_float64": eq_mixed_diff,
            "eq7_verify_max_err": eq7_max_err,
            "eq9_verify_max_err": eq9_max_err,
        }

    # D03 & D05: Inspect all 6 supervised paths + 2 pretrained models with real UTD tensors
    arch_audit = {}
    with use_pkg("Cosmo"):
        import data_pre as dp
        import cosmo_model_guide as cmg
        num_train = np.ones(27, dtype=int)
        x1, x2, y = dp.load_data(27, num_train, 1, 5)
        ds = dp.Multimodal_dataset(x1, x2, y)
        bx1 = torch.stack([ds[0][0], ds[1][0]], dim=0)
        bx2 = torch.stack([ds[0][1], ds[1][1]], dim=0)

        m_pre = cmg.MyUTDModelFeature(input_size=1)
        m_pre.eval()
        clf = build_cosmo_classifier_isolating_r05(cmg, 27, 1)
        clf.eval()
        gru_in_shapes = []
        hook = clf.gru.register_forward_pre_hook(lambda m, inp: gru_in_shapes.append(list(inp[0].shape)))
        with torch.no_grad():
            imu_c, skel_c = m_pre.encoder(bx1, bx2)
            imu_v = imu_c.view(imu_c.size(0), 16, -1)
            skel_v = skel_c.view(skel_c.size(0), 16, -1)
            ch_match_imu = torch.equal(imu_v[:, 0, :], imu_c[:, 0, :, :].reshape(2, -1))
            ch_match_skel = torch.equal(skel_v[:, 0, :], skel_c[:, 0, :, :, :].reshape(2, -1))
            logits, _, _ = clf(imu_c, skel_c)
        hook.remove()
        arch_audit["Cosmo_pretrain"] = {
            "input_x1": list(bx1.shape), "input_x2": list(bx2.shape),
            "conv_imu_out": list(imu_c.shape), "conv_skel_out": list(skel_c.shape),
            "view_imu": list(imu_v.shape), "view_skel": list(skel_v.shape),
            "view_dim1_is_conv_channel_imu": ch_match_imu,
            "view_dim1_is_conv_channel_skel": ch_match_skel,
            "rnn_modules": [n for n, m in m_pre.named_modules() if isinstance(m, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM))],
        }
        arch_audit["Cosmo_classifier"] = {
            "gru_input_shape": gru_in_shapes[0],
            "output_shape": list(logits.shape),
            "rnn_modules": [(n, m.input_size, m.hidden_size, m.num_layers, m.batch_first) for n, m in clf.named_modules() if isinstance(m, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM))],
        }

    with use_pkg("CMC"):
        import cmc_model as cm
        m_pre = cm.MyUTDModelFeature(input_size=1)
        m_pre.eval()
        clf = cm.LinearClassifierAttn(27)
        clf.eval()
        g_in = []
        hk = clf.gru.register_forward_pre_hook(lambda m, inp: g_in.append(list(inp[0].shape)))
        with torch.no_grad():
            ic, sc = m_pre.encoder(bx1, bx2)
            out_l, _, _ = clf(ic, sc)
        hk.remove()
        arch_audit["CMC_pretrain"] = {
            "conv_imu_out": list(ic.shape), "conv_skel_out": list(sc.shape),
            "rnn_modules": [n for n, m in m_pre.named_modules() if isinstance(m, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM))],
        }
        arch_audit["CMC_classifier"] = {
            "gru_input_shape": g_in[0],
            "output_shape": list(out_l.shape),
            "rnn_modules": [(n, m.input_size, m.hidden_size, m.num_layers, m.batch_first) for n, m in clf.named_modules() if isinstance(m, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM))],
        }

    with use_pkg("supervised-baselines"):
        import attnsense_model as am
        import deepsense_model as dm
        import single_model as sm
        for name, mod, inputs in [
            ("AttnSense", am.MyUTDmodel(1, 27), (bx1, bx2)),
            ("DeepSense", dm.MyUTDmodel(1, 27), (bx1, bx2)),
            ("Single_IMU", sm.MyUTDmodel(1, 27, "inertial"), (bx1,)),
            ("Single_Skeleton", sm.MyUTDmodel(1, 27, "skeleton"), (bx2,)),
        ]:
            mod.eval()
            g_in = []
            rnn_list = [(n, m) for n, m in mod.named_modules() if isinstance(m, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM))]
            hks = [m.register_forward_pre_hook(lambda _m, inp, arr=g_in: arr.append(list(inp[0].shape))) for _, m in rnn_list]
            with torch.no_grad():
                _ = mod(*inputs)
            for h in hks:
                h.remove()
            arch_audit[name] = {
                "gru_input_shape": g_in[0] if g_in else None,
                "rnn_modules": [(n, m.input_size, m.hidden_size, m.num_layers, m.batch_first) for n, m in rnn_list],
            }
    out["D03_D05_arch"] = arch_audit

    # Q02: Coordinate-transform counterexample on equal-dim unit vectors
    torch.manual_seed(7)
    u1 = torch.nn.functional.normalize(torch.randn(50, 128, dtype=torch.float64), dim=1)
    u2 = torch.nn.functional.normalize(u1 + 0.3 * torch.randn(50, 128, dtype=torch.float64), dim=1)
    q_mat, _ = torch.qr(torch.randn(128, 128, dtype=torch.float64))
    u2_rot = u2 @ q_mat
    u2_neg = -u2
    cos_dist = lambda a, b: (1.0 - (a * b).sum(dim=1)).mean().item()
    intra_diff = ((u2 @ u2.T) - (u2_rot @ u2_rot.T)).abs().max().item()
    out["Q02_coord_counterexample"] = {
        "base_mean_cosine_dist": cos_dist(u1, u2),
        "after_orthogonal_rotation_dist": cos_dist(u1, u2_rot),
        "after_sign_flip_dist": cos_dist(u1, u2_neg),
        "intra_modal_gram_max_diff": intra_diff,
        "raw_encoder_flat_dims": {"imu": 7552, "skeleton": 2688, "equal": False},
    }

    # P01 & P05: Fig15 & Fig16 pixel calibration
    out["P01_P05_fig15_fig16"] = measure_fig15_and_fig16(out_dir)

    # Q03: Verify source_manifest.csv hashes against LF-normalized working copy and git 8337e40 tree
    manifest_rows = list(csv.DictReader((AUDIT_DIR / "source_manifest.csv").open(encoding="utf-8")))
    py_rows = [r for r in manifest_rows if r["file"].endswith(".py")]
    all_blobs_identical_across_commits = all(
        r["upstream_7f6d849_blob"] == r["early_0221e28_blob"] == r["local_76a0d15_blob"]
        for r in py_rows
    )
    tree_out = subprocess.check_output(
        ["git", "ls-tree", "-r", "8337e40", "Cosmo/sample-code-UTD"],
        cwd=str(ROOT),
        text=True,
    )
    tree_blobs = {}
    for ln in tree_out.splitlines():
        meta, fpath = ln.split("\t")
        tree_blobs[fpath] = meta.split()[2]
    lf_sha_mismatches = []
    lf_blob_mismatches = []
    cosmo_design_row = None
    for r in py_rows:
        fp = ROOT / r["file"]
        raw = fp.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        sha_lf = hashlib.sha256(lf).hexdigest()
        git_blob_lf = hashlib.sha1(f"blob {len(lf)}\0".encode("ascii") + lf).hexdigest()
        if sha_lf != r["working_copy_sha256"]:
            lf_sha_mismatches.append(r["file"])
        if not (git_blob_lf == r["upstream_7f6d849_blob"] == tree_blobs.get(r["file"])):
            lf_blob_mismatches.append(r["file"])
        if r["file"].endswith("Cosmo/cosmo_design.py"):
            cosmo_design_row = {
                "file": r["file"],
                "early_0221e28_blob": r["early_0221e28_blob"],
                "upstream_7f6d849_blob": r["upstream_7f6d849_blob"],
                "local_76a0d15_blob": r["local_76a0d15_blob"],
                "tree_8337e40_blob": tree_blobs.get(r["file"]),
                "computed_lf_git_blob": git_blob_lf,
                "computed_lf_sha256": sha_lf,
                "manifest_sha256": r["working_copy_sha256"],
                "windows_checkout_crlf_lines": raw.count(b"\r\n"),
            }
    out["Q03_manifest_verify"] = {
        "py_files_checked": len(py_rows),
        "all_20_py_blobs_identical_across_early_upstream_local": all_blobs_identical_across_commits,
        "lf_sha256_matched": len(py_rows) - len(lf_sha_mismatches),
        "lf_git_blob_and_8337e40_tree_matched": len(py_rows) - len(lf_blob_mismatches),
        "lf_sha256_mismatches": lf_sha_mismatches,
        "lf_blob_mismatches": lf_blob_mismatches,
        "cosmo_design": cosmo_design_row,
    }

    return out


def main():
    out_dir = start_run(__file__)
    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cv2": cv2.__version__,
    }
    try:
        import torchvision, sklearn
        env_info["torchvision"] = torchvision.__version__
        env_info["sklearn"] = sklearn.__version__
    except Exception:
        pass

    report = {
        "env": env_info,
        "c2": run_c2_probes(),
        "c1": run_c1_probes(),
        "c3_and_encoder": run_c3_and_encoder_probes(out_dir),
    }
    out_file = out_dir / "pkg1_results.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    t01_main = report["c2"]["T01"]["main_order_after_adjust_lr"]
    t01_iso = report["c2"]["T01"]["isolated_before_adjust_lr"]
    print("T01 (main order lr=1e-3): ep1=", t01_main["epoch1_model_train_clf_eval"]["active_supervised_params_changed"],
          "/66, ep5=", t01_main["epoch5_model_eval_clf_train"]["active_supervised_params_changed"], "/66")
    print("T01 (isolated lr=1e-4/1e-3): ep1=", t01_iso["epoch1_model_train_clf_eval"]["encoder_params_changed"], "+",
          t01_iso["epoch1_model_train_clf_eval"]["clf_params_changed"],
          "ep5=", t01_iso["epoch5_model_eval_clf_train"]["encoder_params_changed"], "+",
          t01_iso["epoch5_model_eval_clf_train"]["clf_params_changed"])
    print("T01 zero-learn diff (bn_evolve / bn_frozen):",
          report["c2"]["T01"]["zero_learning_mode_toggle_20ep_bn_evolve"]["abs_diff"], "/",
          report["c2"]["T01"]["zero_learning_mode_toggle_20ep_bn_frozen"]["abs_diff"])
    print("D06 loss diff:", report["c1"]["D06"]["abs_diff_mean_loss"],
          "grad diff:", report["c1"]["D06"]["max_abs_grad_diff_float64"])
    print("D04 mixed diff:", report["c3_and_encoder"]["D04"]["joint_mlp_mixed_diff_float64"])
    f15 = report["c3_and_encoder"]["P01_P05_fig15_fig16"]
    print("Fig15a:", [(b["bar"], b["estimated_acc_pct"]) for b in f15["fig15a_bars"]])
    print("Fig15b count:", f15["fig15b_right_dots_count"],
          "min/max/span:", f15["fig15b_right_min"], f15["fig15b_right_max"], f15["fig15b_right_span"],
          "<0.58384:", f15["fig15b_below_0_58384"], "<0.50:", f15["fig15b_below_0_50"])
    print("Fig15b dots:", [(d["activity"], d["estimated_weight"]) for d in f15["fig15b_right_dots"]])
    print("Q03:", report["c3_and_encoder"]["Q03_manifest_verify"])


if __name__ == "__main__":
    main()
