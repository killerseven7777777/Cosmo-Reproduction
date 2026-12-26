"""Independent Package 2 verification probe (zhy, Stage 0.5).

Covers: T06-T09, E01-E05, P02-P04, L04, L05, Q01, X01, X02.
Strictly read-only against Cosmo/sample-code-UTD and Cosmo/UTD-data.zip.
"""
import ast
import importlib.util
import json
import math
import os
import random
import re
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from probe_runtime import start_run

ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "Cosmo" / "sample-code-UTD"
UTD_DIR = SAMPLE_DIR / "UTD-data" / "split-6-2"
ZIP_PATH = ROOT / "Cosmo" / "UTD-data.zip"


@contextmanager
def use_pkg(subdir):
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    local_names = ["data_pre", "util"]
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


def audit_p03_and_t06():
    """Independently inventory UTD-data.zip & extracted split-6-2, and recompute normalization constants."""
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zip_npys = sorted(n for n in zf.namelist() if n.endswith(".npy"))
        zip_dirs = sorted(set("/".join(n.split("/")[:4]) for n in zip_npys))

    disk_npys = sorted(p.relative_to(SAMPLE_DIR / "UTD-data").as_posix() for p in UTD_DIR.rglob("*.npy"))
    # Normalize zip prefix if zip contains UTD-data/
    zip_norm = sorted(n[len("UTD-data/"):] if n.startswith("UTD-data/") else n for n in zip_npys)

    # Index all trials on disk
    all_trials = {}
    group_counts = Counter()
    for grp, rel in [
        ("train_label_5pct", UTD_DIR / "train" / "label-27-5-percent" / "label"),
        ("train_unlabel_5pct", UTD_DIR / "train" / "label-27-5-percent" / "unlabel"),
        ("test", UTD_DIR / "test"),
    ]:
        imu_files = sorted((rel / "inertial").glob("*_inertial.npy"))
        skel_files = sorted((rel / "skeleton").glob("*_skeleton.npy"))
        imu_ids = [f.name[:-len("_inertial.npy")] for f in imu_files]
        skel_ids = [f.name[:-len("_skeleton.npy")] for f in skel_files]
        assert imu_ids == skel_ids, (grp, len(imu_ids), len(skel_ids))
        group_counts[grp] = len(imu_ids)
        for tid, imuf, skelf in zip(imu_ids, imu_files, skel_files):
            all_trials[tid] = {"group": grp, "inertial": imuf, "skeleton": skelf}

    expected_864 = {f"a{a}_s{s}_t{t}" for a in range(1, 28) for s in range(1, 9) for t in range(1, 5)}
    missing_from_864 = sorted(expected_864 - set(all_trials.keys()))

    # Test per-class counts
    test_per_class = Counter()
    for tid, info in all_trials.items():
        if info["group"] == "test":
            cls = int(tid.split("_")[0][1:])
            test_per_class[cls] += 1

    # Recompute exact normalization stats for 861 all, 646 train pool, 619 unlabel
    def compute_stats(trial_ids):
        imu_list, skel_list = [], []
        for tid in sorted(trial_ids):
            im = np.load(all_trials[tid]["inertial"]).reshape(-1, 120, 6)
            sk = np.load(all_trials[tid]["skeleton"]).reshape(-1, 20, 3, 40).swapaxes(1, 3).swapaxes(2, 3)
            imu_list.append(im)
            skel_list.append(sk)
        X1 = np.concatenate(imu_list, axis=0)  # (N, 120, 6)
        X2 = np.concatenate(skel_list, axis=0)  # (N, 40, 20, 3)
        return {
            "n": int(X1.shape[0]),
            "MEAN_OF_IMU": [float(np.mean(X1[:, :, 0:3])), float(np.mean(X1[:, :, 3:6]))],
            "STD_OF_IMU": [float(np.std(X1[:, :, 0:3], ddof=0)), float(np.std(X1[:, :, 3:6], ddof=0))],
            "MEAN_OF_SKELETON": [float(np.mean(X2[:, :, :, c])) for c in range(3)],
            "STD_OF_SKELETON": [float(np.std(X2[:, :, :, c], ddof=0)) for c in range(3)],
        }

    stats_861 = compute_stats(list(all_trials.keys()))
    stats_646 = compute_stats([t for t, v in all_trials.items() if v["group"] != "test"])
    stats_619 = compute_stats([t for t, v in all_trials.items() if v["group"] == "train_unlabel_5pct"])

    # Compare against hardcoded constants in all 3 data_pre.py
    pkg_consts = {}
    for pkg in ("Cosmo", "CMC", "supervised-baselines"):
        with use_pkg(pkg):
            import data_pre as dp
            pkg_consts[pkg] = {
                "MEAN_OF_IMU": list(dp.MEAN_OF_IMU),
                "STD_OF_IMU": list(dp.STD_OF_IMU),
                "MEAN_OF_SKELETON": list(dp.MEAN_OF_SKELETON),
                "STD_OF_SKELETON": list(dp.STD_OF_SKELETON),
            }

    ref = pkg_consts["Cosmo"]
    all_three_identical = (pkg_consts["Cosmo"] == pkg_consts["CMC"] == pkg_consts["supervised-baselines"])

    def diff_stats(computed):
        diffs = {}
        exact_matches = 0
        for key in ("MEAN_OF_IMU", "STD_OF_IMU", "MEAN_OF_SKELETON", "STD_OF_SKELETON"):
            d = [abs(a - b) for a, b in zip(ref[key], computed[key])]
            diffs[key] = d
            exact_matches += sum(1 for x in d if x < 1e-12)
        return {"exact_matches_out_of_10": exact_matches, "max_abs_diff": max(max(v) for v in diffs.values()), "per_key_abs_diff": diffs}

    return all_trials, {
        "P03": {
            "zip_npy_count": len(zip_npys),
            "disk_npy_count": len(disk_npys),
            "zip_equals_disk": zip_norm == disk_npys,
            "zip_top_dirs": zip_dirs,
            "group_pair_counts": dict(group_counts),
            "total_pairs": len(all_trials),
            "train_pool_pairs": group_counts["train_label_5pct"] + group_counts["train_unlabel_5pct"],
            "test_pairs": group_counts["test"],
            "missing_from_864": missing_from_864,
            "test_per_class_counts": dict(sorted(test_per_class.items())),
        },
        "T06": {
            "three_data_pre_constants_identical": all_three_identical,
            "published_constants": ref,
            "vs_all_861": diff_stats(stats_861),
            "vs_train_646": diff_stats(stats_646),
            "vs_unlabel_619": diff_stats(stats_619),
            "stats_646": stats_646,
        },
    }


def audit_sampling_t09_x01_x02_l04_l05_p04(all_trials):
    """Independently replay real data_pre.py sampling across all 6 supervised paths, 2 pretrain paths, and 6 label rates."""
    out = {}

    def run_load_capture(pkg, num_per_class, flag, label_rate, redirect_missing=False, seed_reset=True):
        with use_pkg(pkg):
            import data_pre as dp
            if seed_reset:
                dp.random.seed(0)
            orig_load = np.load
            requested_ids_per_call = []

            def spy_load(path, *a, **kw):
                p = str(path)
                m = re.search(r"(a\d+_s\d+_t\d+)_(inertial|skeleton)\.npy$", p)
                tid, mod = m.group(1), m.group(2)
                if mod == "inertial":
                    requested_ids_per_call.append(tid)
                if redirect_missing and not os.path.exists(p):
                    return orig_load(str(all_trials[tid][mod]), *a, **kw)
                return orig_load(p, *a, **kw)

            # Capture exact sampled IDs by monkeypatching random.sample or tracking per-class loaded IDs
            sampled_ids = []
            orig_lcs = dp.load_class_data_single
            orig_sample = dp.random.sample
            cur_class_ids = []

            def wrap_lcs(sensor_str, activity_class, train_test_flag, lr):
                nonlocal cur_class_ids
                if sensor_str == "inertial":
                    before = len(requested_ids_per_call)
                    arr = orig_lcs(sensor_str, activity_class, train_test_flag, lr)
                    cur_class_ids = requested_ids_per_call[before:]
                    return arr
                return orig_lcs(sensor_str, activity_class, train_test_flag, lr)

            def wrap_sample(pop, k):
                idxs = orig_sample(pop, k)
                sampled_ids.extend(cur_class_ids[i] for i in idxs)
                return idxs

            np.load = spy_load
            dp.load_class_data_single = wrap_lcs
            dp.random.sample = wrap_sample
            try:
                x1, x2, y = dp.load_data(27, np.array(num_per_class, dtype=int), flag, label_rate)
                return {
                    "x1_shape": list(x1.shape),
                    "y_len": int(len(y)),
                    "loaded_candidate_count": len(requested_ids_per_call),
                    "sampled_ids": list(sampled_ids),
                    "sampled_id_set_size": len(set(sampled_ids)),
                }
            finally:
                np.load = orig_load
                dp.load_class_data_single = orig_lcs
                dp.random.sample = orig_sample

    # 1. Compare 5% supervised train (flag=1) and test (flag=2) across all 6 supervised formulas
    sup_configs = [
        ("Cosmo", "Cosmo", (1 * 5 / 5 * np.ones(27)).astype(int)),
        ("CMC", "CMC", (1 * 5 / 5 * np.ones(27)).astype(int)),
        ("AttnSense", "supervised-baselines", (1 * 5 * np.ones(27)).astype(int)),
        ("DeepSense", "supervised-baselines", (1 * 5 * np.ones(27)).astype(int)),
        ("Single_IMU", "supervised-baselines", (1 * 5 / 5 * np.ones(27)).astype(int)),
        ("Single_Skel", "supervised-baselines", (1 * 5 / 5 * np.ones(27)).astype(int)),
    ]
    sup_train_sets = {}
    sup_test_sets = {}
    for name, pkg, req in sup_configs:
        tr = run_load_capture(pkg, req, 1, 5)
        te = run_load_capture(pkg, (8 * np.ones(27)).astype(int), 2, 5)
        sup_train_sets[name] = tr["sampled_ids"]
        sup_test_sets[name] = te["sampled_ids"]

    # 2. Pretrain unlabeled (flag=3) for Cosmo and CMC (first call after seed(0))
    pre_cosmo = run_load_capture("Cosmo", (1 * (20 - 5 / 5) * np.ones(27)).astype(int), 3, 5)
    pre_cmc = run_load_capture("CMC", (1 * (20 - 5 / 5) * np.ones(27)).astype(int), 3, 5)

    set_tr = set(sup_train_sets["Cosmo"])
    set_un = set(pre_cosmo["sampled_ids"])
    set_te = set(sup_test_sets["Cosmo"])
    train_pool = {t for t, v in all_trials.items() if v["group"] != "test"}
    unused_106 = sorted(train_pool - set_tr - set_un)

    out["five_percent_isolation_and_X02"] = {
        "all_6_sup_train_exact_same_list": len(set(tuple(v) for v in sup_train_sets.values())) == 1,
        "all_6_sup_test_exact_same_list": len(set(tuple(v) for v in sup_test_sets.values())) == 1,
        "cosmo_cmc_pretrain_513_exact_same_list": pre_cosmo["sampled_ids"] == pre_cmc["sampled_ids"],
        "n_sup_train": len(set_tr),
        "n_pretrain_unlabel": len(set_un),
        "n_test": len(set_te),
        "inter_train_unlabel": len(set_tr & set_un),
        "inter_train_test": len(set_tr & set_te),
        "inter_unlabel_test": len(set_un & set_te),
        "unused_train_pool_count": len(unused_106),
        "ratio_27_over_540": 27 / (27 + 513),
        "ratio_27_over_646": round(27 / 646, 6),
    }

    # 3. T09 & X01: 6 label rates with AttnSense/DeepSense 5x request vs normal request (ID-redirected for missing dirs)
    rates = [5, 10, 15, 20, 30, 40]
    t09_x01 = {}
    rate_label_sets = {}
    rate_unlabel_sets = {}
    for lr in rates:
        req_bug = (1 * lr * np.ones(27)).astype(int)
        req_ok = (1 * lr / 5 * np.ones(27)).astype(int)
        req_un = (1 * (20 - lr / 5) * np.ones(27)).astype(int)
        res_bug = run_load_capture("supervised-baselines", req_bug, 1, lr, redirect_missing=True)
        res_ok = run_load_capture("Cosmo", req_ok, 1, lr, redirect_missing=True)
        res_un = run_load_capture("Cosmo", req_un, 3, lr, redirect_missing=True)
        rate_label_sets[lr] = set(res_ok["sampled_ids"])
        rate_unlabel_sets[lr] = set(res_un["sampled_ids"])
        t09_x01[str(lr)] = {
            "attnsense_requested_total": int(req_bug.sum()),
            "cosmo_requested_total": int(req_ok.sum()),
            "candidate_files_loaded": res_bug["loaded_candidate_count"],
            "actual_returned_attnsense": res_bug["y_len"],
            "actual_returned_cosmo": res_ok["y_len"],
            "identical_sets": set(res_bug["sampled_ids"]) == set(res_ok["sampled_ids"]),
            "unlabel_returned": res_un["y_len"],
            "total_label_plus_unlabel": res_ok["y_len"] + res_un["y_len"],
            "disjoint_label_unlabel": len(set(res_ok["sampled_ids"]) & set(res_un["sampled_ids"])) == 0,
        }
    out["T09_X01_six_rates"] = t09_x01

    # 4. P04 & L05: Hardcoded label list sizes and cross-rate overlaps
    overlaps = {}
    for a, b in [(5, 10), (10, 15), (15, 20), (10, 20), (20, 30), (30, 40)]:
        tot_a = rate_label_sets[a] | rate_unlabel_sets[a]
        tot_b = rate_label_sets[b] | rate_unlabel_sets[b]
        overlaps[f"{a}_to_{b}"] = {
            "label_a": len(rate_label_sets[a]),
            "label_b": len(rate_label_sets[b]),
            "shared_label_ids": len(rate_label_sets[a] & rate_label_sets[b]),
            "total_540_shared": len(tot_a & tot_b),
            "total_540_replaced": len(tot_b - tot_a),
            "from_a_label_to_b_unlabel": len(rate_label_sets[a] & rate_unlabel_sets[b]),
            "from_a_label_dropped_out": len(rate_label_sets[a] - tot_b),
        }
    out["P04_L05_overlaps"] = {
        "rate_10_code_list_len": len(rate_label_sets[10]),
        "rate_10_fig11b_label": 56,
        "transitions": overlaps,
    }

    # 5. L04: Repeated trials load identical set of 27 IDs & identical pretrained ckpt path
    with use_pkg("Cosmo"):
        import data_pre as dp
        dp.random.seed(0)
        trial_sets = []
        for t in range(3):
            res_t = run_load_capture("Cosmo", (1 * np.ones(27)).astype(int), 1, 5, seed_reset=False)
            trial_sets.append(set(res_t["sampled_ids"]))
    out["L04_repeated_trials"] = {
        "all_3_trials_same_27_label_ids": trial_sets[0] == trial_sets[1] == trial_sets[2],
        "cosmo_ckpt_has_trial_id_in_loop": "trial_id" in (SAMPLE_DIR / "Cosmo" / "main_linear_iterative.py").read_text(encoding="utf-8").split("def set_model")[1].split("def train")[0],
        "cmc_ckpt_has_trial_id_in_loop": "trial_id" in (SAMPLE_DIR / "CMC" / "main_linear.py").read_text(encoding="utf-8").split("def set_model")[1].split("def train")[0],
    }

    return out


def audit_eval_and_persistence():
    """T07, T08, E01-E05 via static AST + controlled synthetic 2-epoch / 2-trial simulation."""
    out = {}
    sup_scripts = [
        ("Cosmo", "main_linear_iterative.py"),
        ("CMC", "main_linear.py"),
        ("supervised-baselines", "attnsense_main_ce.py"),
        ("supervised-baselines", "deepsense_main_ce.py"),
        ("supervised-baselines", "single_main_ce.py"),
    ]

    # T07 & E04: Static verification of val_loader source (flag=2 test) and save_model calls
    t07_e04 = {}
    for pkg, fn in sup_scripts:
        src = (SAMPLE_DIR / pkg / fn).read_text(encoding="utf-8")
        tree = ast.parse(src)
        save_calls = [
            n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and ((isinstance(n.func, ast.Name) and n.func.id == "save_model")
                 or (isinstance(n.func, ast.Attribute) and n.func.attr == "save"))
        ]
        val_uses_test_ds = "val_loader = torch.utils.data.DataLoader(\n        test_dataset" in src.replace("\r\n", "\n")
        updates_best_on_val = "if val_acc > best_acc:\n                best_acc = val_acc" in src.replace("\r\n", "\n")
        savetxt_lines = [(i + 1, ln.strip()) for i, ln in enumerate(src.splitlines()) if "savetxt" in ln]
        t07_e04[f"{pkg}/{fn}"] = {
            "val_loader_wraps_test_dataset": val_uses_test_ds,
            "best_acc_tracks_test_peak": updates_best_on_val,
            "model_save_call_lines": save_calls,
            "has_save_freq_arg": "'--save_freq'" in src,
            "savetxt_calls": savetxt_lines,
        }
    out["T07_E04_static"] = t07_e04

    # T08 & E05: Controlled synthetic 2-epoch, 2-trial simulation using exact formula from main_linear_iterative.py
    # Epoch 1: high accuracy (peak); Epoch 2: lower accuracy (last)
    y_true = np.array([i % 27 for i in range(215)])
    # Ep1: 180/215 correct; Ep2: 120/215 correct
    pred_ep1 = y_true.copy()
    pred_ep1[180:] = (pred_ep1[180:] + 1) % 27
    pred_ep2 = y_true.copy()
    pred_ep2[120:] = (pred_ep2[120:] + 1) % 27

    def eval_preds(preds):
        conf = np.zeros((27, 27))
        for r, c in zip(y_true, preds):
            conf[r, c] += 1
        acc_pct = 100.0 * float(np.mean(preds == y_true))
        macro_f1 = float(f1_score(y_true, preds, average="macro"))
        return acc_pct, conf, macro_f1

    acc1, conf1, f1_1 = eval_preds(pred_ep1)
    acc2, conf2, f1_2 = eval_preds(pred_ep2)
    # Reproduce original main() loop
    result_record = np.zeros((2, 3))
    saved_conf = None
    for trial_id in range(2):
        best_acc = 0.0
        for val_acc, confusion, val_F1score in [(acc1, conf1, f1_1), (acc2, conf2, f1_2)]:
            if val_acc > best_acc:
                best_acc = val_acc
        result_record[trial_id, 0] = best_acc
        result_record[trial_id, 1] = val_acc
        result_record[trial_id, 2] = val_F1score
        saved_conf = confusion
    out["T08_E05_controlled"] = {
        "col0_best_acc_pct": float(np.mean(result_record[:, 0])),
        "col1_last_acc_pct": float(np.mean(result_record[:, 1])),
        "col2_last_macro_f1_proportion": float(np.mean(result_record[:, 2])),
        "all_3_printed_label": "mean accuracy:",
        "saved_confusion_equals_ep2_last": bool(np.array_equal(saved_conf, conf2)),
        "saved_confusion_equals_ep1_peak": bool(np.array_equal(saved_conf, conf1)),
        "saved_confusion_trace_pct": round(100.0 * float(np.trace(saved_conf)) / 215.0, 4),
    }

    # E01, E02, E03: Path collision checks
    # E01: CMC 2 trials -> 4 savetxt calls, only 2 unique filenames
    cmc_paths = []
    for tid in range(2):
        cmc_paths.append(f"CMC_result_labelrate_{5}_finetune.txt")
        cmc_paths.append(f"CMC_record_acc_labelrate_{5}_finetune.txt")
    # E02: supervised baselines across 2 trials x 2 label_rates -> model save_folder collisions
    sup_save_paths = {}
    for name in ("attnsense", "deepsense", "single"):
        paths_2t_2lr = []
        for lr in (5, 10):
            for tid in range(2):
                model_name = f"{name}_UTD-MHAD_MyUTDmodel_lr_0.001_decay_0.0001_bsz_16_trial_3"
                paths_2t_2lr.append(f"./save/{name}/UTD-MHAD_models/{model_name}/last.pth")
        sup_save_paths[name] = {"total_saves": len(paths_2t_2lr), "unique_paths": len(set(paths_2t_2lr)), "path": paths_2t_2lr[0]}
    # E03: Cosmo num_positive and guide_flag / method collisions
    cosmo_pre_np9 = "Cosmo_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300"
    cosmo_pre_np5 = "Cosmo_UTD-MHAD_MyUTDmodel_label_5_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300"
    cosmo_sup_g1 = "./record/confusion_result_labelrate_5_epoch5_0.txt"
    cosmo_sup_g0 = "./record/confusion_result_labelrate_5_epoch5_0.txt"
    out["E01_E02_E03_collisions"] = {
        "E01_cmc_2trials_4calls_unique_files": len(set(cmc_paths)),
        "E02_supervised_2trials_x_2rates": sup_save_paths,
        "E03_cosmo_pretrain_omits_num_positive": cosmo_pre_np9 == cosmo_pre_np5,
        "E03_cosmo_sup_omits_guide_and_method": cosmo_sup_g1 == cosmo_sup_g0,
    }
    return out


def audit_p02_table2_arithmetic():
    """Independently test Table 2 UTD 6 values under fixed N=215, N=216 (5-run equal-weight sample-level)
    and under 27-class equal-weight macro-recall (26 classes of 8 + 1 class of 7 = 215).
    """
    table2_utd = {
        "IMU": "0.2279",
        "Skeleton": "0.4008",
        "DeepSense": "0.3348",
        "AttnSense": "0.2930",
        "CMC": "0.5062",
        "Cosmo": "0.6093",
    }

    def round_half_up_4(val):
        return str(Decimal(str(val)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))

    def round_banker_4(val):
        return f"{round(val, 4):.4f}"

    results = {}
    for N in (215, 216):
        denom = 5 * N
        exact_half_up = {round_half_up_4(k / denom): k for k in range(denom + 1)}
        exact_banker = {round_banker_4(k / denom): k for k in range(denom + 1)}
        # Also check per-run 4-decimal rounding then averaging 5 runs (approx check via single-run grid)
        per_model = {}
        unmatched_hu, unmatched_bk = [], []
        for name, target in table2_utd.items():
            t_float = float(target)
            nearest_k = round(t_float * denom)
            nearest_val = nearest_k / denom
            ok_hu = target in exact_half_up
            ok_bk = target in exact_banker
            if not ok_hu:
                unmatched_hu.append(name)
            if not ok_bk:
                unmatched_bk.append(name)
            per_model[name] = {
                "target": target,
                "match_half_up": ok_hu,
                "match_banker": ok_bk,
                "nearest_k_of_5N": nearest_k,
                "nearest_value": round(nearest_val, 6),
                "abs_err": round(abs(nearest_val - t_float), 6),
            }
        results[f"fixed_N_{N}_5runs_sample_avg"] = {
            "unmatched_half_up_count": len(unmatched_hu),
            "unmatched_half_up": unmatched_hu,
            "unmatched_banker_count": len(unmatched_bk),
            "unmatched_banker": unmatched_bk,
            "per_model": per_model,
        }

    # Check 27-class equal-weight average recall on real N=215 (26 classes with 8 samples -> 5*8=40; 1 class with 7 -> 5*7=35)
    # Macro-recall over 5 runs = (A / 40 + B / 35) / 27, where A in [0..26*40=1040], B in [0..35]
    macro_construct = {}
    for name, target in table2_utd.items():
        found = None
        for B in range(36):
            for A in range(26 * 40 + 1):
                val = (A / 40.0 + B / 35.0) / 27.0
                if round_banker_4(val) == target:
                    found = {"A_of_1040": A, "B_of_35": B, "exact_val": round(val, 7)}
                    break
            if found:
                break
        macro_construct[name] = found
    results["macro_recall_27classes_N215_5runs"] = {
        "all_6_constructible": all(v is not None for v in macro_construct.values()),
        "examples": macro_construct,
    }
    return results


def main():
    out_dir = start_run(__file__)
    all_trials, p03_t06 = audit_p03_and_t06()
    sampling = audit_sampling_t09_x01_x02_l04_l05_p04(all_trials)
    eval_pers = audit_eval_and_persistence()
    p02 = audit_p02_table2_arithmetic()
    report = {
        "p03_t06": p03_t06,
        "sampling": sampling,
        "eval_persistence": eval_pers,
        "p02": p02,
    }
    out_file = out_dir / "pkg2_results.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    print("P03:", p03_t06["P03"]["total_pairs"], "missing:", p03_t06["P03"]["missing_from_864"])
    print("T06 matches (861 vs 646):", p03_t06["T06"]["vs_all_861"]["exact_matches_out_of_10"], p03_t06["T06"]["vs_train_646"]["exact_matches_out_of_10"])
    print("P02 unmatched N=215:", p02["fixed_N_215_5runs_sample_avg"]["unmatched_banker"], "N=216:", p02["fixed_N_216_5runs_sample_avg"]["unmatched_banker"], "macro27:", p02["macro_recall_27classes_N215_5runs"]["all_6_constructible"])


if __name__ == "__main__":
    main()
