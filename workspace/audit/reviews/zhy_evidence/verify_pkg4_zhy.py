"""Extended independent verification script for Package 4 (zhy, Stage 0.5).

Covers: D07, L02, L03, L06, L07, L08, L09, L10.
Strictly read-only against Cosmo/ (uses sys.dont_write_bytecode or python -B).
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from probe_runtime import start_run

ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "Cosmo" / "sample-code-UTD"
UTD_DIR = SAMPLE_DIR / "UTD-data" / "split-6-2"
ZIP_PATH = ROOT / "Cosmo" / "UTD-data.zip"
README_PATH = Path(__file__).resolve().parent / "upstream_README_7f6d849.md"
LICENSE_PATH = ROOT / "Cosmo" / "LICENSE"


@contextmanager
def use_pkg(subdir):
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    local_names = [
        "data_pre",
        "util",
        "cosmo_model_guide",
        "cosmo_design",
        "cmc_model",
        "cmc_design",
        "attnsense_model",
        "deepsense_model",
        "single_model",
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


def parse_all_arguments_with_lines(path):
    """Extract all add_argument calls with exact line numbers, types, defaults, choices."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    args = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                flag = node.args[0].value
                info = {"line": node.lineno}
                for kw in node.keywords:
                    if kw.arg in ("default", "choices", "action"):
                        try:
                            info[kw.arg] = ast.literal_eval(kw.value)
                        except Exception:
                            info[kw.arg] = ast.dump(kw.value)
                    elif kw.arg == "type":
                        info["type"] = kw.value.id if isinstance(kw.value, ast.Name) else ast.dump(kw.value)
                args[flag] = info
    return args


def verify_d07():
    entries = [
        ("Cosmo", "main_con.py"),
        ("Cosmo", "main_linear_iterative.py"),
        ("CMC", "main_con.py"),
        ("CMC", "main_linear.py"),
        ("supervised-baselines", "attnsense_main_ce.py"),
        ("supervised-baselines", "deepsense_main_ce.py"),
        ("supervised-baselines", "single_main_ce.py"),
    ]
    keys = [
        "--batch_size",
        "--learning_rate",
        "--epochs",
        "--lr_decay_epochs",
        "--lr_decay_rate",
        "--weight_decay",
        "--momentum",
        "--trial",
        "--num_workers",
        "--iterative_epochs",
        "--label_rate",
        "--num_class",
        "--num_positive",
        "--temp",
        "--guide_flag",
        "--method",
        "--dataset",
        "--ckpt",
    ]
    full_defaults = {}
    ckpt_hardcodes = {}
    for pkg, fn in entries:
        p = SAMPLE_DIR / pkg / fn
        d = parse_all_arguments_with_lines(p)
        full_defaults[f"{pkg}/{fn}"] = {k: d[k] for k in keys if k in d}
        lines = p.read_text(encoding="utf-8").splitlines()
        for idx, ln in enumerate(lines, 1):
            if "ckpt_path =" in ln:
                ckpt_hardcodes[f"{pkg}/{fn}"] = {"line": idx, "code": ln.strip()}

    # Compute exact sample counts on UTD 5% via actual data_pre
    with use_pkg("Cosmo"):
        import data_pre as dp
        x1_l, _, y_l = dp.load_data(27, np.ones(27, dtype=int), 1, 5)
        x1_u, _, y_u = dp.load_data(27, (19 * np.ones(27)).astype(int), 3, 5)
        x1_t, _, y_t = dp.load_data(27, (8 * np.ones(27)).astype(int), 2, 5)
    n_labeled_5 = int(len(y_l))
    n_unlabeled_5 = int(len(y_u))
    n_test = int(len(y_t))

    def step_summary(n_samples, bsz, epochs, lr, decay_epochs, decay_rate):
        steps_per_ep = math.ceil(n_samples / bsz)
        last_batch = n_samples % bsz or bsz
        total_steps = steps_per_ep * epochs
        lrs = []
        for ep in range(1, epochs + 1):
            s = sum(ep > d for d in decay_epochs)
            lrs.append(lr * (decay_rate ** s))
        return {
            "n_samples": n_samples,
            "batch_size": bsz,
            "epochs": epochs,
            "steps_per_epoch": steps_per_ep,
            "last_batch_size": last_batch,
            "total_steps": total_steps,
            "lr_epoch_1": lrs[0],
            "lr_epoch_last": lrs[-1],
            "effective_lr_step_sum": round(sum(lrs) * steps_per_ep, 6),
        }

    budgets = {
        "stage1_paper_bsz64_300ep": step_summary(n_unlabeled_5, 64, 300, 0.01, [100, 200, 300], 0.9),
        "stage1_cosmo_default_and_readme_bsz32_300ep": step_summary(n_unlabeled_5, 32, 300, 0.01, [100, 200, 300], 0.9),
        "stage1_cmc_default_bsz27_300ep": step_summary(n_unlabeled_5, 27, 300, 0.01, [100, 200, 300], 0.9),
        "stage1_cmc_readme_bsz32_300ep": step_summary(n_unlabeled_5, 32, 300, 0.01, [100, 200, 300], 0.9),
        "stage2_cosmo_default_and_readme_bsz16_500ep": step_summary(n_labeled_5, 16, 500, 0.001, [350, 400, 450], 0.9),
        "stage2_cmc_default_bsz27_500ep": step_summary(n_labeled_5, 27, 500, 0.001, [350, 400, 450], 0.9),
        "stage2_cmc_readme_bsz16_500ep": step_summary(n_labeled_5, 16, 500, 0.001, [350, 400, 450], 0.9),
        "supervised_baselines_default_and_readme_bsz16_300ep": step_summary(n_labeled_5, 16, 300, 0.001, [350, 400, 450], 0.1),
    }

    # Check multi-rate step budget comparison (CMC default bsz=27 vs Cosmo/README bsz=16 vs Supervised 300ep)
    multi_rate_steps = {}
    for rate in (5, 10, 15, 20, 30, 40):
        n_lab = 27 * (rate // 5)
        multi_rate_steps[str(rate)] = {
            "n_labeled": n_lab,
            "Cosmo_or_CMC_readme_bsz16_500ep": math.ceil(n_lab / 16) * 500,
            "CMC_default_bsz27_500ep": math.ceil(n_lab / 27) * 500,
            "Supervised_bsz16_300ep": math.ceil(n_lab / 16) * 300,
            "bsz16_last_batch_size": n_lab % 16 or 16,
        }

    return {
        "actual_sample_counts_5pct": {
            "labeled_train": n_labeled_5,
            "unlabeled_train": n_unlabeled_5,
            "test": n_test,
        },
        "script_defaults": full_defaults,
        "ckpt_hardcodes": ckpt_hardcodes,
        "step_budgets_5pct": budgets,
        "multi_rate_step_budgets": multi_rate_steps,
    }


def verify_l02():
    # Inspect UTD-data.zip cleanly (separating real entries from __MACOSX)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        all_names = zf.namelist()
        real_names = [n for n in all_names if not n.startswith("__MACOSX/")]
        macosx_names = [n for n in all_names if n.startswith("__MACOSX/")]
        train_dirs_clean = sorted(set(
            n.split("/")[3]
            for n in real_names
            if n.startswith("UTD-data/split-6-2/train/") and len(n.split("/")) > 4
        ))
        zip_npy = {
            n for n in real_names if n.endswith(".npy")
        }
        zip_ds_store = [n for n in real_names if n.endswith(".DS_Store")]

    # Compare zip .npy files against extracted UTD-data/
    extracted_npy = {
        "UTD-data/" + p.relative_to(SAMPLE_DIR / "UTD-data").as_posix()
        for p in (SAMPLE_DIR / "UTD-data").rglob("*.npy")
    }

    # Gather all train pool IDs (label + unlabel) for both inertial and skeleton
    label_imu = {f.name[:-len("_inertial.npy")] for f in (UTD_DIR / "train/label-27-5-percent/label/inertial").glob("*.npy")}
    label_skel = {f.name[:-len("_skeleton.npy")] for f in (UTD_DIR / "train/label-27-5-percent/label/skeleton").glob("*.npy")}
    unlabel_imu = {f.name[:-len("_inertial.npy")] for f in (UTD_DIR / "train/label-27-5-percent/unlabel/inertial").glob("*.npy")}
    unlabel_skel = {f.name[:-len("_skeleton.npy")] for f in (UTD_DIR / "train/label-27-5-percent/unlabel/skeleton").glob("*.npy")}
    test_imu = {f.name[:-len("_inertial.npy")] for f in (UTD_DIR / "test/inertial").glob("*.npy")}
    test_skel = {f.name[:-len("_skeleton.npy")] for f in (UTD_DIR / "test/skeleton").glob("*.npy")}

    train_pool_imu = label_imu | unlabel_imu
    train_pool_skel = label_skel | unlabel_skel

    # Compare all three data_pre.py label_rate blocks
    dp_blocks = {}
    for pkg in ("Cosmo", "CMC", "supervised-baselines"):
        src = (SAMPLE_DIR / pkg / "data_pre.py").read_text(encoding="utf-8")
        blocks = re.findall(r"label_rate == (\d+):\s+train_folder = '([^']+)'\s+label_file_name = \[(.*?)\]", src, re.S)
        dp_blocks[pkg] = {
            r: (folder, re.findall(r"'(a\d+_s\d+_t\d+)'", body))
            for r, folder, body in blocks
        }
    all_three_identical = (dp_blocks["Cosmo"] == dp_blocks["CMC"] == dp_blocks["supervised-baselines"])

    # Check each rate in detail and actually trigger FileNotFoundError / UnboundLocalError
    rate_checks = {}
    with use_pkg("Cosmo"):
        import data_pre as dp
        for rate_s, (folder, ids) in dp_blocks["Cosmo"].items():
            rate = int(rate_s)
            per_class_counts = {}
            subjects = set()
            for tid in ids:
                m = re.match(r"a(\d+)_s(\d+)_t(\d+)", tid)
                a, s = int(m.group(1)), int(m.group(2))
                per_class_counts[a] = per_class_counts.get(a, 0) + 1
                subjects.add(s)
            # Test runtime load for train_test_flag=1 and 3
            load_err_flag1 = None
            load_err_flag3 = None
            try:
                dp.load_class_data_single("inertial", 0, 1, rate)
            except Exception as e:
                load_err_flag1 = f"{type(e).__name__}: {e}"
            try:
                dp.load_class_data_single("inertial", 0, 3, rate)
            except Exception as e:
                load_err_flag3 = f"{type(e).__name__}: {e}"

            rate_checks[rate_s] = {
                "train_folder": folder,
                "exists_in_zip_and_extracted": folder in train_dirs_clean,
                "count": len(ids),
                "unique_count": len(set(ids)),
                "expected_per_class": rate // 5,
                "all_27_classes_exact_count": (
                    len(per_class_counts) == 27
                    and all(v == rate // 5 for v in per_class_counts.values())
                ),
                "subjects_used": sorted(subjects),
                "overlap_with_test_pool": sorted(set(ids) & (test_imu | test_skel)),
                "all_in_5pct_train_pool_imu": set(ids).issubset(train_pool_imu),
                "all_in_5pct_train_pool_skel": set(ids).issubset(train_pool_skel),
                "runtime_flag1_error": load_err_flag1,
                "runtime_flag3_error": load_err_flag3,
            }
        # Test unsupported label_rate=25
        unsupported_err = None
        try:
            dp.load_class_data_single("inertial", 0, 1, 25)
        except Exception as e:
            unsupported_err = f"{type(e).__name__}: {e}"

    return {
        "zip_total_entries": len(all_names),
        "zip_real_entries": len(real_names),
        "zip_macosx_entries": len(macosx_names),
        "zip_ds_store_files": zip_ds_store,
        "zip_train_dirs_excluding_macosx": train_dirs_clean,
        "zip_npy_count": len(zip_npy),
        "extracted_npy_count": len(extracted_npy),
        "zip_equals_extracted_npy_set": zip_npy == extracted_npy,
        "pool_counts": {
            "label_5pct_imu": len(label_imu),
            "label_5pct_skel": len(label_skel),
            "unlabel_5pct_imu": len(unlabel_imu),
            "unlabel_5pct_skel": len(unlabel_skel),
            "label_unlabel_disjoint": len(label_imu & unlabel_imu) == 0,
            "train_pool_total": len(train_pool_imu),
            "test_pool_total": len(test_imu),
            "train_test_disjoint": len(train_pool_imu & test_imu) == 0,
            "total_valid_utd_samples": len(train_pool_imu) + len(test_imu),
        },
        "all_three_data_pre_identical_rate_tables": all_three_identical,
        "rate_checks": rate_checks,
        "unsupported_rate_25_error": unsupported_err,
    }


def verify_l03():
    cosmo_root = ROOT / "Cosmo"
    top_entries = sorted(p.name for p in cosmo_root.iterdir())
    py_files = sorted(str(p.relative_to(SAMPLE_DIR).as_posix()) for p in SAMPLE_DIR.rglob("*.py"))

    # Search for keywords across all 20 .py files
    keywords = {
        "hopkins": r"hopkins",
        "silhouette_or_kmeans": r"silhouette|kmeans|KMeans",
        "usc_mention": r"USC",
        "ours_mention": r"'ours'",
        "cpc_mention": r"\bCPC\b|predictive",
        "jetson_or_tx2": r"jetson|tx2|energy|power",
        "radar_or_depth": r"radar|depth",
        "guide_hardcode_03_07": r"0\.3,\s*0\.7",
    }
    hits = {k: [] for k in keywords}
    for rel in py_files:
        lines = (SAMPLE_DIR / rel).read_text(encoding="utf-8").splitlines()
        for lineno, ln in enumerate(lines, 1):
            for k, pat in keywords.items():
                if re.search(pat, ln, re.I):
                    hits[k].append(f"{rel}:{lineno}: {ln.strip()}")

    readme_lines = README_PATH.read_text(encoding="utf-8").splitlines()
    readme_blob_sha1 = hashlib.sha1(
        f"blob {README_PATH.stat().st_size}\0".encode() + README_PATH.read_bytes()
    ).hexdigest()

    return {
        "cosmo_top_level_entries": top_entries,
        "total_py_files": len(py_files),
        "py_files": py_files,
        "has_cosmo_readme_in_working_tree": (cosmo_root / "README.md").exists(),
        "has_cosmo_materials_in_working_tree": (cosmo_root / "materials").exists(),
        "locked_readme_git_blob_sha1": readme_blob_sha1,
        "readme_scope_lines": [
            (28, readme_lines[27]),
            (88, readme_lines[87]),
        ],
        "keyword_hits_in_20_py_files": hits,
    }


def verify_l06():
    readme_lines = README_PATH.read_text(encoding="utf-8").splitlines()
    cmc_actual = sorted(p.name for p in (SAMPLE_DIR / "CMC").glob("*.py"))
    cosmo_actual = sorted(p.name for p in (SAMPLE_DIR / "Cosmo").glob("*.py"))
    sup_actual = sorted(p.name for p in (SAMPLE_DIR / "supervised-baselines").glob("*.py"))

    # Parse filenames mentioned under CMC block (lines 38-44)
    cmc_tree_block = [(i, readme_lines[i - 1]) for i in range(38, 45)]
    cmc_tree_names = [re.search(r"--\s+([\w\.]+)", ln).group(1) for _, ln in cmc_tree_block[1:]]
    quickstart_cmc = [(i, readme_lines[i - 1]) for i in range(72, 78)]

    return {
        "cmc_tree_block": cmc_tree_block,
        "cmc_tree_listed_files": cmc_tree_names,
        "cmc_actual_files": cmc_actual,
        "tree_only_nonexistent": sorted(set(cmc_tree_names) - set(cmc_actual)),
        "actual_only_missing_in_tree": sorted(set(cmc_actual) - set(cmc_tree_names)),
        "cmc_quickstart_block": quickstart_cmc,
        "cosmo_actual_files": cosmo_actual,
        "supervised_actual_files": sup_actual,
    }


def verify_l07():
    readme_lines = README_PATH.read_text(encoding="utf-8").splitlines()
    lic_lines = LICENSE_PATH.read_text(encoding="utf-8").splitlines()
    full_lic = "\n".join(lic_lines)
    return {
        "readme_citation_lines_97_100": [(i, readme_lines[i - 1]) for i in range(97, 101)],
        "license_full_text_lines": [(i, ln) for i, ln in enumerate(lic_lines, 1)],
        "license_grants_sell_and_sublicense": ("sublicense" in full_lic and "sell" in full_lic),
        "readme_restricts_non_commercial_academic": "non-commercial, academic research only" in readme_lines[97],
    }


def verify_l08():
    # 1. Static check of num_workers and val_loader shuffle across all 7 scripts
    entries = [
        ("Cosmo", "main_con.py"),
        ("Cosmo", "main_linear_iterative.py"),
        ("CMC", "main_con.py"),
        ("CMC", "main_linear.py"),
        ("supervised-baselines", "attnsense_main_ce.py"),
        ("supervised-baselines", "deepsense_main_ce.py"),
        ("supervised-baselines", "single_main_ce.py"),
    ]
    loader_info = {}
    for pkg, fn in entries:
        lines = (SAMPLE_DIR / pkg / fn).read_text(encoding="utf-8").splitlines()
        nw_line = next((i for i, ln in enumerate(lines, 1) if "'--num_workers'" in ln), None)
        val_lines = []
        for i, ln in enumerate(lines, 1):
            if "val_loader =" in ln:
                snippet = " ".join(lines[i - 1 : i + 3])
                val_lines.append({"line": i, "has_shuffle_true": "shuffle=True" in snippet, "snippet": snippet.strip()})
        loader_info[f"{pkg}/{fn}"] = {
            "num_workers_line": nw_line,
            "val_loader": val_lines,
        }

    # 2. Check dataset __getitem__ return tuple length in all 3 data_pre.py
    dataset_sigs = {}
    for pkg in ("Cosmo", "CMC", "supervised-baselines"):
        src = (SAMPLE_DIR / pkg / "data_pre.py").read_text(encoding="utf-8")
        returns = re.findall(r"return\s+sensor_data.*", src)
        dataset_sigs[f"{pkg}/data_pre.py"] = returns

    # 3. Empirical test on real 215 UTD test samples using real AttnSense MyUTDmodel in eval() mode
    with use_pkg("supervised-baselines"):
        import data_pre as dp
        from attnsense_model import MyUTDmodel

        # Collect actual test sample IDs in load order
        orig_load = np.load
        test_ids = []
        def spy(path, *a, **kw):
            m = re.search(r"(a\d+_s\d+_t\d+)_inertial\.npy$", str(path))
            if m:
                test_ids.append(m.group(1))
            return orig_load(path, *a, **kw)
        np.load = spy
        try:
            # Note: data_pre.load_data does random.sample per class; capture exact sample order
            dp.random.seed(0)
            x1_test, x2_test, y_test = dp.load_data(27, (8 * np.ones(27)).astype(int), 2, 5)
        finally:
            np.load = orig_load

        # Load real 5% labeled train set (27 samples) and run a few SGD steps on real MyUTDmodel
        # so the eval-mode model produces genuinely diverse multi-class predictions on the 215 test samples
        dp.random.seed(0)
        x1_tr, x2_tr, y_tr = dp.load_data(27, np.ones(27, dtype=int), 1, 5)
        torch.manual_seed(42)
        model = MyUTDmodel(input_size=1, num_classes=27)
        criterion = torch.nn.CrossEntropyLoss()
        optim_tmp = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        tr_ds = dp.Multimodal_dataset(x1_tr, x2_tr, y_tr)
        tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=16, num_workers=0, shuffle=True)
        model.train()
        for _ in range(8):
            for s1_b, s2_b, y_b in tr_loader:
                optim_tmp.zero_grad()
                out_b, _, _ = model(s1_b.float(), s2_b.float())
                loss_b = criterion(out_b, y_b)
                loss_b.backward()
                optim_tmp.step()
        model.eval()

        base_ds = dp.Multimodal_dataset(x1_test, x2_test, y_test)

        class IndexedDataset(torch.utils.data.Dataset):
            def __init__(self, ds):
                self.ds = ds
            def __len__(self):
                return len(self.ds)
            def __getitem__(self, idx):
                s1, s2, y = self.ds[idx]
                return s1, s2, y, idx

        idx_ds = IndexedDataset(base_ds)

        def eval_pass(shuffle, seed=None):
            if seed is not None:
                torch.manual_seed(seed)
            loader = torch.utils.data.DataLoader(idx_ds, batch_size=16, num_workers=0, shuffle=shuffle)
            labels_raw, preds_raw, ids_raw = [], [], []
            logits_by_id = {}
            preds_by_id = {}
            labels_by_id = {}
            loss_sum, count = 0.0, 0
            confusion = np.zeros((27, 27), dtype=int)
            with torch.no_grad():
                for s1, s2, y, sid in loader:
                    out, _, _ = model(s1.float(), s2.float())
                    loss = criterion(out, y)
                    bsz = y.shape[0]
                    loss_sum += loss.item() * bsz
                    count += bsz
                    pred = out.max(1)[1].numpy()
                    y_np = y.numpy()
                    sid_np = sid.numpy()
                    out_np = out.numpy()
                    labels_raw.extend(y_np.tolist())
                    preds_raw.extend(pred.tolist())
                    ids_raw.extend(sid_np.tolist())
                    for j in range(bsz):
                        confusion[y_np[j], pred[j]] += 1
                        i_id = int(sid_np[j])
                        preds_by_id[i_id] = int(pred[j])
                        labels_by_id[i_id] = int(y_np[j])
                        logits_by_id[i_id] = out_np[j]
            acc = float(np.mean(np.array(labels_raw) == np.array(preds_raw))) * 100.0
            f1 = float(f1_score(labels_raw, preds_raw, average="macro"))
            restored_preds = [preds_by_id[i] for i in range(len(idx_ds))]
            restored_labels = [labels_by_id[i] for i in range(len(idx_ds))]
            restored_logits = np.stack([logits_by_id[i] for i in range(len(idx_ds))], axis=0)
            return {
                "acc": acc,
                "macro_f1": f1,
                "avg_loss": loss_sum / count,
                "confusion": confusion,
                "preds_raw": preds_raw,
                "labels_raw": labels_raw,
                "ids_raw": ids_raw,
                "restored_preds": restored_preds,
                "restored_labels": restored_labels,
                "restored_logits": restored_logits,
            }

        ref = eval_pass(shuffle=False)
        unique_ref_preds = sorted(set(ref["preds_raw"]))
        shuf_results = {}
        for seed in (0, 1, 2026):
            r = eval_pass(shuffle=True, seed=seed)
            shuf_results[f"seed_{seed}"] = {
                "acc_equal": r["acc"] == ref["acc"],
                "macro_f1_equal": r["macro_f1"] == ref["macro_f1"],
                "confusion_equal": bool(np.array_equal(r["confusion"], ref["confusion"])),
                "loss_abs_diff": float(abs(r["avg_loss"] - ref["avg_loss"])),
                "raw_pred_order_matches_ref": r["preds_raw"] == ref["preds_raw"],
                "raw_pred_mismatch_count": int(sum(a != b for a, b in zip(r["preds_raw"], ref["preds_raw"]))),
                "raw_label_order_matches_ref": r["labels_raw"] == ref["labels_raw"],
                "first_10_shuffled_ids": r["ids_raw"][:10],
                "restored_pred_exact_match": r["restored_preds"] == ref["restored_preds"],
                "restored_label_exact_match": r["restored_labels"] == ref["restored_labels"],
                "restored_logits_max_abs_diff": float(np.max(np.abs(r["restored_logits"] - ref["restored_logits"]))),
            }

        # 4. Check RNG consumption side-effect of val_loader(shuffle=True)
        torch.manual_seed(123)
        _ = list(torch.utils.data.DataLoader(base_ds, batch_size=16, num_workers=0, shuffle=False))
        next_train_perm_after_noshuf = torch.randperm(27).tolist()

        torch.manual_seed(123)
        _ = list(torch.utils.data.DataLoader(base_ds, batch_size=16, num_workers=0, shuffle=True))
        next_train_perm_after_shuf = torch.randperm(27).tolist()

        # 5. Benchmark num_workers=0 vs num_workers=2 on Windows (avoid 16-process OOM, record CPU count)
        t0 = time.perf_counter()
        _ = [b for b in torch.utils.data.DataLoader(base_ds, batch_size=16, num_workers=0, shuffle=False)]
        t_nw0 = time.perf_counter() - t0

        t1 = time.perf_counter()
        nw2_err = None
        try:
            _ = [b for b in torch.utils.data.DataLoader(base_ds, batch_size=16, num_workers=2, shuffle=False)]
            t_nw2 = time.perf_counter() - t1
        except Exception as e:
            t_nw2 = None
            nw2_err = f"{type(e).__name__}: {e}"

    return {
        "cpu_count": os.cpu_count(),
        "loader_info": loader_info,
        "dataset_return_signatures": dataset_sigs,
        "eval_ref_metrics": {
            "n_test_samples": len(y_test),
            "unique_pred_classes": len(unique_ref_preds),
            "pred_classes_sample": unique_ref_preds[:10],
            "acc": ref["acc"],
            "macro_f1": ref["macro_f1"],
            "avg_loss": ref["avg_loss"],
        },
        "shuffle_vs_ref_and_id_restoration": shuf_results,
        "rng_side_effect": {
            "num_workers": 0,
            "next_train_perm_after_val_shuffle_False": next_train_perm_after_noshuf[:10],
            "next_train_perm_after_val_shuffle_True": next_train_perm_after_shuf[:10],
            "val_shuffle_perturbs_subsequent_rng": next_train_perm_after_noshuf != next_train_perm_after_shuf,
        },
        "dataloader_timing": {
            "shuffle": False,
            "passes_per_setting": 1,
            "num_workers_0_sec": round(t_nw0, 4),
            "num_workers_2_sec": round(t_nw2, 4) if t_nw2 is not None else None,
            "num_workers_2_err": nw2_err,
        },
    }


def verify_l09():
    with use_pkg("supervised-baselines"):
        import util as s_util

        def trace_lr(lr0, epochs, decay_epochs, decay_rate, cosine=False):
            p = torch.nn.Parameter(torch.zeros(1))
            opt = argparse.Namespace(
                learning_rate=lr0,
                cosine=cosine,
                lr_decay_epochs=decay_epochs,
                lr_decay_rate=decay_rate,
                epochs=epochs,
            )
            optim = torch.optim.SGD([p], lr=lr0)
            lrs = []
            for ep in range(1, epochs + 1):
                s_util.adjust_learning_rate(opt, optim, ep)
                lrs.append(optim.param_groups[0]["lr"])
            changes = []
            for i in range(1, len(lrs)):
                if lrs[i] != lrs[i - 1]:
                    changes.append({"epoch": i + 1, "from": lrs[i - 1], "to": lrs[i]})
            return {
                "epochs": epochs,
                "decay_epochs": decay_epochs,
                "decay_rate": decay_rate,
                "cosine": cosine,
                "lr_epoch_1": lrs[0],
                "lr_epoch_last": lrs[-1],
                "unique_lrs": sorted(set(lrs)),
                "decay_transitions": changes,
            }

        res = {
            "supervised_default_300ep": trace_lr(1e-3, 300, [350, 400, 450], 0.1, False),
            "supervised_if_500ep": trace_lr(1e-3, 500, [350, 400, 450], 0.1, False),
            "supervised_cosine_300ep": {
                k: v for k, v in trace_lr(1e-3, 300, [350, 400, 450], 0.1, True).items()
                if k in ("epochs", "lr_epoch_1", "lr_epoch_last", "cosine")
            },
            "stage1_con_default_300ep": trace_lr(1e-2, 300, [100, 200, 300], 0.9, False),
            "stage2_linear_default_500ep": trace_lr(1e-3, 500, [350, 400, 450], 0.9, False),
        }
    return res


def verify_l10():
    with use_pkg("Cosmo"):
        import data_pre as dp
        import util as c_util

        def spy_load(num_class, num_per_class, flag, rate=5):
            orig_load = np.load
            loaded_ids = []
            def spy(path, *a, **kw):
                m = re.search(r"(a\d+_s\d+_t\d+)_inertial\.npy$", str(path))
                if m:
                    loaded_ids.append(m.group(1))
                return orig_load(path, *a, **kw)
            np.load = spy
            try:
                dp.random.seed(0)
                x1, x2, y = dp.load_data(num_class, num_per_class.copy(), flag, rate)
            finally:
                np.load = orig_load
            prefixes = sorted(set(tid.split("_")[0] for tid in loaded_ids), key=lambda s: int(s[1:]))
            return {
                "n_loaded_files": len(loaded_ids),
                "n_returned_samples": int(len(y)),
                "unique_class_prefixes": prefixes,
                "unique_y_labels": sorted(set(int(v) for v in y)),
                "sample_ids_head": loaded_ids[:10],
            }

        k3_flag1 = spy_load(3, np.ones(3, dtype=int), 1, 5)
        k3_flag2 = spy_load(3, (8 * np.ones(3)).astype(int), 2, 5)
        k3_flag3 = spy_load(3, (19 * np.ones(3)).astype(int), 3, 5)

        # Check topk=(1, 5) crash in util.accuracy when num_class=3 (< 5)
        topk_err = None
        try:
            dummy_out = torch.randn(4, 3)
            dummy_tgt = torch.tensor([0, 1, 2, 0])
            c_util.accuracy(dummy_out, dummy_tgt, topk=(1, 5))
        except Exception as e:
            topk_err = f"{type(e).__name__}: {e}"

        # Check num_class=5 passes topk=(1, 5)
        topk5_ok = False
        try:
            dummy_out5 = torch.randn(4, 5)
            dummy_tgt5 = torch.tensor([0, 1, 2, 3])
            _ = c_util.accuracy(dummy_out5, dummy_tgt5, topk=(1, 5))
            topk5_ok = True
        except Exception:
            topk5_ok = False

    return {
        "num_class_3_flag1_labeled": k3_flag1,
        "num_class_3_flag2_test": k3_flag2,
        "num_class_3_flag3_unlabeled": k3_flag3,
        "accuracy_topk_1_5_error_at_num_class_3": topk_err,
        "accuracy_topk_1_5_ok_at_num_class_5": topk5_ok,
    }


def main():
    out_dir = start_run(__file__)
    result = {
        "meta": {
            "original_probe_author": "zhy",
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "D07": verify_d07(),
        "L02": verify_l02(),
        "L03": verify_l03(),
        "L06": verify_l06(),
        "L07": verify_l07(),
        "L08": verify_l08(),
        "L09": verify_l09(),
        "L10": verify_l10(),
    }
    out_file = out_dir / "pkg4_extended_zhy.json"
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    print("D07 5pct budgets:", json.dumps(result["D07"]["step_budgets_5pct"], indent=2))
    print("L02 train dirs clean:", result["L02"]["zip_train_dirs_excluding_macosx"])
    print("L02 pool counts:", result["L02"]["pool_counts"])
    print("L06 mismatch:", result["L06"]["tree_only_nonexistent"], "vs", result["L06"]["actual_only_missing_in_tree"])
    print("L08 shuffle & restore:", json.dumps(result["L08"]["shuffle_vs_ref_and_id_restoration"], indent=2))
    print("L08 rng side effect:", result["L08"]["rng_side_effect"])
    print("L08 timing:", result["L08"]["windows_dataloader_timing"])
    print("L09:", json.dumps(result["L09"], indent=2))
    print("L10:", json.dumps(result["L10"], indent=2))


if __name__ == "__main__":
    main()
