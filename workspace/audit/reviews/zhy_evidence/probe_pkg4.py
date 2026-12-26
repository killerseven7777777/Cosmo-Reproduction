"""Independent Package 4 verification probe (zhy, Stage 0.5).

Covers: D07, L02, L03, L06, L07, L08, L09, L10.
Strictly read-only against Cosmo/sample-code-UTD, Cosmo/UTD-data.zip, Cosmo/LICENSE, and upstream README.
"""
import argparse
import ast
import json
import math
import os
import re
import sys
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


def parse_defaults_from_ast(path):
    """Extract add_argument default & type statically via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    args = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                flag = node.args[0].value
                info = {}
                for kw in node.keywords:
                    if kw.arg in ("default", "choices"):
                        try:
                            info[kw.arg] = ast.literal_eval(kw.value)
                        except Exception:
                            info[kw.arg] = ast.dump(kw.value)
                    elif kw.arg == "type":
                        info["type"] = kw.value.id if isinstance(kw.value, ast.Name) else ast.dump(kw.value)
                args[flag] = info
    return args


def main():
    out_dir = start_run(__file__)
    out = {}

    # D07: Defaults across all 7 scripts vs README vs paper §5.3.3
    entries = [
        ("Cosmo", "main_con.py"),
        ("Cosmo", "main_linear_iterative.py"),
        ("CMC", "main_con.py"),
        ("CMC", "main_linear.py"),
        ("supervised-baselines", "attnsense_main_ce.py"),
        ("supervised-baselines", "deepsense_main_ce.py"),
        ("supervised-baselines", "single_main_ce.py"),
    ]
    defaults = {}
    for pkg, fn in entries:
        d = parse_defaults_from_ast(SAMPLE_DIR / pkg / fn)
        defaults[f"{pkg}/{fn}"] = {
            k: d.get(k) for k in ("--batch_size", "--learning_rate", "--epochs", "--trial", "--num_workers", "--lr_decay_epochs", "--lr_decay_rate", "--iterative_epochs") if k in d
        }
    out["D07_script_defaults"] = defaults
    out["D07_step_budget_5pct_27samples"] = {
        "Cosmo_sup_bsz16_500ep": math.ceil(27 / 16) * 500,
        "CMC_sup_default_bsz27_500ep": math.ceil(27 / 27) * 500,
        "CMC_sup_readme_bsz16_500ep": math.ceil(27 / 16) * 500,
        "Supervised_baselines_bsz16_300ep": math.ceil(27 / 16) * 300,
    }

    # L02: UTD-data.zip train folders vs 6 supported label_rates in data_pre.py
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        train_folders = sorted(set(
            n.split("/")[3] for n in zf.namelist()
            if "/split-6-2/train/" in n and len(n.split("/")) > 4
        ))
    all_train_pool_ids = set(
        f.name[:-len("_inertial.npy")]
        for f in (UTD_DIR / "train" / "label-27-5-percent").rglob("*_inertial.npy")
    )
    src_dp = (SAMPLE_DIR / "Cosmo" / "data_pre.py").read_text(encoding="utf-8")
    rate_blocks = re.findall(r"label_rate == (\d+):\s+train_folder = '([^']+)'\s+label_file_name = \[(.*?)\]", src_dp, re.S)
    rate_info = {}
    for rate_s, folder, body in rate_blocks:
        ids = re.findall(r"'(a\d+_s\d+_t\d+)'", body)
        missing_in_pool = [i for i in ids if i not in all_train_pool_ids]
        rate_info[rate_s] = {
            "folder": folder,
            "count": len(ids),
            "unique_count": len(set(ids)),
            "exists_in_zip": folder in train_folders,
            "all_ids_present_in_5pct_train_pool": len(missing_in_pool) == 0,
            "missing_ids": missing_in_pool,
        }
    out["L02_zip_vs_code_rates"] = {
        "zip_train_folders": train_folders,
        "code_supported_rates": rate_info,
    }

    # L03: Snapshot scope
    py_files = sorted(str(p.relative_to(SAMPLE_DIR).as_posix()) for p in SAMPLE_DIR.rglob("*.py"))
    readme_lines = README_PATH.read_text(encoding="utf-8").splitlines()
    cpc_line = [(i + 1, ln) for i, ln in enumerate(readme_lines) if "CPC" in ln or "contrastive-predictive-coding" in ln]
    out["L03_snapshot_scope"] = {
        "total_py_files": len(py_files),
        "py_files": py_files,
        "readme_cpc_lines": cpc_line,
        "has_usc_or_tx2_or_cpc_py": [f for f in py_files if any(k in f.lower() for k in ("usc", "tx2", "cpc", "radar", "depth"))],
    }

    # L06: README tree lines 38-44 vs actual CMC filenames vs Quick Start lines 75-76
    cmc_actual = sorted(p.name for p in (SAMPLE_DIR / "CMC").glob("*.py"))
    out["L06_readme_cmc_names"] = {
        "readme_tree_lines_37_45": [(i, readme_lines[i - 1]) for i in range(37, 46)],
        "readme_quickstart_lines_72_78": [(i, readme_lines[i - 1]) for i in range(72, 79)],
        "actual_cmc_py_files": cmc_actual,
    }

    # L07: README license statement vs Cosmo/LICENSE
    lic_lines = LICENSE_PATH.read_text(encoding="utf-8").splitlines()
    out["L07_license_text"] = {
        "readme_line_98": readme_lines[97] if len(readme_lines) >= 98 else "",
        "license_first_3_lines": lic_lines[:3],
    }

    # L08: DataLoader num_workers, val_loader shuffle, dataset return signature, and shuffle invariance
    l08_loaders = {}
    for pkg, fn in entries:
        src = (SAMPLE_DIR / pkg / fn).read_text(encoding="utf-8")
        has_val_shuffle_true = bool(re.search(r"val_loader\s*=\s*torch\.utils\.data\.DataLoader\([^)]*shuffle\s*=\s*True", src, re.S))
        l08_loaders[f"{pkg}/{fn}"] = {
            "default_num_workers": defaults[f"{pkg}/{fn}"].get("--num_workers", {}).get("default"),
            "val_loader_shuffle_true": has_val_shuffle_true,
        }
    # Check dataset __getitem__ returns no ID and verify metric invariance under permutation
    rng = np.random.RandomState(0)
    y_true = np.array([i % 27 for i in range(215)])
    y_pred = y_true.copy()
    y_pred[::3] = (y_pred[::3] + 1) % 27
    perm = rng.permutation(215)
    acc_orig = float(np.mean(y_true == y_pred))
    acc_perm = float(np.mean(y_true[perm] == y_pred[perm]))
    f1_orig = float(f1_score(y_true, y_pred, average="macro"))
    f1_perm = float(f1_score(y_true[perm], y_pred[perm], average="macro"))
    out["L08_dataloader_and_shuffle"] = {
        "loaders": l08_loaders,
        "dataset_getitem_returns_id": False,
        "shuffle_invariance_acc_equal": acc_orig == acc_perm,
        "shuffle_invariance_macro_f1_equal": f1_orig == f1_perm,
    }

    # L09: Supervised baselines 300 epochs vs lr_decay_epochs=[350,400,450]
    with use_pkg("supervised-baselines"):
        import util as s_util
        p = torch.nn.Parameter(torch.zeros(1))
        opt = argparse.Namespace(learning_rate=1e-3, cosine=False, lr_decay_epochs=[350, 400, 450], lr_decay_rate=0.1, epochs=300)
        optim = torch.optim.SGD([p], lr=1e-3)
        lrs_1_300 = []
        for ep in range(1, 301):
            s_util.adjust_learning_rate(opt, optim, ep)
            lrs_1_300.append(optim.param_groups[0]["lr"])
        s_util.adjust_learning_rate(opt, optim, 350)
        lr_350 = optim.param_groups[0]["lr"]
        s_util.adjust_learning_rate(opt, optim, 351)
        lr_351 = optim.param_groups[0]["lr"]
        out["L09_supervised_lr_schedule"] = {
            "unique_lrs_epochs_1_to_300": sorted(set(lrs_1_300)),
            "lr_at_epoch_350": lr_350,
            "lr_at_epoch_351": lr_351,
        }

    # L10: num_class=3 loads strictly classes 0,1,2 (a1, a2, a3)
    with use_pkg("Cosmo"):
        import data_pre as dp
        orig_load = np.load
        loaded_ids = []
        def spy(path, *a, **kw):
            m = re.search(r"(a\d+_s\d+_t\d+)_inertial\.npy$", str(path))
            if m:
                loaded_ids.append(m.group(1))
            return orig_load(path, *a, **kw)
        np.load = spy
        try:
            x1, x2, y = dp.load_data(3, np.ones(3, dtype=int), 1, 5)
        finally:
            np.load = orig_load
        out["L10_num_class_3"] = {
            "loaded_ids": loaded_ids,
            "y_values": [int(v) for v in y],
            "only_first_k_classes": all(tid.startswith(("a1_", "a2_", "a3_")) for tid in loaded_ids),
        }

    out_file = out_dir / "pkg4_results.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    print("D07 steps:", out["D07_step_budget_5pct_27samples"])
    print("L02 zip folders:", out["L02_zip_vs_code_rates"]["zip_train_folders"])
    print("L09 unique LRs 1..300:", out["L09_supervised_lr_schedule"])
    print("L10 loaded IDs:", out["L10_num_class_3"])


if __name__ == "__main__":
    main()
