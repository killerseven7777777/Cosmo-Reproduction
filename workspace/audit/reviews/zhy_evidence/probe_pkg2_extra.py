"""Supplementary independent Package 2 verification probe (zhy, Stage 0.5).

Performs:
1. Full .npy shape/dtype inventory & hardcoded label_file_name integrity across all 3 data_pre.py files.
2. Exact normalization checks (861, 646, 619, 540, 513, 215, plus class-order vs lex-order).
3. Exact rational arithmetic (Fraction + Decimal) for P02 under HALF_UP, HALF_EVEN, ROUND_DOWN,
   per-run rounding, R=1..5 runs, and 27-class equal-weight macro-recall, plus PyTorch AverageMeter check.
4. Real controlled runtime execution of all 5 supervised scripts (Cosmo, CMC, AttnSense, DeepSense,
   Single inertial/skeleton) and 2 pretrain option parsers (Cosmo, CMC), intercepting actual
   np.savetxt, save_model, tb_logger, and stdout in memory without writing anything into Cosmo/.
5. Exact L04 (3-trial replay & ckpt_path), L05 (exact shared IDs & full transition matrix), X02 per-class unused.
"""
import contextlib
import io
import json
import os
import re
import sys
import types
import zipfile
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from probe_runtime import start_run

ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "Cosmo" / "sample-code-UTD"
UTD_DIR = SAMPLE_DIR / "UTD-data" / "split-6-2"
ZIP_PATH = ROOT / "Cosmo" / "UTD-data.zip"


@contextmanager
def use_pkg(subdir):
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    local_names = [
        "data_pre", "util", "cosmo_model_guide", "cosmo_design",
        "cmc_model", "cmc_design", "attnsense_model", "deepsense_model",
        "single_model", "main_linear_iterative", "main_linear",
        "attnsense_main_ce", "deepsense_main_ce", "single_main_ce",
        "main_con", "tensorboard_logger",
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


def index_disk_trials():
    all_trials = {}
    shape_counter = Counter()
    dtype_counter = Counter()
    for grp, rel in [
        ("train_label_5pct", UTD_DIR / "train" / "label-27-5-percent" / "label"),
        ("train_unlabel_5pct", UTD_DIR / "train" / "label-27-5-percent" / "unlabel"),
        ("test", UTD_DIR / "test"),
    ]:
        imu_files = sorted((rel / "inertial").glob("*_inertial.npy"))
        skel_files = sorted((rel / "skeleton").glob("*_skeleton.npy"))
        for imuf, skelf in zip(imu_files, skel_files):
            tid = imuf.name[:-len("_inertial.npy")]
            im = np.load(imuf)
            sk = np.load(skelf)
            shape_counter[("inertial", im.shape)] += 1
            shape_counter[("skeleton", sk.shape)] += 1
            dtype_counter[("inertial", str(im.dtype))] += 1
            dtype_counter[("skeleton", str(sk.dtype))] += 1
            all_trials[tid] = {"group": grp, "inertial": imuf, "skeleton": skelf}
    return all_trials, {
        "shapes": {f"{k[0]}:{k[1]}": v for k, v in shape_counter.items()},
        "dtypes": {f"{k[0]}:{k[1]}": v for k, v in dtype_counter.items()},
    }


def check_data_pre_integrity_and_l05(all_trials):
    """Extract hardcoded label_file_name lists from all 3 data_pre.py and verify integrity + L05 exact IDs."""
    import ast

    pkg_lists = {}
    for pkg in ("Cosmo", "CMC", "supervised-baselines"):
        src = (SAMPLE_DIR / pkg / "data_pre.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        rates = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                # Look for `label_rate == N`
                if (isinstance(node.test, ast.Compare)
                        and isinstance(node.test.left, ast.Name)
                        and node.test.left.id == "label_rate"
                        and len(node.test.comparators) == 1
                        and isinstance(node.test.comparators[0], ast.Constant)):
                    lr = int(node.test.comparators[0].value)
                    folder, lst = None, None
                    for stmt in node.body:
                        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                            if stmt.targets[0].id == "train_folder":
                                folder = ast.literal_eval(stmt.value)
                            elif stmt.targets[0].id == "label_file_name":
                                lst = ast.literal_eval(stmt.value)
                    rates[lr] = {"train_folder": folder, "list": lst}
        pkg_lists[pkg] = rates

    identical_across_3 = (pkg_lists["Cosmo"] == pkg_lists["CMC"] == pkg_lists["supervised-baselines"])
    train_pool = {tid for tid, info in all_trials.items() if info["group"] != "test"}
    test_pool = {tid for tid, info in all_trials.items() if info["group"] == "test"}

    per_rate_check = {}
    for lr, info in sorted(pkg_lists["Cosmo"].items()):
        lst = info["list"]
        k = lr // 5
        cls_order_ok = all(
            lst[c * k + j].startswith(f"a{c+1}_")
            for c in range(27) for j in range(k)
        )
        per_rate_check[str(lr)] = {
            "train_folder": info["train_folder"],
            "len": len(lst),
            "unique_len": len(set(lst)),
            "all_in_train_646": set(lst).issubset(train_pool),
            "overlap_with_test_215": len(set(lst) & test_pool),
            "class_slice_order_exact": cls_order_ok,
        }

    # Exact shared IDs for 5% -> 10% and all adjacent transitions
    r5 = set(pkg_lists["Cosmo"][5]["list"])
    r10 = set(pkg_lists["Cosmo"][10]["list"])
    shared_5_10 = sorted(r5 & r10)

    # Full 6x6 labeled overlap matrix
    rate_keys = [5, 10, 15, 20, 30, 40]
    label_overlap_matrix = {}
    for a in rate_keys:
        sa = set(pkg_lists["Cosmo"][a]["list"])
        label_overlap_matrix[str(a)] = {
            str(b): len(sa & set(pkg_lists["Cosmo"][b]["list"]))
            for b in rate_keys
        }

    # X02: per-class unused counts in 646 train pool when taking 20 per class (540)
    per_class_train = Counter(int(tid.split("_")[0][1:]) for tid in train_pool)
    per_class_unused = {cls: cnt - 20 for cls, cnt in sorted(per_class_train.items())}

    return {
        "three_data_pre_lists_identical": identical_across_3,
        "per_rate_integrity": per_rate_check,
        "shared_label_ids_5_to_10": shared_5_10,
        "label_overlap_matrix_6x6": label_overlap_matrix,
        "X02_per_class_train_counts": dict(sorted(per_class_train.items())),
        "X02_per_class_unused_counts": per_class_unused,
        "X02_total_unused": sum(per_class_unused.values()),
    }


def check_t06_extended(all_trials):
    """Extended T06 check: natural (a,s,t) order vs lex order, plus 540, 513, 215 subsets."""
    with use_pkg("Cosmo"):
        import data_pre as dp
        pub = {
            "MEAN_OF_IMU": list(dp.MEAN_OF_IMU),
            "STD_OF_IMU": list(dp.STD_OF_IMU),
            "MEAN_OF_SKELETON": list(dp.MEAN_OF_SKELETON),
            "STD_OF_SKELETON": list(dp.STD_OF_SKELETON),
        }

    def natural_key(tid):
        a, s, t = re.match(r"a(\d+)_s(\d+)_t(\d+)", tid).groups()
        return (int(a), int(s), int(t))

    def calc(tids):
        imus, skels = [], []
        for tid in tids:
            imus.append(np.load(all_trials[tid]["inertial"]).reshape(-1, 120, 6))
            skels.append(np.load(all_trials[tid]["skeleton"]).reshape(-1, 20, 3, 40).swapaxes(1, 3).swapaxes(2, 3))
        X1 = np.concatenate(imus, axis=0)
        X2 = np.concatenate(skels, axis=0)
        st = {
            "MEAN_OF_IMU": [float(np.mean(X1[:, :, 0:3])), float(np.mean(X1[:, :, 3:6]))],
            "STD_OF_IMU": [float(np.std(X1[:, :, 0:3])), float(np.std(X1[:, :, 3:6]))],
            "MEAN_OF_SKELETON": [float(np.mean(X2[:, :, :, c])) for c in range(3)],
            "STD_OF_SKELETON": [float(np.std(X2[:, :, :, c])) for c in range(3)],
        }
        diffs = {k: [abs(a - b) for a, b in zip(pub[k], st[k])] for k in pub}
        max_err = max(max(v) for v in diffs.values())
        matches_1e12 = sum(1 for v in diffs.values() for x in v if x < 1e-12)
        return {"n": len(tids), "max_abs_err": max_err, "matches_1e12": matches_1e12, "stats": st, "abs_diffs": diffs}

    all_lex = sorted(all_trials.keys())
    all_nat = sorted(all_trials.keys(), key=natural_key)
    train_646 = sorted([t for t, v in all_trials.items() if v["group"] != "test"], key=natural_key)
    test_215 = sorted([t for t, v in all_trials.items() if v["group"] == "test"], key=natural_key)

    # Also get exact 5% used 540 (27 label + 513 unlabel)
    with use_pkg("Cosmo"):
        import data_pre as dp
        dp.random.seed(0)
        # Replay unlabel sampling
        unlabel_513 = []
        for cls in range(27):
            cands = []
            for s in range(1, 7):
                for t in range(1, 5):
                    tid = f"a{cls+1}_s{s}_t{t}"
                    if tid in ("a8_s1_t4", "a23_s6_t4", "a27_s8_t4"):
                        continue
                    if all_trials[tid]["group"] == "train_unlabel_5pct":
                        cands.append(tid)
            idxs = dp.random.sample(range(len(cands)), 19)
            unlabel_513.extend(cands[i] for i in idxs)
    label_27 = [t for t, v in all_trials.items() if v["group"] == "train_label_5pct"]

    return {
        "all_861_lex": calc(all_lex),
        "all_861_natural": calc(all_nat),
        "train_646": calc(train_646),
        "used_540_5pct": calc(sorted(label_27 + unlabel_513, key=natural_key)),
        "pretrain_513_5pct": calc(sorted(unlabel_513, key=natural_key)),
        "test_215": calc(test_215),
    }


def frac_round(fr: Fraction, places: int, mode) -> str:
    """Exact decimal rounding of a rational Fraction without float intermediate."""
    # Scale by 10^places using exact integer division with remainder
    scale = 10 ** places
    scaled = fr * scale
    q, r = divmod(scaled.numerator, scaled.denominator)
    # exact decimal representation of scaled = q + r/d where 0 <= r < d
    d = scaled.denominator
    two_r = 2 * r
    if mode == ROUND_DOWN:
        rounded = q
    elif mode == ROUND_HALF_UP:
        rounded = q + (1 if two_r >= d else 0)
    elif mode == ROUND_HALF_EVEN:
        if two_r > d:
            rounded = q + 1
        elif two_r < d:
            rounded = q
        else:
            rounded = q + (q & 1)
    else:
        raise ValueError(mode)
    return f"{Decimal(rounded) / Decimal(scale):.{places}f}"


def check_p02_exact_rational():
    table2_utd = {
        "IMU": "0.2279",
        "Skeleton": "0.4008",
        "DeepSense": "0.3348",
        "AttnSense": "0.2930",
        "CMC": "0.5062",
        "Cosmo": "0.6093",
    }
    res = {}

    for N in (215, 216):
        # 1. Final rounding of k / (R * N) for R=1..5 under HALF_UP, HALF_EVEN, ROUND_DOWN
        by_R = {}
        for R in (1, 2, 3, 4, 5):
            denom = R * N
            modes_out = {}
            for mname, mode in [("HALF_UP", ROUND_HALF_UP), ("HALF_EVEN", ROUND_HALF_EVEN), ("TRUNC", ROUND_DOWN)]:
                reachable = {frac_round(Fraction(k, denom), 4, mode): k for k in range(denom + 1)}
                unmatched = [name for name, tgt in table2_utd.items() if tgt not in reachable]
                matched = {name: reachable[tgt] for name, tgt in table2_utd.items() if tgt in reachable}
                modes_out[mname] = {
                    "unmatched_count": len(unmatched),
                    "unmatched": unmatched,
                    "matched_k": matched,
                }
            by_R[f"R_{R}"] = modes_out

        # 2. Per-run rounding to p decimals (p=4 -> {:.2f}% ; p=5 -> {:.3f}%), then average 5 runs, then round to 4 decimals
        per_run_rounding = {}
        for p in (4, 5):
            for mname, mode in [("HALF_UP", ROUND_HALF_UP), ("HALF_EVEN", ROUND_HALF_EVEN)]:
                # Each single run takes value v in set of rounded integers (units of 10^-p)
                vals = sorted(set(
                    int(Decimal(frac_round(Fraction(k, N), p, mode)) * (10 ** p))
                    for k in range(N + 1)
                ))
                # DP for sums of 5 runs
                dp_sums = {0}
                for _ in range(5):
                    dp_sums = {s + v for s in dp_sums for v in vals}
                scale = 5 * (10 ** p)
                reachable = {frac_round(Fraction(s, scale), 4, mode) for s in dp_sums}
                unmatched = [name for name, tgt in table2_utd.items() if tgt not in reachable]
                per_run_rounding[f"per_run_p{p}_{mname}"] = {
                    "unmatched_count": len(unmatched),
                    "unmatched": unmatched,
                }

        res[f"N_{N}"] = {"final_rounding_by_R": by_R, "five_run_after_per_run_rounding": per_run_rounding}

    # 3. 27-class equal-weight macro-recall on N=215 (26 classes x 8 + 1 class x 7), 5 runs
    # Exact rational: (A/40 + B/35) / 27 = (7*A + 8*B) / 7560, A in [0..1040], B in [0..35]
    macro_res = {}
    for mname, mode in [("HALF_UP", ROUND_HALF_UP), ("HALF_EVEN", ROUND_HALF_EVEN)]:
        sols = {name: [] for name in table2_utd}
        targets_inv = {v: k for k, v in table2_utd.items()}
        for B in range(36):
            for A in range(1041):
                fr = Fraction(7 * A + 8 * B, 7560)
                s = frac_round(fr, 4, mode)
                if s in targets_inv:
                    sols[targets_inv[s]].append((A, B, float(fr)))
        macro_res[mname] = {
            "all_6_constructible": all(len(v) > 0 for v in sols.values()),
            "solution_counts": {k: len(v) for k, v in sols.items()},
            "first_example": {k: {"A": v[0][0], "B": v[0][1], "exact": round(v[0][2], 8)} for k, v in sols.items()},
        }
    res["macro_recall_27class_N215_5runs"] = macro_res

    # 4. Verify PyTorch AverageMeter + util.accuracy() produces exact sample-level accuracy (not macro-recall)
    with use_pkg("Cosmo"):
        from util import AverageMeter, accuracy
        # Construct predictions on real N=215 (26*8 + 1*7): class 27 gets 0/7, classes 1..26 get 8/8 ->
        # sample-level acc = 208/215 = 96.744186%, macro-recall = 26/27 = 96.296296%
        y_true = torch.tensor([c for c in range(26) for _ in range(8)] + [26] * 7, dtype=torch.long)
        logits = torch.zeros((215, 27), dtype=torch.float32)
        for i in range(208):
            logits[i, y_true[i]] = 10.0
        for i in range(208, 215):
            logits[i, 0] = 10.0  # wrong prediction for class 27
        meter_res = {}
        for bsz in (16, 27):
            top1 = AverageMeter()
            for start in range(0, 215, bsz):
                out_b = logits[start:start + bsz]
                lbl_b = y_true[start:start + bsz]
                acc, _ = accuracy(out_b, lbl_b, topk=(1, 5))
                top1.update(acc[0], lbl_b.shape[0])
            val = float(top1.avg.item())
            meter_res[f"bsz_{bsz}"] = {
                "AverageMeter_top1_avg": val,
                "exact_sample_level_pct": 100.0 * 208 / 215,
                "exact_macro_recall_pct": 100.0 * 26 / 27,
                "abs_err_vs_sample_level": abs(val - 100.0 * 208 / 215),
                "abs_err_vs_macro_recall": abs(val - 100.0 * 26 / 27),
            }
    res["pytorch_AverageMeter_metric_identity"] = meter_res
    return res


def make_deterministic_logits(labels, num_classes, target_correct_count, offset_tracker):
    """Build logits tensor of shape (bsz, num_classes) so across a full 215-sample pass,
    exactly target_correct_count samples are predicted correctly."""
    bsz = labels.shape[0]
    logits = torch.zeros((bsz, num_classes), dtype=torch.float32)
    start = offset_tracker[0]
    for i in range(bsz):
        lbl = int(labels[i].item())
        if start + i < target_correct_count:
            logits[i, lbl] = 10.0
        else:
            logits[i, (lbl + 1) % num_classes] = 10.0
    offset_tracker[0] = start + bsz
    return logits


def run_controlled_eval_and_persistence(all_trials):
    """Execute actual main() / validate() / parse_option() in memory across all 5 supervised scripts
    and 2 pretrain option parsers, capturing every np.savetxt, save_model, tb_logger, and stdout."""
    results = {}

    # Shared fake tb_logger module
    def make_tb_module(log_events):
        mod = types.ModuleType("tensorboard_logger")
        class FakeLogger:
            def __init__(self, logdir, flush_secs=2):
                self.logdir = logdir
                log_events.append({"event": "Logger_init", "logdir": logdir})
            def log_value(self, name, value, step):
                pass
        mod.Logger = FakeLogger
        return mod

    # Helper to run Cosmo/main_linear_iterative.py real main()
    def test_cosmo_linear(guide_val, method_val):
        savetxt_calls = []
        torch_save_calls = []
        ckpt_load_paths = []
        stdout_buf = io.StringIO()

        with use_pkg("Cosmo"):
            import data_pre as dp
            import main_linear_iterative as mod

            # Deterministic epoch accuracies: Trial 0 -> ep1 180/215, ep2 120/215; Trial 1 -> ep1 190/215, ep2 110/215
            schedule = [[180, 120], [190, 110]]
            state = {"trial": -1, "epoch": 0, "offset": [0]}

            class DummyEncoder(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = nn.Parameter(torch.zeros(1))
                def forward(self, x1, x2):
                    return x1, x2

            class DummyModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = DummyEncoder()
                def load_state_dict(self, sd):
                    pass

            class DummyClassifier(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = nn.Parameter(torch.zeros(1))
                    self.cur_labels = None
                def forward(self, f1, f2):
                    bsz = f1.shape[0]
                    if self.training or self.cur_labels is None:
                        return torch.zeros((bsz, 27), requires_grad=True), None, None
                    k = schedule[state["trial"]][state["epoch"] - 1]
                    logits = make_deterministic_logits(self.cur_labels, 27, k, state["offset"])
                    return logits, None, None

            orig_validate = mod.validate
            orig_train = mod.train
            orig_set_loader = mod.set_loader
            orig_set_model = mod.set_model
            orig_savetxt = np.savetxt
            orig_torch_save = torch.save
            orig_torch_load = torch.load
            orig_argv = list(sys.argv)
            loader_sizes = []

            def spy_set_loader(opt):
                tl, vl = orig_set_loader(opt)
                loader_sizes.append({"train_len": len(tl.dataset), "val_len": len(vl.dataset)})
                return tl, vl

            def spy_torch_load(path, *a, **kw):
                ckpt_load_paths.append(str(path))
                return {"model": {}}

            def spy_set_model(opt):
                # Run original ckpt_path construction via real set_model with isolated guide_flag & dummy model classes
                state["trial"] += 1
                state["epoch"] = 0
                mod.guide_flag = opt.guide_flag
                orig_M, orig_C = mod.MyUTDModelFeature, mod.LinearClassifierAttn
                mod.MyUTDModelFeature = lambda input_size=1: DummyModel()
                mod.LinearClassifierAttn = lambda num_classes=27, guide=1: DummyClassifier()
                try:
                    return orig_set_model(opt)
                finally:
                    mod.MyUTDModelFeature, mod.LinearClassifierAttn = orig_M, orig_C

            def spy_train(tl, model, classifier, criterion, optimizer, epoch, opt):
                state["epoch"] = epoch
                return 0.5, 50.0

            def spy_validate(vl, model, classifier, criterion, opt):
                # Inject current batch labels into DummyClassifier while executing REAL validate() loop
                state["offset"] = [0]
                class LabelTapLoader:
                    def __init__(self, inner):
                        self.inner = inner
                    def __len__(self):
                        return len(self.inner)
                    def __iter__(self):
                        for x1, x2, y in self.inner:
                            classifier.cur_labels = y
                            yield x1, x2, y
                return orig_validate(LabelTapLoader(vl), model, classifier, criterion, opt)

            def spy_savetxt(fname, arr, *a, **kw):
                arr_np = np.asarray(arr).copy()
                savetxt_calls.append({
                    "path": str(fname),
                    "shape": list(arr_np.shape),
                    "trace": float(np.trace(arr_np)) if arr_np.ndim == 2 else None,
                    "sum": float(np.sum(arr_np)),
                    "values": arr_np.tolist() if arr_np.ndim == 1 else None,
                })

            def spy_torch_save(obj, f, *a, **kw):
                torch_save_calls.append(str(f))

            mod.set_loader = spy_set_loader
            mod.set_model = spy_set_model
            mod.train = spy_train
            mod.validate = spy_validate
            np.savetxt = spy_savetxt
            torch.save = spy_torch_save
            torch.load = spy_torch_load
            sys.argv = [
                "main_linear_iterative.py",
                "--epochs", "2", "--trial", "2", "--save_freq", "1",
                "--batch_size", "16", "--num_workers", "0",
                "--label_rate", "5", "--guide_flag", str(guide_val),
                "--method", method_val,
            ]
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    mod.main()
            finally:
                np.savetxt = orig_savetxt
                torch.save = orig_torch_save
                torch.load = orig_torch_load
                sys.argv = orig_argv

        lines = stdout_buf.getvalue().splitlines()
        summary_lines = [ln for ln in lines if ln.startswith(("mean accuracy:", "std accuracy:", "best accuracy:", "last accuracy:", "final F1:"))]
        return {
            "loader_sizes": loader_sizes,
            "ckpt_load_paths": ckpt_load_paths,
            "savetxt_calls": savetxt_calls,
            "torch_save_calls": torch_save_calls,
            "summary_stdout": summary_lines,
        }

    cosmo_g1 = test_cosmo_linear(1, "iterative")
    cosmo_g0 = test_cosmo_linear(0, "finetune")
    results["Cosmo_main_linear_iterative"] = {
        "guide1_iterative": cosmo_g1,
        "guide0_finetune": cosmo_g0,
        "E03_savetxt_paths_identical_across_guide_and_method": (
            [c["path"] for c in cosmo_g1["savetxt_calls"]] == [c["path"] for c in cosmo_g0["savetxt_calls"]]
        ),
    }

    # Helper to run CMC/main_linear.py real main()
    def test_cmc_linear():
        savetxt_calls = []
        torch_save_calls = []
        ckpt_load_paths = []
        stdout_buf = io.StringIO()

        with use_pkg("CMC"):
            import main_linear as mod

            schedule = [[180, 120], [190, 110]]
            state = {"trial": -1, "epoch": 0, "offset": [0]}

            class DummyEncoder(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = nn.Parameter(torch.zeros(1))
                def forward(self, x1, x2):
                    return x1, x2

            class DummyModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = DummyEncoder()
                def load_state_dict(self, sd):
                    pass

            class DummyClassifier(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = nn.Parameter(torch.zeros(1))
                    self.cur_labels = None
                def forward(self, f1, f2):
                    bsz = f1.shape[0]
                    if self.training or self.cur_labels is None:
                        return torch.zeros((bsz, 27), requires_grad=True), None, None
                    k = schedule[state["trial"]][state["epoch"] - 1]
                    logits = make_deterministic_logits(self.cur_labels, 27, k, state["offset"])
                    return logits, None, None

            orig_validate = mod.validate
            orig_set_loader = mod.set_loader
            orig_set_model = mod.set_model
            orig_savetxt = np.savetxt
            orig_torch_save = torch.save
            orig_torch_load = torch.load
            orig_argv = list(sys.argv)
            loader_sizes = []

            def spy_set_loader(opt):
                tl, vl = orig_set_loader(opt)
                loader_sizes.append({"train_len": len(tl.dataset), "val_len": len(vl.dataset)})
                return tl, vl

            def spy_torch_load(path, *a, **kw):
                ckpt_load_paths.append(str(path))
                return {"model": {}}

            def spy_set_model(opt):
                state["trial"] += 1
                state["epoch"] = 0
                orig_M, orig_C = mod.MyUTDModelFeature, mod.LinearClassifierAttn
                mod.MyUTDModelFeature = lambda input_size=1: DummyModel()
                mod.LinearClassifierAttn = lambda num_classes=27: DummyClassifier()
                try:
                    return orig_set_model(opt)
                finally:
                    mod.MyUTDModelFeature, mod.LinearClassifierAttn = orig_M, orig_C

            def spy_train(tl, model, classifier, criterion, optimizer, epoch, opt):
                state["epoch"] = epoch
                return 0.5, 50.0

            def spy_validate(vl, model, classifier, criterion, opt):
                state["offset"] = [0]
                class LabelTapLoader:
                    def __init__(self, inner):
                        self.inner = inner
                    def __len__(self):
                        return len(self.inner)
                    def __iter__(self):
                        for x1, x2, y in self.inner:
                            classifier.cur_labels = y
                            yield x1, x2, y
                return orig_validate(LabelTapLoader(vl), model, classifier, criterion, opt)

            def spy_savetxt(fname, arr, *a, **kw):
                arr_np = np.asarray(arr).copy()
                savetxt_calls.append({
                    "path": str(fname),
                    "shape": list(arr_np.shape),
                    "trace": float(np.trace(arr_np)) if arr_np.ndim == 2 else None,
                    "sum": float(np.sum(arr_np)),
                    "values": arr_np.tolist() if arr_np.ndim == 1 else None,
                })

            def spy_torch_save(obj, f, *a, **kw):
                torch_save_calls.append(str(f))

            mod.set_loader = spy_set_loader
            mod.set_model = spy_set_model
            mod.train = spy_train
            mod.validate = spy_validate
            np.savetxt = spy_savetxt
            torch.save = spy_torch_save
            torch.load = spy_torch_load
            sys.argv = [
                "main_linear.py",
                "--epochs", "2", "--trial", "2", "--save_freq", "1",
                "--batch_size", "27", "--num_workers", "0", "--label_rate", "5",
            ]
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    mod.main()
            finally:
                np.savetxt = orig_savetxt
                torch.save = orig_torch_save
                torch.load = orig_torch_load
                sys.argv = orig_argv

        lines = stdout_buf.getvalue().splitlines()
        summary_lines = [ln for ln in lines if ln.startswith(("mean accuracy:", "std accuracy:", "best accuracy:", "last accuracy:", "final F1:"))]
        unique_paths = sorted(set(c["path"] for c in savetxt_calls))
        return {
            "loader_sizes": loader_sizes,
            "ckpt_load_paths": ckpt_load_paths,
            "savetxt_call_count": len(savetxt_calls),
            "savetxt_unique_paths": unique_paths,
            "savetxt_calls": savetxt_calls,
            "torch_save_calls": torch_save_calls,
            "summary_stdout": summary_lines,
        }

    results["CMC_main_linear"] = test_cmc_linear()

    # Helper to run supervised-baselines scripts across 2 trials x 2 label_rates (5 and 10)
    def test_supervised_baseline(mod_name, extra_args=None, returns_weights=False, is_single=False):
        extra_args = extra_args or []
        all_runs = []
        all_save_model_paths = []
        all_last_paths = []
        all_tb_folders = []
        all_savetxt_paths = []

        for lr in (5, 10):
            tb_events = []
            save_calls = []
            savetxt_calls = []
            makedirs_calls = []
            stdout_buf = io.StringIO()

            with use_pkg("supervised-baselines"):
                sys.modules["tensorboard_logger"] = make_tb_module(tb_events)
                mod = __import__(mod_name)

                schedule = [[180, 120], [190, 110]]
                state = {"trial": -1, "epoch": 0, "offset": [0]}

                class DummySupModel(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.p = nn.Parameter(torch.zeros(1))
                        self.cur_labels = None
                    def forward(self, *xs):
                        bsz = xs[0].shape[0]
                        if self.training or self.cur_labels is None:
                            out = torch.zeros((bsz, 27), requires_grad=True)
                        else:
                            k = schedule[state["trial"]][state["epoch"] - 1]
                            out = make_deterministic_logits(self.cur_labels, 27, k, state["offset"])
                        if returns_weights:
                            return out, None, None
                        return out

                orig_parse = mod.parse_option
                orig_validate = mod.validate
                orig_set_loader = mod.set_loader
                orig_makedirs = os.makedirs
                orig_savetxt = np.savetxt
                orig_load = np.load
                orig_argv = list(sys.argv)
                loader_sizes = []

                def spy_makedirs(p, *a, **kw):
                    makedirs_calls.append(str(p))

                def spy_parse():
                    opt = orig_parse()
                    # Isolate str --trial bug in attnsense/deepsense so loop executes
                    if isinstance(opt.trial, str):
                        opt.trial = int(opt.trial)
                    return opt

                def spy_np_load(path, *a, **kw):
                    p = str(path)
                    if not os.path.exists(p):
                        m = re.search(r"(a\d+_s\d+_t\d+)_(inertial|skeleton)\.npy$", p)
                        return orig_load(str(all_trials[m.group(1)][m.group(2)]), *a, **kw)
                    return orig_load(p, *a, **kw)

                def spy_set_loader(opt):
                    tl, vl = orig_set_loader(opt)
                    loader_sizes.append({"train_len": len(tl.dataset), "val_len": len(vl.dataset)})
                    return tl, vl

                def spy_set_model(opt):
                    state["trial"] += 1
                    state["epoch"] = 0
                    return DummySupModel(), nn.CrossEntropyLoss()

                def spy_train(tl, model, criterion, optimizer, epoch, opt):
                    state["epoch"] = epoch
                    return 0.5, 50.0

                def spy_validate(vl, model, criterion, opt):
                    state["offset"] = [0]
                    class LabelTapLoader:
                        def __init__(self, inner):
                            self.inner = inner
                        def __len__(self):
                            return len(self.inner)
                        def __iter__(self):
                            for batch in self.inner:
                                model.cur_labels = batch[-1]
                                yield batch
                    return orig_validate(LabelTapLoader(vl), model, criterion, opt)

                def spy_save_model(model, optimizer, opt, epoch, save_file):
                    norm_p = str(save_file).replace("\\", "/")
                    save_calls.append({"epoch": epoch, "path": norm_p})
                    all_save_model_paths.append(norm_p)
                    if norm_p.endswith("/last.pth"):
                        all_last_paths.append(norm_p)

                def spy_savetxt(fname, arr, *a, **kw):
                    arr_np = np.asarray(arr).copy()
                    savetxt_calls.append({
                        "path": str(fname),
                        "shape": list(arr_np.shape),
                        "trace": float(np.trace(arr_np)) if arr_np.ndim == 2 else None,
                    })
                    all_savetxt_paths.append(str(fname))

                os.makedirs = spy_makedirs
                np.load = spy_np_load
                np.savetxt = spy_savetxt
                mod.parse_option = spy_parse
                mod.set_loader = spy_set_loader
                mod.set_model = spy_set_model
                mod.train = spy_train
                mod.validate = spy_validate
                mod.save_model = spy_save_model
                sys.argv = [
                    f"{mod_name}.py",
                    "--epochs", "2", "--trial", "2", "--save_freq", "1",
                    "--batch_size", "16", "--num_workers", "0", "--label_rate", str(lr),
                ] + extra_args
                try:
                    with contextlib.redirect_stdout(stdout_buf):
                        mod.main()
                finally:
                    os.makedirs = orig_makedirs
                    np.load = orig_load
                    np.savetxt = orig_savetxt
                    sys.argv = orig_argv

            for ev in tb_events:
                all_tb_folders.append(ev["logdir"].replace("\\", "/"))
            lines = stdout_buf.getvalue().splitlines()
            summary_lines = [ln for ln in lines if ln.startswith(("mean accuracy:", "std accuracy:"))]
            all_runs.append({
                "label_rate": lr,
                "loader_sizes": loader_sizes,
                "save_model_calls": save_calls,
                "savetxt_calls": savetxt_calls,
                "tb_logdirs": [ev["logdir"].replace("\\", "/") for ev in tb_events],
                "summary_stdout": summary_lines,
            })

        return {
            "runs": all_runs,
            "total_last_pth_writes_2trials_x_2rates": len(all_last_paths),
            "unique_last_pth_paths": sorted(set(all_last_paths)),
            "total_all_ckpt_writes": len(all_save_model_paths),
            "unique_all_ckpt_paths": sorted(set(all_save_model_paths)),
            "total_tb_logger_inits": len(all_tb_folders),
            "unique_tb_folders": sorted(set(all_tb_folders)),
            "savetxt_paths_across_4runs": all_savetxt_paths,
            "saves_record_acc": any("record_acc" in p for p in all_savetxt_paths),
        }

    results["attnsense_main_ce"] = test_supervised_baseline("attnsense_main_ce", returns_weights=True)
    results["deepsense_main_ce"] = test_supervised_baseline("deepsense_main_ce", returns_weights=False)
    results["single_main_ce_inertial"] = test_supervised_baseline("single_main_ce", extra_args=["--modality", "inertial"], is_single=True)
    results["single_main_ce_skeleton"] = test_supervised_baseline("single_main_ce", extra_args=["--modality", "skeleton"], is_single=True)

    # Check Cosmo/main_con.py E03 collision across num_positive=9 vs 5
    cosmo_con_paths = {}
    for num_pos in (9, 5):
        with use_pkg("Cosmo"):
            sys.modules["tensorboard_logger"] = make_tb_module([])
            import main_con as mc
            orig_makedirs = os.makedirs
            orig_argv = list(sys.argv)
            os.makedirs = lambda *a, **kw: None
            # Isolate missing --trial in Cosmo/main_con.py by patching argparse.ArgumentParser.parse_args
            import argparse
            orig_parse_args = argparse.ArgumentParser.parse_args
            def patched_parse_args(self, *a, **kw):
                ns = orig_parse_args(self, *a, **kw)
                if not hasattr(ns, "trial"):
                    ns.trial = "0"
                return ns
            argparse.ArgumentParser.parse_args = patched_parse_args
            sys.argv = ["main_con.py", "--batch_size", "32", "--label_rate", "5", "--learning_rate", "0.01", "--num_positive", str(num_pos)]
            try:
                opt = mc.parse_option()
                cosmo_con_paths[f"num_positive_{num_pos}"] = {
                    "model_name": opt.model_name,
                    "save_folder": opt.save_folder.replace("\\", "/"),
                    "tb_folder": opt.tb_folder.replace("\\", "/"),
                }
            finally:
                argparse.ArgumentParser.parse_args = orig_parse_args
                os.makedirs = orig_makedirs
                sys.argv = orig_argv

    results["Cosmo_main_con_E03"] = {
        "paths": cosmo_con_paths,
        "identical_for_num_positive_9_and_5": (
            cosmo_con_paths["num_positive_9"] == cosmo_con_paths["num_positive_5"]
        ),
    }

    return results


def main():
    out_dir = start_run(__file__)
    all_trials, file_meta = index_disk_trials()
    integrity_l05 = check_data_pre_integrity_and_l05(all_trials)
    t06_ext = check_t06_extended(all_trials)
    p02_exact = check_p02_exact_rational()
    runtime_eval = run_controlled_eval_and_persistence(all_trials)

    report = {
        "file_meta": file_meta,
        "integrity_l05_x02": integrity_l05,
        "t06_extended": t06_ext,
        "p02_exact_rational": p02_exact,
        "runtime_eval_persistence": runtime_eval,
    }
    out_file = out_dir / "pkg2_extra.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    print("Shapes:", file_meta["shapes"])
    print("3 data_pre lists identical:", integrity_l05["three_data_pre_lists_identical"])
    print("5->10 shared IDs:", integrity_l05["shared_label_ids_5_to_10"])
    print("X02 total unused:", integrity_l05["X02_total_unused"])
    print("T06 all_861_nat max_err:", t06_ext["all_861_natural"]["max_abs_err"], "all_861_lex:", t06_ext["all_861_lex"]["max_abs_err"], "train_646:", t06_ext["train_646"]["max_abs_err"])
    print("CMC E01 unique paths:", runtime_eval["CMC_main_linear"]["savetxt_unique_paths"], "call count:", runtime_eval["CMC_main_linear"]["savetxt_call_count"])
    print("Cosmo E03 sup identical:", runtime_eval["Cosmo_main_linear_iterative"]["E03_savetxt_paths_identical_across_guide_and_method"])
    print("Cosmo E03 pre identical:", runtime_eval["Cosmo_main_con_E03"]["identical_for_num_positive_9_and_5"])
    for k in ("attnsense_main_ce", "deepsense_main_ce", "single_main_ce_inertial", "single_main_ce_skeleton"):
        r = runtime_eval[k]
        print(f"E02 {k}: last_writes={r['total_last_pth_writes_2trials_x_2rates']} unique={r['unique_last_pth_paths']} saves_record_acc={r['saves_record_acc']}")


if __name__ == "__main__":
    main()
