"""Independent Package 3 verification probe (zhy, Stage 0.5).

Covers: R01-R10, C01-C06, T10-T12, L01, plus Candidate A (syncBN/apex) and Candidate B (Cosmo<->CMC ckpt swap).
Runs strictly read-only against Cosmo/sample-code-UTD (never writes files or __pycache__ into Cosmo/).
"""
import argparse
import ast
import importlib.util
import inspect
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import traceback
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "Cosmo" / "sample-code-UTD"
OUT_DIR = Path(__file__).resolve().parent


def env_info():
    import sklearn
    import torchvision
    import cv2
    tb_installed = importlib.util.find_spec("tensorboard_logger") is not None
    apex_installed = importlib.util.find_spec("apex") is not None
    return {
        "python": sys.version,
        "python_short": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "opencv": cv2.__version__,
        "cuda_available": torch.cuda.is_available(),
        "tensorboard_logger_installed": tb_installed,
        "apex_installed": apex_installed,
        "torch_load_signature": str(inspect.signature(torch.load)),
    }


README_COMMANDS = [
    ("cmd1_cosmo_con", "Cosmo", "main_con.py", ["--batch_size", "32", "--label_rate", "5", "--learning_rate", "0.01"]),
    ("cmd2_cosmo_lin", "Cosmo", "main_linear_iterative.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001", "--guide_flag", "1", "--method", "iterative"]),
    ("cmd3_cmc_con", "CMC", "main_con.py", ["--batch_size", "32", "--label_rate", "5", "--learning_rate", "0.01"]),
    ("cmd4_cmc_lin", "CMC", "main_linear.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
    ("cmd5_attnsense", "supervised-baselines", "attnsense_main_ce.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
    ("cmd6_deepsense", "supervised-baselines", "deepsense_main_ce.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
    ("cmd7_single_imu", "supervised-baselines", "single_main_ce.py", ["--modality", "inertial", "--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
    ("cmd8_single_skel", "supervised-baselines", "single_main_ce.py", ["--modality", "skeleton", "--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
]


def run_readme_commands_raw():
    """Run all 8 README Quick Start commands literally with -B (no pycache) in real environment."""
    results = {}
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name, subdir, script, args in README_COMMANDS:
        cmd = [sys.executable, "-B", script] + args
        proc = subprocess.run(
            cmd,
            cwd=str(SAMPLE_DIR / subdir),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        results[name] = {
            "cwd": f"Cosmo/sample-code-UTD/{subdir}",
            "cmd": " ".join([script] + args),
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    return results


@contextmanager
def isolated_import_env(subdir, stub_tb=False, tb_mode="stop", stub_twocrop=False, block_makedirs=False):
    """Temporarily set cwd, sys.path, and optional in-memory stubs cleanly without touching disk.

    tb_mode:
      - 'stop': Logger.__init__ raises StopAtLogger (safe stopping point without executing training)
      - 'noop': Logger.__init__ and log_value record calls in memory and do not touch disk
    """
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    old_mods = {}
    local_names = [
        "util", "data_pre", "cosmo_model_guide", "cosmo_design",
        "cmc_model", "cmc_design", "attnsense_model", "deepsense_model",
        "single_model", "main_con", "main_linear_iterative", "main_linear",
        "attnsense_main_ce", "deepsense_main_ce", "single_main_ce",
    ]
    if stub_tb:
        local_names.append("tensorboard_logger")
    for n in local_names:
        if n in sys.modules:
            old_mods[n] = sys.modules.pop(n)

    orig_makedirs = os.makedirs
    created_dirs = []
    if block_makedirs:
        def fake_makedirs(path, *a, **kw):
            created_dirs.append(str(path))
        os.makedirs = fake_makedirs

    tb_logs = []
    if stub_tb:
        tb_mod = types.ModuleType("tensorboard_logger")

        class StopAtLogger(RuntimeError):
            pass

        if tb_mode == "stop":
            class DummyLogger:
                def __init__(self, logdir, flush_secs=2):
                    raise StopAtLogger(f"STOP_AT_TB_LOGGER: logdir={logdir}")
        else:
            class DummyLogger:
                def __init__(self, logdir, flush_secs=2):
                    self.logdir = logdir
                    tb_logs.append(("init", logdir))

                def log_value(self, name, value, step):
                    tb_logs.append((name, float(value) if hasattr(value, "__float__") else value, step))

        tb_mod.Logger = DummyLogger
        tb_mod.StopAtLogger = StopAtLogger
        tb_mod._logs = tb_logs
        sys.modules["tensorboard_logger"] = tb_mod

    target_dir = str(SAMPLE_DIR / subdir)
    sys.path.insert(0, target_dir)
    os.chdir(target_dir)

    if stub_twocrop:
        import util as local_util
        if not hasattr(local_util, "TwoCropTransform"):
            local_util.TwoCropTransform = object

    try:
        yield {"blocked_makedirs": created_dirs, "tb_logs": tb_logs}
    finally:
        os.makedirs = orig_makedirs
        os.chdir(old_cwd)
        sys.path[:] = old_path
        for n in local_names:
            sys.modules.pop(n, None)
        sys.modules.update(old_mods)


def load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def capture_exc(fn):
    try:
        val = fn()
        return {"ok": True, "value": repr(val)}
    except BaseException as e:
        return {
            "ok": False,
            "exc_type": type(e).__name__,
            "exc_msg": str(e),
            "traceback": traceback.format_exc(),
        }


def run_readme_commands_after_tb_isolation():
    """Run all 8 README commands with ONLY tensorboard_logger stubbed (+ os.makedirs blocked)."""
    results = {}
    for name, subdir, script, args in README_COMMANDS:
        with isolated_import_env(subdir, stub_tb=True, tb_mode="stop", block_makedirs=True) as ctx:
            old_argv = sys.argv[:]
            try:
                sys.argv = [script] + args
                def _run():
                    mod = load_module_from_path(script[:-3], SAMPLE_DIR / subdir / script)
                    return mod.main()
                res = capture_exc(_run)
                res["cwd"] = f"Cosmo/sample-code-UTD/{subdir}"
                res["cmd"] = " ".join([script] + args)
                res["blocked_makedirs"] = list(ctx["blocked_makedirs"])
                results[name] = res
            finally:
                sys.argv = old_argv

    # Also verify single_main_ce (inertial & skeleton) executes 1 real epoch (train + validate) on real 5% UTD data
    # when tb_logger is noop, num_workers=0, epochs=1, trial=1, and disk saves are mocked in memory.
    for mod_name in ("inertial", "skeleton"):
        with isolated_import_env("supervised-baselines", stub_tb=True, tb_mode="noop", block_makedirs=True) as ctx:
            old_argv = sys.argv[:]
            orig_savetxt = np.savetxt
            orig_torch_save = torch.save
            saved_paths = []
            try:
                np.savetxt = lambda fname, *a, **kw: saved_paths.append(f"savetxt:{fname}")
                torch.save = lambda obj, f, *a, **kw: saved_paths.append(f"torch.save:{f}")
                sys.argv = [
                    "single_main_ce.py", "--modality", mod_name,
                    "--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001",
                    "--num_workers", "0", "--epochs", "1", "--trial", "1",
                ]
                mod = load_module_from_path("single_main_ce", SAMPLE_DIR / "supervised-baselines" / "single_main_ce.py")
                res = capture_exc(mod.main)
                res["mocked_disk_saves"] = saved_paths
                res["tb_logs"] = ctx["tb_logs"]
                results[f"single_1epoch_smoke_{mod_name}"] = res
            finally:
                np.savetxt = orig_savetxt
                torch.save = orig_torch_save
                sys.argv = old_argv

    return results


def run_isolated_probes():
    out = {}

    # ------------------------------------------------------------------
    # R01: Cosmo/main_con.py parse_option (README args, default args, and --trial 0)
    # ------------------------------------------------------------------
    r01 = {}
    with isolated_import_env("Cosmo", stub_tb=True, block_makedirs=True):
        old_argv = sys.argv[:]
        try:
            mod = load_module_from_path("main_con", SAMPLE_DIR / "Cosmo" / "main_con.py")
            for case_name, argv in [
                ("readme_args", ["main_con.py", "--batch_size", "32", "--label_rate", "5", "--learning_rate", "0.01"]),
                ("default_args", ["main_con.py"]),
                ("explicit_trial_arg", ["main_con.py", "--trial", "0"]),
            ]:
                sys.argv = argv
                buf = io.StringIO()
                old_stderr = sys.stderr
                try:
                    sys.stderr = buf
                    res = capture_exc(mod.parse_option)
                finally:
                    sys.stderr = old_stderr
                res["captured_stderr"] = buf.getvalue()
                r01[case_name] = res
        finally:
            sys.argv = old_argv
    out["R01_cosmo_main_con"] = r01

    # ------------------------------------------------------------------
    # R03: Cosmo/main_linear_iterative.py NameError on guide_flag (guide_flag=1, guide_flag=0, default)
    # ------------------------------------------------------------------
    r03 = {}
    with isolated_import_env("Cosmo", block_makedirs=True):
        old_argv = sys.argv[:]
        try:
            mod = load_module_from_path("main_linear_iterative", SAMPLE_DIR / "Cosmo" / "main_linear_iterative.py")
            for case_name, argv in [
                ("readme_guide1", ["main_linear_iterative.py", "--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001", "--guide_flag", "1", "--method", "iterative"]),
                ("guide0", ["main_linear_iterative.py", "--guide_flag", "0"]),
                ("default_args", ["main_linear_iterative.py"]),
            ]:
                sys.argv = argv
                opt = mod.parse_option()
                res = capture_exc(lambda: mod.set_model(opt))
                res["opt_guide_flag"] = opt.guide_flag
                r03[case_name] = res
        finally:
            sys.argv = old_argv
    out["R03_cosmo_guide_flag"] = r03

    # ------------------------------------------------------------------
    # R04: ./record directory missing vs present (and check repo Cosmo dir)
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        old_cwd = os.getcwd()
        try:
            os.chdir(td)
            arr = np.zeros((27, 27))
            miss = capture_exc(lambda: np.savetxt("./record/confusion_result_labelrate_5_epoch5_0.txt", arr))
            os.makedirs("./record")
            present = capture_exc(lambda: np.savetxt("./record/confusion_result_labelrate_5_epoch5_0.txt", arr))
            out["R04_record_dir"] = {
                "repo_cosmo_has_record_dir": (SAMPLE_DIR / "Cosmo" / "record").exists(),
                "without_record_dir": miss,
                "with_record_dir": present,
            }
        finally:
            os.chdir(old_cwd)

    # ------------------------------------------------------------------
    # R05: Cosmo Attn constructor 3-layer failure
    # ------------------------------------------------------------------
    with isolated_import_env("Cosmo"):
        import cosmo_model_guide as cmg
        r05 = {}
        r05["via_LinearClassifierAttn_27_1"] = capture_exc(lambda: cmg.LinearClassifierAttn(27, 1))
        r05["via_LinearClassifierAttn_27_0"] = capture_exc(lambda: cmg.LinearClassifierAttn(27, 0))
        r05["direct_Attn_no_args"] = capture_exc(lambda: cmg.Attn())
        cmg.guide = 1
        try:
            r05["direct_Attn_with_global_guide"] = capture_exc(lambda: cmg.Attn())
        finally:
            delattr(cmg, "guide")
        out["R05_attn_layers"] = r05

    # ------------------------------------------------------------------
    # R06, R07, R08: CMC/main_con.py and CMC/cmc_design.py
    # ------------------------------------------------------------------
    cmc_con_src = (SAMPLE_DIR / "CMC" / "main_con.py").read_text(encoding="utf-8")
    twocrop_lines = [(i + 1, ln.strip()) for i, ln in enumerate(cmc_con_src.splitlines()) if "TwoCropTransform" in ln]
    with isolated_import_env("CMC", stub_tb=True, block_makedirs=True):
        out["R06_cmc_main_con_import"] = capture_exc(
            lambda: load_module_from_path("main_con", SAMPLE_DIR / "CMC" / "main_con.py")
        )
        import util as cmc_util
        out["R06_cmc_util_symbols"] = sorted(k for k in dir(cmc_util) if not k.startswith("__"))
        out["R06_twocrop_occurrences_in_cmc_main_con"] = twocrop_lines

    with isolated_import_env("CMC", stub_tb=True, stub_twocrop=True, block_makedirs=True):
        old_argv = sys.argv[:]
        try:
            sys.argv = ["main_con.py", "--batch_size", "32", "--label_rate", "5", "--learning_rate", "0.01"]
            mod = load_module_from_path("main_con", SAMPLE_DIR / "CMC" / "main_con.py")
            opt = mod.parse_option()
            out["R07_cmc_set_model"] = capture_exc(lambda: mod.set_model(opt))
        finally:
            sys.argv = old_argv

        import cmc_design
        out["R08_cmc_loss_init"] = capture_exc(lambda: cmc_design.CMCLoss())

    # ------------------------------------------------------------------
    # R09: supervised-baselines --trial type mismatch (attnsense, deepsense vs single)
    # ------------------------------------------------------------------
    r09 = {}
    for script, args in [
        ("attnsense_main_ce.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
        ("attnsense_main_ce.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001", "--trial", "5"]),
        ("deepsense_main_ce.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
        ("deepsense_main_ce.py", ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001", "--trial", "5"]),
        ("single_main_ce.py", ["--modality", "inertial", "--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
        ("single_main_ce.py", ["--modality", "skeleton", "--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
    ]:
        tag = "_".join(a.lstrip("-") for a in args if a in ("5", "inertial", "skeleton"))
        key = f"{script}_{tag}"
        with isolated_import_env("supervised-baselines", stub_tb=True, tb_mode="stop", block_makedirs=True) as ctx:
            old_argv = sys.argv[:]
            try:
                sys.argv = [script] + args
                mod = load_module_from_path(script[:-3], SAMPLE_DIR / "supervised-baselines" / script)
                opt = mod.parse_option()
                res = capture_exc(mod.main)
                res["opt_trial_type"] = type(opt.trial).__name__
                res["opt_trial_val"] = opt.trial
                r09[key] = res
            finally:
                sys.argv = old_argv
    out["R09_trial_type"] = r09

    # ------------------------------------------------------------------
    # R10: Comprehensive Stage-1 save path vs Stage-2 load path comparison (Cosmo & CMC)
    # ------------------------------------------------------------------
    r10 = {"CMC": {}, "Cosmo": {}}

    # CMC path comparison (real parse_option for both main_con [with tb & twocrop isolated] and main_linear)
    with isolated_import_env("CMC", stub_tb=True, stub_twocrop=True, block_makedirs=True):
        old_argv = sys.argv[:]
        try:
            cmc_con = load_module_from_path("main_con", SAMPLE_DIR / "CMC" / "main_con.py")
            cmc_lin = load_module_from_path("main_linear", SAMPLE_DIR / "CMC" / "main_linear.py")

            def cmc_stage1_path(argv):
                sys.argv = ["main_con.py"] + argv
                o = cmc_con.parse_option()
                return os.path.join(o.save_folder, "last.pth").replace("\\", "/")

            def cmc_stage2_path(argv):
                sys.argv = ["main_linear.py"] + argv
                o = cmc_lin.parse_option()
                return (o.ckpt + str(o.label_rate) + "_lr_0.01_decay_0.9_bsz_27_temp_0.07_trial_0_epoch_300/last.pth").replace("\\", "/")

            for case, s1_args, s2_args in [
                ("readme_quick_start", ["--batch_size", "32", "--label_rate", "5", "--learning_rate", "0.01"], ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001"]),
                ("script_defaults", [], []),
                ("paper_bsz64", ["--batch_size", "64", "--label_rate", "5", "--learning_rate", "0.01"], ["--batch_size", "16", "--label_rate", "5"]),
                ("stage1_cosine", ["--batch_size", "27", "--cosine"], []),
                ("stage1_epochs100", ["--batch_size", "27", "--epochs", "100"], []),
                ("custom_full_ckpt_arg", ["--batch_size", "32"], ["--ckpt", "./custom/last.pth"]),
            ]:
                p1 = cmc_stage1_path(s1_args)
                p2 = cmc_stage2_path(s2_args)
                r10["CMC"][case] = {"stage1_save": p1, "stage2_load": p2, "exact_match": p1 == p2}
        finally:
            sys.argv = old_argv

    # Cosmo path comparison (formula from main_con.py:89,97-99 assuming R01 fixed with trial='0', vs real main_linear_iterative.py:79,146)
    with isolated_import_env("Cosmo", block_makedirs=True):
        old_argv = sys.argv[:]
        try:
            cosmo_lin = load_module_from_path("main_linear_iterative", SAMPLE_DIR / "Cosmo" / "main_linear_iterative.py")

            def cosmo_stage1_formula(bsz=32, lr=0.01, decay=0.9, label_rate=5, temp=0.07, trial=0, epochs=300, cosine=False, warm=False):
                name = "Cosmo_UTD-MHAD_MyUTDmodel_label_{}_lr_{}_decay_{}_bsz_{}_temp_{}_trial_{}_epoch_{}".format(
                    label_rate, lr, decay, bsz, temp, trial, epochs
                )
                if cosine:
                    name += "_cosine"
                if bsz > 256 or warm:
                    name += "_warm"
                return f"./save/Cosmo/UTD-MHAD_models/{name}/last.pth"

            def cosmo_stage2_path(argv):
                sys.argv = ["main_linear_iterative.py"] + argv
                o = cosmo_lin.parse_option()
                return (o.ckpt + str(o.label_rate) + "_lr_0.01_decay_0.9_bsz_32_temp_0.07_trial_0_epoch_300/last.pth").replace("\\", "/")

            for case, s1_kw, s2_args in [
                ("readme_quick_start_assuming_trial0", dict(bsz=32, lr=0.01, label_rate=5), ["--batch_size", "16", "--label_rate", "5", "--learning_rate", "0.001", "--guide_flag", "1", "--method", "iterative"]),
                ("avoid_R02_bsz27", dict(bsz=27, lr=0.01, label_rate=5), ["--batch_size", "16", "--label_rate", "5"]),
                ("paper_bsz64", dict(bsz=64, lr=0.01, label_rate=5), ["--batch_size", "16", "--label_rate", "5"]),
                ("stage1_cosine", dict(bsz=32, cosine=True), []),
                ("stage1_epochs100", dict(bsz=32, epochs=100), []),
                ("custom_full_ckpt_arg", dict(bsz=32), ["--ckpt", "./custom/last.pth"]),
            ]:
                p1 = cosmo_stage1_formula(**s1_kw)
                p2 = cosmo_stage2_path(s2_args)
                r10["Cosmo"][case] = {"stage1_save_if_trial0": p1, "stage2_load": p2, "exact_match": p1 == p2}
        finally:
            sys.argv = old_argv
    out["R10_ckpt_paths"] = r10

    # ------------------------------------------------------------------
    # R02: Comprehensive BatchNorm1d bsz=1 tail-batch check across ALL models & label rates
    # ------------------------------------------------------------------
    # Arithmetic matrix for all supported label_rates
    r02_arith = {}
    for lr_pct in (5, 10, 15, 20, 30, 40):
        n_unlabel = int((20 - lr_pct / 5) * 27)
        n_label = int((lr_pct / 5) * 27)
        r02_arith[f"rate_{lr_pct}"] = {
            "n_unlabel": n_unlabel,
            "unlabel_rem": {str(b): n_unlabel % b for b in (16, 27, 32, 64, 128, 256)},
            "n_label": n_label,
            "label_rem": {str(b): n_label % b for b in (16, 27, 32, 64)},
        }

    # Real 5% UTD unlabeled data + DataLoader iteration (Cosmo & CMC)
    with isolated_import_env("Cosmo"):
        import data_pre as c_data
        import cosmo_model_guide as cmg
        num_unlabel = (1 * (20 - 5 / 5) * np.ones(27)).astype(int)
        x1, x2, y = c_data.load_data(27, num_unlabel, 3, 5)
        ds = c_data.Multimodal_dataset(x1, x2, y)
        b1_x1, b1_x2, _ = ds[0]
        b2_x1 = torch.stack([ds[0][0], ds[1][0]], dim=0)
        b2_x2 = torch.stack([ds[0][1], ds[1][1]], dim=0)

        # Iterate real DataLoader(bsz=32, drop_last=False) until failure on batch 17/17
        loader32 = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
        batch_sizes_32 = [b[0].shape[0] for b in loader32]
        loader27 = torch.utils.data.DataLoader(ds, batch_size=27, shuffle=False)
        batch_sizes_27 = [b[0].shape[0] for b in loader27]

        model = cmg.MyUTDModelFeature(input_size=1)
        model.train()
        res_bsz1_train = capture_exc(lambda: model(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0)))
        res_bsz2_train = capture_exc(lambda: tuple(t.shape for t in model(b2_x1, b2_x2)))
        model.eval()
        res_bsz1_eval = capture_exc(lambda: tuple(t.shape for t in model(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0))))

        # Cosmo Stage-2 iterative epoch 1..4 vs epoch 5 (isolating R05 constructor in memory ONLY for this check)
        class FixedCosmoAttn(cmg.Attn):
            def __init__(self, guide):
                torch.nn.Module.__init__(self)
                self.reduce_d1 = torch.nn.Linear(7552, 1280)
                self.reduce_d2 = torch.nn.Linear(2688, 1280)
                self.weight = torch.nn.Sequential(
                    torch.nn.Linear(2560, 1280), torch.nn.BatchNorm1d(1280), torch.nn.Tanh(),
                    torch.nn.Linear(1280, 128), torch.nn.BatchNorm1d(128), torch.nn.Tanh(),
                    torch.nn.Linear(128, 2), torch.nn.BatchNorm1d(2), torch.nn.Tanh(),
                )
                self.guide_flag = guide

        orig_attn = cmg.Attn
        try:
            cmg.Attn = FixedCosmoAttn
            cosmo_clf = cmg.LinearClassifierAttn(num_classes=27, guide=1)
        finally:
            cmg.Attn = orig_attn

        # Epochs 1..4: int(ep/5)%2 == 0 -> model.train(), classifier.eval()
        model.train()
        cosmo_clf.eval()
        cosmo_s2_ep4 = capture_exc(lambda: tuple(t.shape for t in cosmo_clf(*model.encoder(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0)))))
        # Epoch 5: int(5/5)%2 == 1 -> model.eval(), classifier.train()
        model.eval()
        cosmo_clf.train()
        cosmo_s2_ep5 = capture_exc(lambda: tuple(t.shape for t in cosmo_clf(*model.encoder(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0)))))

    with isolated_import_env("CMC"):
        import cmc_model
        cmc_feat = cmc_model.MyUTDModelFeature(input_size=1)
        cmc_feat.train()
        cmc_s1_bsz1 = capture_exc(lambda: cmc_feat(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0)))
        cmc_s1_bsz2 = capture_exc(lambda: tuple(t.shape for t in cmc_feat(b2_x1, b2_x2)))
        cmc_clf = cmc_model.LinearClassifierAttn(num_classes=27)
        cmc_feat.train()
        cmc_clf.train()
        cmc_s2_ep1_bsz1 = capture_exc(lambda: cmc_clf(*cmc_feat.encoder(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0)))[0].shape)

    with isolated_import_env("supervised-baselines"):
        import attnsense_model
        import deepsense_model
        import single_model
        sup_bsz1 = {}
        for label, fn in [
            ("attnsense", lambda: attnsense_model.MyUTDmodel(1, 27).train()(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0))),
            ("deepsense", lambda: deepsense_model.MyUTDmodel(1, 27).train()(b1_x1.unsqueeze(0), b1_x2.unsqueeze(0))),
            ("single_inertial", lambda: single_model.MyUTDmodel(1, 27, "inertial").train()(b1_x1.unsqueeze(0))),
            ("single_skeleton", lambda: single_model.MyUTDmodel(1, 27, "skeleton").train()(b1_x2.unsqueeze(0))),
        ]:
            sup_bsz1[label] = capture_exc(fn)

    out["R02_batchnorm1d_tail1"] = {
        "arithmetic_by_label_rate": r02_arith,
        "real_5pct_unlabel_n": len(ds),
        "real_5pct_loader_bsz32_batch_sizes": batch_sizes_32,
        "real_5pct_loader_bsz27_batch_sizes": batch_sizes_27,
        "cosmo_s1_bsz1_train": res_bsz1_train,
        "cosmo_s1_bsz2_train": res_bsz2_train,
        "cosmo_s1_bsz1_eval": res_bsz1_eval,
        "cosmo_s2_ep4_model_train_clf_eval_bsz1": cosmo_s2_ep4,
        "cosmo_s2_ep5_model_eval_clf_train_bsz1": cosmo_s2_ep5,
        "cmc_s1_bsz1_train": cmc_s1_bsz1,
        "cmc_s1_bsz2_train": cmc_s1_bsz2,
        "cmc_s2_ep1_both_train_bsz1": cmc_s2_ep1_bsz1,
        "supervised_baselines_bsz1_train": sup_bsz1,
    }

    # ------------------------------------------------------------------
    # C01: Real save_model + torch.load in PyTorch 1.8.1 (including Namespace + weights_only kwarg test)
    # ------------------------------------------------------------------
    with isolated_import_env("Cosmo"):
        import util as c_util
        import cosmo_model_guide as cmg
        m = cmg.MyUTDModelFeature(input_size=1)
        opt_ns = argparse.Namespace(learning_rate=0.01, momentum=0.9, weight_decay=1e-4, batch_size=32, trial=0, method="Cosmo")
        optimizer = c_util.set_optimizer(opt_ns, m)
        buf = io.BytesIO()
        c_util.save_model(m, optimizer, opt_ns, 300, buf)

        def _load_full_and_apply():
            buf.seek(0)
            ckpt = torch.load(buf, map_location="cpu")
            m2 = cmg.MyUTDModelFeature(input_size=1)
            msg = m2.load_state_dict(ckpt["model"])
            return {
                "keys": sorted(ckpt.keys()),
                "opt_type": type(ckpt["opt"]).__name__,
                "opt_method": ckpt["opt"].method,
                "epoch": ckpt["epoch"],
                "load_state_dict": repr(msg),
            }

        buf.seek(0)
        load_full = capture_exc(_load_full_and_apply)
        buf.seek(0)
        load_weights_only_kwarg = capture_exc(lambda: torch.load(buf, map_location="cpu", weights_only=False))

        buf2 = io.BytesIO()
        torch.save({"model": m.state_dict()}, buf2)
        buf2.seek(0)
        load_sd_only = capture_exc(lambda: sorted(torch.load(buf2, map_location="cpu").keys()))

        out["C01_torch_load_py397_pt181"] = {
            "torch_version": torch.__version__,
            "torch_load_sig": str(inspect.signature(torch.load)),
            "save_model_full_with_Namespace": load_full,
            "weights_only_kwarg_in_pt181": load_weights_only_kwarg,
            "state_dict_only": load_sd_only,
        }

    # ------------------------------------------------------------------
    # C02: DataParallel key prefix 2x3 matrix (CPU-only host; GPU branches simulated)
    # ------------------------------------------------------------------
    c02_matrix = {}
    for pkg, mod_name in [("Cosmo", "cosmo_model_guide"), ("CMC", "cmc_model")]:
        with isolated_import_env(pkg):
            mod = __import__(mod_name)
            m_plain = mod.MyUTDModelFeature(input_size=1)
            sd_plain = {k: v.clone() for k, v in m_plain.state_dict().items()}
            sd_dp = {}
            for k, v in sd_plain.items():
                if k.startswith("encoder."):
                    sd_dp["encoder.module." + k[len("encoder."):]] = v.clone()
                else:
                    sd_dp[k] = v.clone()

            def simulate_load(src_sd, target_mode):
                m_tgt = mod.MyUTDModelFeature(input_size=1)
                sd = dict(src_sd)
                if target_mode == "multi_gpu":
                    class DummyDP(torch.nn.Module):
                        def __init__(self, inner):
                            super().__init__()
                            self.module = inner
                    m_tgt.encoder = DummyDP(m_tgt.encoder)
                elif target_mode == "single_gpu":
                    sd = {k.replace("module.", ""): v for k, v in sd.items()}
                elif target_mode == "cpu":
                    pass  # original code skips `if torch.cuda.is_available():`
                res = capture_exc(lambda: m_tgt.load_state_dict(sd))
                if not res["ok"]:
                    # Summarize missing/unexpected counts for clean readability
                    msg = res["exc_msg"]
                    quote = '"'
                    res["summary"] = msg.splitlines()[0] + " | " + " ; ".join(
                        f"{part.split(':')[0].strip()}={part.count(quote) // 2}"
                        for part in msg.splitlines()[1:] if ":" in part
                    )
                return res

            pkg_res = {}
            for src_name, src_sd in [("plain", sd_plain), ("dp_encoder", sd_dp)]:
                for tgt_mode in ("cpu", "single_gpu", "multi_gpu"):
                    pkg_res[f"{src_name}_to_{tgt_mode}"] = simulate_load(src_sd, tgt_mode)
            c02_matrix[pkg] = pkg_res
    out["C02_dataparallel_matrix"] = {
        "host_cuda_available": torch.cuda.is_available(),
        "gpu_branches_simulated": True,
        "matrix": c02_matrix,
    }

    # ------------------------------------------------------------------
    # C03: accuracy topk=(1, 5) when num_classes=3, 4 vs 5, 27
    # ------------------------------------------------------------------
    c03 = {}
    for pkg in ("Cosmo", "CMC", "supervised-baselines"):
        with isolated_import_env(pkg):
            import util as u
            pkg_c03 = {}
            for nc in (3, 4, 5, 27):
                torch.manual_seed(0)
                logits = torch.randn(4, nc)
                tgt = torch.arange(4) % nc
                pkg_c03[f"num_classes_{nc}"] = capture_exc(lambda: [x.item() for x in u.accuracy(logits, tgt, topk=(1, 5))])
            c03[pkg] = pkg_c03
    out["C03_topk5_small_classes"] = c03

    # ------------------------------------------------------------------
    # C04: Cosmo FeatureConstructor + ConFusionLoss for num_positive = 0, 1, 2, 5, 9, 10, 11
    # ------------------------------------------------------------------
    with isolated_import_env("Cosmo"):
        import cosmo_design
        torch.manual_seed(0)
        f1 = torch.nn.functional.normalize(torch.randn(4, 128), dim=1)
        f2 = torch.nn.functional.normalize(torch.randn(4, 128), dim=1)
        loss_fn = cosmo_design.ConFusionLoss(temperature=0.07)
        c04 = {}
        for np_v in (0, 1, 2, 5, 9, 10, 11):
            def _eval_c04(v=np_v):
                w = np.arange(1, v + 1) / 10.0
                feats = cosmo_design.FeatureConstructor(f1, f2, v)
                lv = loss_fn(feats).item()
                return {
                    "imu_weights": [round(float(x), 4) for x in w],
                    "skel_weights": [round(float(1.0 - x), 4) for x in w],
                    "shape": list(feats.shape),
                    "loss": lv,
                    "is_nan": bool(np.isnan(lv)),
                    "has_negative_skel_weight": bool(np.any(1.0 - w < 0)),
                }
            r = capture_exc(_eval_c04)
            if r["ok"]:
                c04[str(np_v)] = _eval_c04()
            else:
                c04[str(np_v)] = r
        out["C04_cosmo_num_positive"] = c04

    # ------------------------------------------------------------------
    # C05: CMC FeatureConstructor ignores num_positive
    # ------------------------------------------------------------------
    with isolated_import_env("CMC"):
        import cmc_design
        torch.manual_seed(0)
        f1 = torch.randn(4, 128)
        f2 = torch.randn(4, 128)
        ref = cmc_design.FeatureConstructor(f1, f2, 2)
        out["C05_cmc_num_positive"] = {
            str(k): {
                "shape": list(cmc_design.FeatureConstructor(f1, f2, k).shape),
                "bitwise_equal_to_k2": bool(torch.equal(cmc_design.FeatureConstructor(f1, f2, k), ref)),
            }
            for k in (0, 1, 2, 5, 9)
        }

    # ------------------------------------------------------------------
    # C06: label_rate handling across all 3 data_pre.py + packaged folders
    # ------------------------------------------------------------------
    train_dirs = sorted(p.name for p in (SAMPLE_DIR / "UTD-data" / "split-6-2" / "train").iterdir() if p.is_dir())
    c06 = {"packaged_utd_train_dirs": train_dirs}
    for pkg in ("Cosmo", "CMC", "supervised-baselines"):
        with isolated_import_env(pkg):
            import data_pre as dp
            c06[pkg] = {
                "flag1_label_rate_5": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 1, 5).shape),
                "flag1_label_rate_10": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 1, 10)),
                "flag1_label_rate_15": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 1, 15)),
                "flag1_label_rate_25": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 1, 25)),
                "flag3_label_rate_25": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 3, 25)),
                "flag3_label_rate_10": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 3, 10)),
                "flag2_test_label_rate_25": capture_exc(lambda: dp.load_class_data_single("inertial", 0, 2, 25).shape),
            }
    out["C06_label_rate_handling"] = c06

    # ------------------------------------------------------------------
    # T10: Static AST scan for warmup_learning_rate + dynamic LR check (lr=0.1, warm vs no_warm)
    # ------------------------------------------------------------------
    entry_files = [
        ("Cosmo", "main_con.py"),
        ("Cosmo", "main_linear_iterative.py"),
        ("CMC", "main_con.py"),
        ("CMC", "main_linear.py"),
        ("supervised-baselines", "attnsense_main_ce.py"),
        ("supervised-baselines", "deepsense_main_ce.py"),
        ("supervised-baselines", "single_main_ce.py"),
    ]
    t10_ast = {}
    for pkg, fn in entry_files:
        src = (SAMPLE_DIR / pkg / fn).read_text(encoding="utf-8")
        tree = ast.parse(src)
        calls = [
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ((isinstance(node.func, ast.Name) and node.func.id == "warmup_learning_rate")
                 or (isinstance(node.func, ast.Attribute) and node.func.attr == "warmup_learning_rate"))
        ]
        imports = [
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and any(a.name == "warmup_learning_rate" for a in node.names)
        ]
        t10_ast[f"{pkg}/{fn}"] = {"import_lines": imports, "call_lines": calls}
    with isolated_import_env("Cosmo"):
        import util as c_util
        p = torch.nn.Parameter(torch.zeros(1))
        opt_no_warm = argparse.Namespace(learning_rate=0.1, cosine=False, lr_decay_epochs=[100, 200, 300], lr_decay_rate=0.9, epochs=300, warm=False)
        opt_warm = argparse.Namespace(learning_rate=0.1, cosine=False, lr_decay_epochs=[100, 200, 300], lr_decay_rate=0.9, epochs=300, warm=True, warmup_from=0.01, warm_epochs=10, warmup_to=0.1)
        o1 = torch.optim.SGD([p], lr=0.1)
        o2 = torch.optim.SGD([p], lr=0.1)
        o_expected = torch.optim.SGD([p], lr=0.1)
        lrs1, lrs2, lrs_if_called = [], [], []
        for ep in range(1, 13):
            c_util.adjust_learning_rate(opt_no_warm, o1, ep)
            c_util.adjust_learning_rate(opt_warm, o2, ep)
            c_util.adjust_learning_rate(opt_warm, o_expected, ep)
            c_util.warmup_learning_rate(opt_warm, ep, 0, 10, o_expected)
            lrs1.append(round(o1.param_groups[0]["lr"], 6))
            lrs2.append(round(o2.param_groups[0]["lr"], 6))
            lrs_if_called.append(round(o_expected.param_groups[0]["lr"], 6))
        out["T10_warmup"] = {
            "ast_scan": t10_ast,
            "lr0.1_no_warm_ep1_12": lrs1,
            "lr0.1_warm_actual_ep1_12": lrs2,
            "lr0.1_warm_if_called_ep1_12": lrs_if_called,
            "actual_identical_to_no_warm": lrs1 == lrs2,
        }

    # ------------------------------------------------------------------
    # T11: --dataset USC-HAR / ours still loads UTD files across all 7 entrypoints
    # ------------------------------------------------------------------
    t11 = {}
    for pkg, fn in entry_files:
        src = (SAMPLE_DIR / pkg / fn).read_text(encoding="utf-8")
        has_usc = "'USC-HAR'" in src
        has_ours = "'ours'" in src
        uses_dataset_in_load = "opt.dataset" in src.split("def set_loader")[1].split("def set_model")[0]
        t11[f"{pkg}/{fn}"] = {
            "accepts_USC_HAR": has_usc,
            "accepts_ours": has_ours,
            "set_loader_uses_opt_dataset": uses_dataset_in_load,
        }
    with isolated_import_env("supervised-baselines", stub_tb=True, block_makedirs=True):
        old_argv = sys.argv[:]
        orig_npload = np.load
        loaded_paths = []
        def spy_load(path, *a, **kw):
            loaded_paths.append(str(path))
            return orig_npload(path, *a, **kw)
        try:
            sys.argv = ["single_main_ce.py", "--dataset", "USC-HAR", "--modality", "inertial", "--num_workers", "0"]
            mod = load_module_from_path("single_main_ce", SAMPLE_DIR / "supervised-baselines" / "single_main_ce.py")
            opt = mod.parse_option()
            np.load = spy_load
            mod.set_loader(opt)
            t11["dynamic_single_USC_HAR"] = {
                "opt_dataset": opt.dataset,
                "opt_model_name": opt.model_name,
                "opt_save_folder": opt.save_folder.replace("\\", "/"),
                "first_3_npload_paths": loaded_paths[:3],
                "all_paths_under_UTD_data": all(p.startswith("../UTD-data/") for p in loaded_paths),
                "total_nploads": len(loaded_paths),
            }
        finally:
            np.load = orig_npload
            sys.argv = old_argv
    out["T11_dataset_flag"] = t11

    # ------------------------------------------------------------------
    # T12: CMC/main_con.py --method ConFusion only changes model_name
    # ------------------------------------------------------------------
    method_lines = [(i + 1, line.strip()) for i, line in enumerate(cmc_con_src.splitlines()) if "method" in line]
    with isolated_import_env("CMC", stub_tb=True, stub_twocrop=True, block_makedirs=True):
        old_argv = sys.argv[:]
        try:
            mod = load_module_from_path("main_con", SAMPLE_DIR / "CMC" / "main_con.py")
            sys.argv = ["main_con.py", "--method", "ConFusion"]
            opt_cf = mod.parse_option()
            t12_model_name = opt_cf.model_name
            t12_save_folder = opt_cf.save_folder.replace("\\", "/")
        finally:
            sys.argv = old_argv
    out["T12_cmc_method"] = {
        "method_lines_in_cmc_main_con": method_lines,
        "method_ConFusion_model_name": t12_model_name,
        "method_ConFusion_save_folder": t12_save_folder,
    }

    # ------------------------------------------------------------------
    # Candidate A: --syncBN without apex across all 5 scripts declaring --syncBN
    # ------------------------------------------------------------------
    cand_a = {}
    for pkg, fn in [
        ("Cosmo", "main_con.py"),
        ("CMC", "main_con.py"),
        ("supervised-baselines", "attnsense_main_ce.py"),
        ("supervised-baselines", "deepsense_main_ce.py"),
        ("supervised-baselines", "single_main_ce.py"),
    ]:
        with isolated_import_env(pkg, stub_tb=True, stub_twocrop=(pkg == "CMC"), block_makedirs=True):
            mod = load_module_from_path(fn[:-3], SAMPLE_DIR / pkg / fn)
            if pkg == "CMC":
                class _DummyLoss(torch.nn.Module):
                    def __init__(self, temperature=0.07):
                        super().__init__()
                mod.ConFusionLoss = _DummyLoss
            opt = argparse.Namespace(temp=0.07, syncBN=True, num_class=27, modality="inertial")
            cand_a[f"{pkg}/{fn}"] = capture_exc(lambda: mod.set_model(opt))
    out["CandidateA_syncBN_no_apex"] = cand_a

    # ------------------------------------------------------------------
    # Candidate B: Full save_model -> torch.load -> strict cross-load Cosmo <-> CMC + forward pass
    # ------------------------------------------------------------------
    with isolated_import_env("Cosmo"):
        import cosmo_model_guide as cmg
        import util as cosmo_util
        cosmo_m = cmg.MyUTDModelFeature(input_size=1)
        cosmo_opt = argparse.Namespace(method="Cosmo", dataset="UTD-MHAD", label_rate=15, learning_rate=0.01, momentum=0.9, weight_decay=1e-4)
        cosmo_optim = cosmo_util.set_optimizer(cosmo_opt, cosmo_m)
        buf_cosmo = io.BytesIO()
        cosmo_util.save_model(cosmo_m, cosmo_optim, cosmo_opt, 300, buf_cosmo)
        cosmo_sd = {k: v.clone() for k, v in cosmo_m.state_dict().items()}

    with isolated_import_env("CMC"):
        import cmc_model as cm
        import util as cmc_util
        cmc_m = cm.MyUTDModelFeature(input_size=1)
        cmc_opt = argparse.Namespace(method="CMC", dataset="UTD-MHAD", label_rate=5, learning_rate=0.01, momentum=0.9, weight_decay=1e-4)
        cmc_optim = cmc_util.set_optimizer(cmc_opt, cmc_m)
        buf_cmc = io.BytesIO()
        cmc_util.save_model(cmc_m, cmc_optim, cmc_opt, 300, buf_cmc)
        cmc_sd = {k: v.clone() for k, v in cmc_m.state_dict().items()}

        # Load Cosmo checkpoint (label_rate=15, method='Cosmo') into CMC Stage-2 model
        buf_cosmo.seek(0)
        loaded_cosmo = torch.load(buf_cosmo, map_location="cpu")
        cmc_load_cosmo = capture_exc(lambda: cmc_m.load_state_dict(loaded_cosmo["model"], strict=True))
        cmc_m.eval()
        cmc_fwd_after_cosmo = capture_exc(lambda: tuple(t.shape for t in cmc_m.encoder(b2_x1, b2_x2)))

    with isolated_import_env("Cosmo"):
        import cosmo_model_guide as cmg
        cosmo_m2 = cmg.MyUTDModelFeature(input_size=1)
        buf_cmc.seek(0)
        loaded_cmc = torch.load(buf_cmc, map_location="cpu")
        cosmo_load_cmc = capture_exc(lambda: cosmo_m2.load_state_dict(loaded_cmc["model"], strict=True))
        cosmo_m2.eval()
        cosmo_fwd_after_cmc = capture_exc(lambda: tuple(t.shape for t in cosmo_m2.encoder(b2_x1, b2_x2)))

    same_keys = list(cosmo_sd.keys()) == list(cmc_sd.keys())
    same_shapes = all(cosmo_sd[k].shape == cmc_sd[k].shape for k in cosmo_sd) if same_keys else False
    out["CandidateB_cross_load_ckpt"] = {
        "num_state_dict_entries": len(cosmo_sd),
        "exact_same_keys": same_keys,
        "exact_same_shapes": same_shapes,
        "cosmo_ckpt_opt_meta": {"method": loaded_cosmo["opt"].method, "label_rate": loaded_cosmo["opt"].label_rate},
        "cmc_ckpt_opt_meta": {"method": loaded_cmc["opt"].method, "label_rate": loaded_cmc["opt"].label_rate},
        "cmc_strict_load_cosmo": cmc_load_cosmo,
        "cmc_encoder_fwd_after_cosmo_ckpt": cmc_fwd_after_cosmo,
        "cosmo_strict_load_cmc": cosmo_load_cmc,
        "cosmo_encoder_fwd_after_cmc_ckpt": cosmo_fwd_after_cmc,
    }

    return out


def main():
    report = {
        "env": env_info(),
        "readme_raw_commands": run_readme_commands_raw(),
        "readme_after_tb_isolation": run_readme_commands_after_tb_isolation(),
        "isolated_probes": run_isolated_probes(),
    }
    out_file = OUT_DIR / "pkg3_results_py397_pt181.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_file}")
    print("ENV:", report["env"]["python_short"], "torch", report["env"]["torch"], "np", report["env"]["numpy"], "sklearn", report["env"]["sklearn"], "cv2", report["env"]["opencv"])
    print("--- RAW 8 README COMMANDS ---")
    for k, v in report["readme_raw_commands"].items():
        last_line = [ln for ln in v["stderr"].strip().splitlines() if ln.strip()][-1] if v["stderr"].strip() else "(no stderr)"
        print(f"  RAW {k}: rc={v['returncode']} | {last_line}")
    print("--- AFTER TB ISOLATION ---")
    for k, v in report["readme_after_tb_isolation"].items():
        if v.get("ok"):
            print(f"  ISO {k}: OK -> {v.get('value')} | saves={v.get('mocked_disk_saves')}")
        else:
            print(f"  ISO {k}: {v.get('exc_type')}: {v.get('exc_msg')}")
    print("--- KEY CHECKS ---")
    print("C01:", json.dumps(report["isolated_probes"]["C01_torch_load_py397_pt181"], ensure_ascii=False))
    print("R10 CMC:", json.dumps(report["isolated_probes"]["R10_ckpt_paths"]["CMC"], ensure_ascii=False))
    print("R10 Cosmo:", json.dumps(report["isolated_probes"]["R10_ckpt_paths"]["Cosmo"], ensure_ascii=False))
    print("R02 S2 ep4/ep5:", report["isolated_probes"]["R02_batchnorm1d_tail1"]["cosmo_s2_ep4_model_train_clf_eval_bsz1"]["ok"], report["isolated_probes"]["R02_batchnorm1d_tail1"]["cosmo_s2_ep5_model_eval_clf_train_bsz1"]["exc_msg"])
    print("R02 sup bsz1:", {k: v["exc_msg"] for k, v in report["isolated_probes"]["R02_batchnorm1d_tail1"]["supervised_baselines_bsz1_train"].items()})
    print("CandB:", json.dumps(report["isolated_probes"]["CandidateB_cross_load_ckpt"], ensure_ascii=False))


if __name__ == "__main__":
    main()
