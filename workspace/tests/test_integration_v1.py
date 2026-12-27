"""End-to-end integration tests on a tiny fixed dataset covering Stage 1->2 handoff and all 6 methods (Step 14)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
from typing import Dict, Tuple
import unittest

import numpy as np

from v1.checkpoint import CheckpointIdentityError
from v1.config import CANONICAL_METHODS, ExperimentConfig
from v1.data import (
    ClassLabelMapper,
    RecordEntry,
    SplitManifest,
    UTDPairedDataset,
)
from v1.normalization import NormalizationStats, fit_normalization_from_arrays
from v1.provenance import verify_readonly_boundaries
from v1.runner import execute_experiment


def _build_tiny_fixture(
    seed: int = 1234,
) -> Tuple[
    Dict[str, RecordEntry],
    SplitManifest,
    NormalizationStats,
    Dict[str, UTDPairedDataset],
]:
    """Construct a deterministic, strictly isolated 3-class tiny dataset for fast integration tests."""
    rng = np.random.RandomState(seed)
    actions = (1, 2, 3)
    mapper = ClassLabelMapper(actions)

    catalog: Dict[str, RecordEntry] = {}
    sup_ids = []
    unlabel_ids = []
    val_ids = []
    test_ids = []

    # Training subjects s1..s6: per class -> 2 sup (s1,s2), 4 unlabel (s3,s4,s5,s6 t1), 2 val (s5,s6 t2)
    for act in actions:
        for s_idx, subj in enumerate(("s1", "s2"), start=1):
            rid = f"a{act}_{subj}_t1"
            sup_ids.append(rid)
            catalog[rid] = RecordEntry(rid, act, subj, 1, "label", "", "")
        for subj in ("s3", "s4", "s5", "s6"):
            rid = f"a{act}_{subj}_t1"
            unlabel_ids.append(rid)
            catalog[rid] = RecordEntry(rid, act, subj, 1, "unlabel", "", "")
        for subj in ("s5", "s6"):
            rid = f"a{act}_{subj}_t2"
            val_ids.append(rid)
            catalog[rid] = RecordEntry(rid, act, subj, 2, "unlabel", "", "")
        for subj in ("s7", "s8"):
            rid = f"a{act}_{subj}_t1"
            test_ids.append(rid)
            catalog[rid] = RecordEntry(rid, act, subj, 1, "test", "", "")

    manifest = SplitManifest(
        dataset="UTD-MHAD",
        split_id="s7_s8",
        protocol="strict",
        label_rate=5,
        split_seed=seed,
        selected_actions=actions,
        train_subjects=("s1", "s2", "s3", "s4", "s5", "s6"),
        test_subjects=("s7", "s8"),
        sup_train_ids=tuple(sup_ids),  # 6 records
        unlabel_pretrain_ids=tuple(unlabel_ids),  # 12 records
        val_ids=tuple(val_ids),  # 6 records
        idle_train_ids=(),
        test_ids=tuple(test_ids),  # 6 records
    )

    def _synth(rids):
        imu_list, skel_list, y_list = [], [], []
        for rid in rids:
            act = catalog[rid].action
            cls_idx = mapper.action_to_index(act)
            imu_list.append(rng.randn(120, 6) + cls_idx * 1.5)
            skel_list.append(rng.randn(40, 20, 3) + cls_idx * 1.5)
            y_list.append(cls_idx)
        return np.stack(imu_list), np.stack(skel_list), y_list

    raw_parts = {
        "sup_train": _synth(manifest.sup_train_ids),
        "unlabel_pretrain": _synth(manifest.unlabel_pretrain_ids),
        "val": _synth(manifest.val_ids),
        "test": _synth(manifest.test_ids),
    }

    fit_ids = list(manifest.sup_train_ids) + list(manifest.unlabel_pretrain_ids)
    fit_imu = np.concatenate([raw_parts["sup_train"][0], raw_parts["unlabel_pretrain"][0]], axis=0)
    fit_skel = np.concatenate([raw_parts["sup_train"][1], raw_parts["unlabel_pretrain"][1]], axis=0)

    norm_stats = fit_normalization_from_arrays(
        imu=fit_imu,
        skeleton=fit_skel,
        fit_record_ids=fit_ids,
        split_id="s7_s8",
        forbidden_ids=list(manifest.val_ids) + list(manifest.test_ids),
    )

    datasets: Dict[str, UTDPairedDataset] = {}
    id_lookup = {
        "sup_train": manifest.sup_train_ids,
        "unlabel_pretrain": manifest.unlabel_pretrain_ids,
        "val": manifest.val_ids,
        "test": manifest.test_ids,
    }
    for name, (im, sk, ys) in raw_parts.items():
        n_im, n_sk = norm_stats.transform(im, sk)
        datasets[name] = UTDPairedDataset(n_im, n_sk, ys, id_lookup[name])

    return catalog, manifest, norm_stats, datasets


class TestV1Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog, cls.manifest, cls.norm_stats, cls.datasets = _build_tiny_fixture(seed=2026)
        cls.fast_qom = {"hopkins_repeats": 5, "k_max": 5, "kmeans_n_init": 2}

    def _assert_supervised_artifacts_complete(self, run_result: Dict) -> None:
        layout = run_result["layout"]
        summary = run_result["summary"]

        self.assertTrue(layout.config_json_path.is_file())
        self.assertTrue(layout.split_manifest_path.is_file())
        self.assertTrue(layout.norm_stats_path.is_file())
        self.assertTrue(layout.metrics_jsonl_path.is_file())
        self.assertTrue(layout.metrics_csv_path.is_file())
        self.assertTrue(layout.summary_json_path.is_file())
        self.assertTrue(layout.log_path.is_file())
        self.assertTrue((layout.checkpoints_dir / "best_val.pth").is_file())
        self.assertTrue((layout.checkpoints_dir / "last.pth").is_file())
        self.assertTrue((layout.artifacts_dir / "attention_by_action.json").is_file())

        for tag in ("best_val_C", "last_B", "diag_test_peak_A"):
            cm_path = layout.artifacts_dir / f"confusion_{tag}.csv"
            pred_path = layout.artifacts_dir / f"predictions_{tag}.csv"
            self.assertTrue(cm_path.is_file(), f"Missing {cm_path}")
            self.assertTrue(pred_path.is_file(), f"Missing {pred_path}")
            with pred_path.open("r", encoding="utf-8", newline="") as pf:
                rows = list(csv.DictReader(pf))
            self.assertEqual(len(rows), len(self.manifest.test_ids))
            self.assertEqual(
                [r["record_id"] for r in rows], sorted(self.manifest.test_ids)
            )
            for r in rows:
                b_sum = float(r["beta_final_imu"]) + float(r["beta_final_skel"])
                self.assertAlmostEqual(b_sum, 1.0, places=5)

        self.assertTrue(summary["checkpoints"]["replay_best_val_verified"])
        self.assertIn("code_version", summary)
        self.assertIn("primary_val_selected_C", summary)
        self.assertIn("last_epoch_B_result", summary)
        self.assertIn("diagnostic_test_peak_A", summary)
        self.assertTrue(summary["diagnostic_test_peak_A"]["is_diagnostic_only"])

    def test_cosmo_stage1_one_batch_stage2_alternating_and_joint_finetune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)

            # 1. Stage 1 one-batch update (12 unlabeled samples, batch_size=12 -> 1 batch)
            cfg_s1 = ExperimentConfig(
                method="cosmo",
                stage="pretrain",
                selected_classes=(1, 2, 3),
                pretrain_batch_size=12,
                pretrain_epochs=1,
                seed=2026,
                trial_id=0,
            )
            res_s1 = execute_experiment(
                cfg_s1,
                output_root=out_root,
                enforce_workspace_boundary=False,
                catalog=self.catalog,
                split_manifest=self.manifest,
                norm_stats=self.norm_stats,
                datasets=self.datasets,
                qom_options=self.fast_qom,
            )
            s1_ckpt = res_s1["stage1_ckpt_path"]
            self.assertTrue(s1_ckpt.is_file())
            self.assertTrue(res_s1["layout"].stage1_manifest_path.is_file())
            self.assertTrue(res_s1["layout"].qom_report_path.is_file())
            self.assertEqual(res_s1["summary"]["final_epoch"]["num_steps"], 1)

            # 2. Stage 2 alternating freeze (T_iter=1, sup_epochs=2, batch_size=6 -> 1 batch/epoch: encoder then classifier)
            cfg_s2_iter = ExperimentConfig(
                method="cosmo",
                stage="supervised",
                selected_classes=(1, 2, 3),
                sup_batch_size=6,
                sup_epochs=2,
                iterative_epochs=1,
                stage1_ckpt_path=str(s1_ckpt),
                seed=2026,
                trial_id=0,
            )
            res_s2_iter = execute_experiment(
                cfg_s2_iter,
                output_root=out_root,
                enforce_workspace_boundary=False,
                catalog=self.catalog,
                split_manifest=self.manifest,
                norm_stats=self.norm_stats,
                datasets=self.datasets,
                qom_options=self.fast_qom,
            )
            self._assert_supervised_artifacts_complete(res_s2_iter)

            ep_lines = [
                json.loads(line)
                for line in res_s2_iter["layout"].metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["phase"] for r in ep_lines], ["encoder", "classifier"])
            self.assertTrue(all(r["frozen_side_unchanged"] for r in ep_lines))

            # 3. Stage 2 joint fine-tuning (T_iter=0 -> finetune, 1 epoch, 1 batch)
            cfg_s2_ft = ExperimentConfig(
                method="cosmo",
                stage="supervised",
                selected_classes=(1, 2, 3),
                sup_batch_size=6,
                sup_epochs=1,
                iterative_epochs=0,
                stage1_ckpt_path=str(s1_ckpt),
                seed=2026,
                trial_id=0,
            )
            res_s2_ft = execute_experiment(
                cfg_s2_ft,
                output_root=out_root,
                enforce_workspace_boundary=False,
                catalog=self.catalog,
                split_manifest=self.manifest,
                norm_stats=self.norm_stats,
                datasets=self.datasets,
                qom_options=self.fast_qom,
            )
            self._assert_supervised_artifacts_complete(res_s2_ft)
            ft_lines = [
                json.loads(line)
                for line in res_s2_ft["layout"].metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["phase"] for r in ft_lines], ["joint"])

    def test_all_six_methods_unified_entrypoint_and_cross_method_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)

            # Pretrain Stage 1 for both CMC and Cosmo on identical unlabeled manifest
            stage1_ckpts: Dict[str, Path] = {}
            for m in ("cmc", "cosmo"):
                cfg_pre = ExperimentConfig(
                    method=m,
                    stage="pretrain",
                    selected_classes=(1, 2, 3),
                    pretrain_batch_size=12,
                    pretrain_epochs=1,
                    seed=2026,
                    trial_id=0,
                )
                r_pre = execute_experiment(
                    cfg_pre,
                    output_root=out_root,
                    enforce_workspace_boundary=False,
                    catalog=self.catalog,
                    split_manifest=self.manifest,
                    norm_stats=self.norm_stats,
                    datasets=self.datasets,
                    qom_options=self.fast_qom,
                )
                stage1_ckpts[m] = r_pre["stage1_ckpt_path"]

            # Negative C08 integration check: Cosmo Stage 2 refuses CMC Stage 1 checkpoint
            bad_cosmo = ExperimentConfig(
                method="cosmo",
                stage="supervised",
                selected_classes=(1, 2, 3),
                sup_batch_size=6,
                sup_epochs=1,
                stage1_ckpt_path=str(stage1_ckpts["cmc"]),
                seed=2026,
                trial_id=0,
            )
            with self.assertRaises(CheckpointIdentityError):
                execute_experiment(
                    bad_cosmo,
                    output_root=out_root,
                    enforce_workspace_boundary=False,
                    catalog=self.catalog,
                    split_manifest=self.manifest,
                    norm_stats=self.norm_stats,
                    datasets=self.datasets,
                )

            # Run supervised entrypoint for all 6 Table-2 methods
            sup_hashes = set()
            for m in CANONICAL_METHODS:
                ckpt_arg = str(stage1_ckpts[m]) if m in stage1_ckpts else None
                cfg_sup = ExperimentConfig(
                    method=m,
                    stage="supervised",
                    selected_classes=(1, 2, 3),
                    sup_batch_size=6,
                    sup_epochs=2,
                    stage1_ckpt_path=ckpt_arg,
                    seed=2026,
                    trial_id=0,
                )
                r_sup = execute_experiment(
                    cfg_sup,
                    output_root=out_root,
                    enforce_workspace_boundary=False,
                    catalog=self.catalog,
                    split_manifest=self.manifest,
                    norm_stats=self.norm_stats,
                    datasets=self.datasets,
                    qom_options=self.fast_qom,
                )
                self._assert_supervised_artifacts_complete(r_sup)
                saved_manifest = json.loads(
                    r_sup["layout"].split_manifest_path.read_text(encoding="utf-8")
                )
                sup_hashes.add(saved_manifest["digests"]["sup_ids_sha256"])

            # Verify all 6 methods used the exact same supervised sample list
            self.assertEqual(len(sup_hashes), 1)

        info = verify_readonly_boundaries(check_git=True)
        self.assertTrue(info["git_readonly_clean"])


if __name__ == "__main__":
    unittest.main()
