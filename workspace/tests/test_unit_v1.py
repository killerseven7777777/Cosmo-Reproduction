"""Comprehensive unit tests for Cosmo V1 paper-aligned controlled implementation (Step 13)."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import inspect
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v1.checkpoint import (
    CheckpointIdentityError,
    extract_clean_state_dict,
    save_pure_checkpoint,
    save_stage1_checkpoint_bundle,
    verify_and_load_stage1_checkpoint,
)
from v1.config import (
    CANONICAL_METHODS,
    VALID_SPLIT_IDS,
    ExperimentConfig,
    prepare_run_directory,
)
from v1.contrastive import (
    ContrastiveFusionLoss,
    FusionWeightSampler,
    TailSafeBatchSampler,
    build_cmc_two_views,
    build_paired_dataloader,
)
from v1.data import (
    ClassLabelMapper,
    DataIsolationError,
    UTDPairedDataset,
    build_split_manifest,
    load_leave_two_out_splits,
    load_utd_catalog,
    validate_split_manifest,
)
from v1.evaluation import (
    CheckpointSelectionTracker,
    EvaluationBundle,
    aggregate_multi_trial_summaries,
    compute_classification_metrics,
    select_best_epoch_from_validation,
)
from v1.models import (
    DualModalEncoder,
    FusionAugmentationModule,
    IndependentModalityAttention,
    JointMLPAttentionV0,
    PretrainContrastiveModel,
    PureMLPClassifier,
    QualityGuidedFusionClassifier,
    apply_quality_guidance_eq7,
    build_stage1_model,
    build_supervised_model,
    weighted_concat_eq9,
)
from v1.normalization import (
    PUBLISHED_IMU_MEAN,
    PUBLISHED_IMU_STD,
    PUBLISHED_SKELETON_MEAN,
    PUBLISHED_SKELETON_STD,
    NormalizationStats,
    fit_normalization_from_arrays,
)
from v1.provenance import verify_readonly_boundaries
from v1.qom import compute_hopkins_statistic, estimate_modality_quality_from_matrices
from v1.training import (
    build_supervised_optimizers,
    module_state_sha256,
    resolve_supervised_phase,
    run_supervised_epoch,
    safe_topk_accuracy,
)


class TestConfigAndGuards(unittest.TestCase):
    def test_v1_defaults_match_approved_paper_baseline(self) -> None:
        c_pre = ExperimentConfig(method="Cosmo", stage="pretrain")
        self.assertEqual(c_pre.method, "cosmo")
        self.assertEqual(c_pre.pretrain_batch_size, 64)
        self.assertAlmostEqual(c_pre.pretrain_lr, 0.01)
        self.assertEqual(c_pre.pretrain_epochs, 300)
        self.assertAlmostEqual(c_pre.temperature, 0.07)
        self.assertEqual(c_pre.num_positive, 9)
        self.assertEqual(c_pre.weight_scheme, "uniform")
        self.assertEqual(c_pre.loss_reduction, "sum")
        self.assertEqual(c_pre.tail_strategy, "redistribute")
        self.assertEqual(c_pre.norm_mode, "train_only")

        c_sup = ExperimentConfig(method="Cosmo", stage="supervised")
        self.assertEqual(c_sup.sup_batch_size, 16)
        self.assertAlmostEqual(c_sup.sup_lr, 0.001)
        self.assertAlmostEqual(c_sup.encoder_lr, 0.001)
        self.assertEqual(c_sup.sup_epochs, 500)
        self.assertEqual(c_sup.iterative_epochs, 5)
        self.assertEqual(c_sup.sup_train_mode, "iterative")
        self.assertEqual(c_sup.guide_flag, 1)
        self.assertEqual(c_sup.qom_space, "input")
        self.assertAlmostEqual(c_sup.lamda, 0.8)
        self.assertEqual(c_sup.rnn_pos, "encoder")
        self.assertEqual(c_sup.rnn_axis, "time")

    def test_v2_extension_switches_and_unique_non_overwriting_run_ids(self) -> None:
        base_pre = ExperimentConfig(method="cosmo", stage="pretrain")
        base_sup = ExperimentConfig(method="cosmo", stage="supervised", stage1_ckpt_path="runs/a.pth")

        configs = [
            base_pre,
            base_pre.with_overrides(weight_scheme="fixed"),  # V2-W
            base_pre.with_overrides(weight_scheme="jitter"),  # V2-W
            base_pre.with_overrides(weight_scheme="uniform_per_sample"),  # V2-W-Gran
            base_pre.with_overrides(loss_reduction="mean"),  # V2-Loss
            base_pre.with_overrides(tail_strategy="drop_last"),  # V2-Tail
            base_sup,
            base_sup.with_overrides(qom_space="feature"),  # V2-QoM
            base_sup.with_overrides(qom_space="fixed_v0"),  # V2-QoM
            base_sup.with_overrides(lamda=0.5),  # V2-Lam
            base_sup.with_overrides(rnn_axis="channel"),  # V2-RNN-Axis
            base_sup.with_overrides(rnn_pos="classifier", rnn_axis="channel"),  # V2-RNN-Pos
            base_sup.with_overrides(norm_mode="published"),  # V2-Norm
            base_sup.with_overrides(protocol="loose"),  # V2-Rep
            base_sup.with_overrides(lr_schedule="step", encoder_lr=1e-4),  # V2-Budget
            base_sup.with_overrides(
                rnn_pos="classifier", rnn_axis="channel", attn_type="joint_mlp_v0"
            ),  # V2-BaseArch
            base_sup.with_overrides(split_id="s1_s2"),  # V2-Split28
        ]
        run_ids = [c.run_id() for c in configs]
        self.assertEqual(len(run_ids), len(set(run_ids)))

        with tempfile.TemporaryDirectory() as td:
            prepare_run_directory(base_pre, output_root=Path(td), enforce_workspace_boundary=False)
            with self.assertRaises(FileExistsError):
                prepare_run_directory(base_pre, output_root=Path(td), enforce_workspace_boundary=False)

    def test_rejected_invalid_and_legacy_flags(self) -> None:
        bad_cases = [
            dict(dataset="USC-HAR"),  # T11
            dict(dataset="ours"),  # T11
            dict(method="ConFusion"),  # T12
            dict(label_rate=25),  # C06
            dict(warm=True),  # T10
            dict(syncBN=True),  # C07
            dict(method="cmc", stage="pretrain", num_positive=9),  # C05
            dict(method="cosmo", stage="pretrain", num_positive=1),  # C04
            dict(method="cosmo", stage="pretrain", weight_range=(-0.1, 0.9)),  # C04
            dict(method="cosmo", iterative_epochs=-1),  # T04
            dict(method="cosmo", rnn_pos="classifier", rnn_axis="time"),  # D03/D05
            dict(method="cosmo", stage1_ckpt_path="./save/Cosmo_prefix_label_"),  # R10
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ExperimentConfig(**kwargs)


class TestDataIsolationAndNormalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_utd_catalog()
        cls.splits = load_leave_two_out_splits()

    def test_record_mutual_exclusion_cross_subject_and_shared_manifests(self) -> None:
        manifests = [
            build_split_manifest(
                ExperimentConfig(method=m, stage="supervised", trial_id=0, seed=2026),
                catalog=self.catalog,
                splits=self.splits,
            )
            for m in CANONICAL_METHODS
        ]
        m0 = manifests[0]
        self.assertEqual(len(m0.sup_train_ids), 27)
        self.assertEqual(len(m0.unlabel_pretrain_ids), 513)
        self.assertEqual(len(m0.val_ids), 27)
        self.assertEqual(len(m0.idle_train_ids), 79)
        self.assertEqual(len(m0.test_ids), 215)
        self.assertEqual(len(m0.train_only_norm_fit_ids), 619)

        # All 6 methods share identical supervised & unlabeled sample ID lists
        for m in manifests[1:]:
            self.assertEqual(m.sup_train_ids, m0.sup_train_ids)
            self.assertEqual(m.unlabel_pretrain_ids, m0.unlabel_pretrain_ids)
            self.assertEqual(m.val_ids, m0.val_ids)
            self.assertEqual(m.test_ids, m0.test_ids)

        # Verify all 28 splits pass mutual exclusion and subject isolation
        for sid in VALID_SPLIT_IDS:
            ms = build_split_manifest(
                ExperimentConfig(method="cosmo", split_id=sid),
                catalog=self.catalog,
                splits=self.splits,
            )
            self.assertTrue(set(ms.train_subjects).isdisjoint(ms.test_subjects))

        # Tampered record overlap must fail
        leaked_rec = replace(m0, val_ids=(m0.sup_train_ids[0],) + m0.val_ids[1:])
        with self.assertRaises(DataIsolationError):
            validate_split_manifest(leaked_rec, self.catalog)

        # Tampered subject overlap must fail
        leaked_subj = replace(m0, val_ids=(m0.test_ids[0],) + m0.val_ids[1:])
        with self.assertRaises(DataIsolationError):
            validate_split_manifest(leaked_subj, self.catalog, check_quotas=False)

    def test_normalization_fit_id_traceability_and_no_val_or_test_leak(self) -> None:
        rng = np.random.RandomState(7)
        imu = rng.randn(10, 120, 6)
        skel = rng.randn(10, 40, 20, 3)
        fit_ids = [f"a1_s1_t{i}" for i in range(1, 11)]
        val_ids = ["a1_s2_t1"]
        test_ids = ["a1_s7_t1"]

        stats = fit_normalization_from_arrays(
            imu=imu,
            skeleton=skel,
            fit_record_ids=fit_ids,
            split_id="s7_s8",
            forbidden_ids=val_ids + test_ids,
        )
        self.assertEqual(stats.norm_mode, "train_only")
        self.assertFalse(stats.contains_val_or_test_features)
        self.assertEqual(tuple(stats.fit_record_ids), tuple(fit_ids))
        self.assertTrue(set(stats.fit_record_ids).isdisjoint(val_ids))
        self.assertTrue(set(stats.fit_record_ids).isdisjoint(test_ids))

        # Contaminating fit_record_ids with a val or test ID raises DataIsolationError
        with self.assertRaises(DataIsolationError):
            fit_normalization_from_arrays(
                imu=imu,
                skeleton=skel,
                fit_record_ids=fit_ids[:-1] + [test_ids[0]],
                split_id="s7_s8",
                forbidden_ids=val_ids + test_ids,
            )

    def test_class_subset_bijection_and_safe_topk(self) -> None:
        mapper = ClassLabelMapper((2, 11, 26))
        self.assertEqual(mapper.num_classes, 3)
        self.assertEqual([mapper.action_to_index(a) for a in (2, 11, 26)], [0, 1, 2])
        self.assertEqual([mapper.index_to_action(i) for i in (0, 1, 2)], [2, 11, 26])

        logits = torch.tensor([[4.0, 1.0, 0.0], [0.0, 1.0, 3.0]])
        targets = torch.tensor([0, 1])
        top1, top5 = safe_topk_accuracy(logits, targets, topk=(1, 5))
        self.assertAlmostEqual(top1, 0.5)
        self.assertAlmostEqual(top5, 1.0)


class TestEncodersProjectionsAndWeights(unittest.TestCase):
    def test_encoder_output_shapes_and_physical_time_causality(self) -> None:
        torch.manual_seed(101)
        x_imu = torch.randn(3, 1, 120, 6)
        x_skel = torch.randn(3, 1, 40, 20, 3)

        # V1 G2: physical time axis
        enc_g2 = DualModalEncoder(rnn_pos="encoder", rnn_axis="time").eval()
        z1, z2 = enc_g2(x_imu, x_skel)
        self.assertEqual(tuple(z1.shape), (3, 14160))
        self.assertEqual(tuple(z2.shape), (3, 2880))

        # Perturbing final IMU time step t=119 affects ONLY final GRU step 117
        x_imu_p = x_imu.clone()
        x_imu_p[:, :, 119, :] += 10.0
        s0 = enc_g2.imu_encoder.forward_sequence(x_imu)
        s1 = enc_g2.imu_encoder.forward_sequence(x_imu_p)
        self.assertTrue(torch.equal(s0[:, :117, :], s1[:, :117, :]))
        self.assertFalse(torch.equal(s0[:, 117, :], s1[:, 117, :]))

        # V2 G1: 16 conv channel axis
        enc_g1 = DualModalEncoder(rnn_pos="encoder", rnn_axis="channel").eval()
        z1_g1, z2_g1 = enc_g1(x_imu, x_skel)
        self.assertEqual(tuple(z1_g1.shape), (3, 1920))
        self.assertEqual(tuple(z2_g1.shape), (3, 1920))

        # V2 G0: CNN-only encoder
        enc_g0 = DualModalEncoder(rnn_pos="classifier", rnn_axis="channel").eval()
        self.assertFalse(any(isinstance(m, nn.RNNBase) for m in enc_g0.modules()))
        z1_g0, z2_g0 = enc_g0(x_imu, x_skel)
        self.assertEqual(tuple(z1_g0.shape), (3, 7552))
        self.assertEqual(tuple(z2_g0.shape), (3, 2688))

        # V1 PureMLPClassifier contains zero RNN layers
        clf = PureMLPClassifier(in_dim=14160 + 2880, num_classes=27)
        self.assertFalse(any(isinstance(m, nn.RNNBase) for m in clf.modules()))

    def test_projection_128d_l2_norm_and_weight_granularity(self) -> None:
        torch.manual_seed(202)
        x_imu = torch.randn(4, 1, 120, 6)
        x_skel = torch.randn(4, 1, 40, 20, 3)

        pre_model = PretrainContrastiveModel(rnn_pos="encoder", rnn_axis="time")
        r1, r2 = pre_model(x_imu, x_skel)
        self.assertEqual(tuple(r1.shape), (4, 128))
        self.assertEqual(tuple(r2.shape), (4, 128))
        self.assertTrue(torch.allclose(r1.norm(dim=1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.allclose(r2.norm(dim=1), torch.ones(4), atol=1e-5))

        fuser = FusionAugmentationModule(num_positive=9, weight_range=(0.1, 0.9))

        for scheme in ("uniform", "fixed", "jitter"):
            sampler = FusionWeightSampler(scheme=scheme, num_positive=9, weight_seed=55)
            w_batch = sampler.sample(batch_size=4)
            self.assertEqual(tuple(w_batch.shape), (9,))
            self.assertGreaterEqual(float(w_batch.min()), 0.1 - 1e-6)
            self.assertLessEqual(float(w_batch.max()), 0.9 + 1e-6)
            self.assertTrue(torch.allclose(w_batch + (1.0 - w_batch), torch.ones(9), atol=1e-6))
            views = fuser(r1, r2, w_batch)
            self.assertEqual(tuple(views.shape), (4, 9, 128))
            self.assertTrue(torch.allclose(views.norm(dim=-1), torch.ones(4, 9), atol=1e-5))

        # Per-sample granularity (V2-W-Gran)
        per_sample_sampler = FusionWeightSampler(
            scheme="uniform_per_sample", num_positive=9, weight_seed=55
        )
        w_sample = per_sample_sampler.sample(batch_size=4)
        self.assertEqual(tuple(w_sample.shape), (4, 9))
        self.assertFalse(torch.allclose(w_sample[0], w_sample[1]))
        views_sample = fuser(r1, r2, w_sample)
        self.assertEqual(tuple(views_sample.shape), (4, 9, 128))
        self.assertTrue(torch.allclose(views_sample.norm(dim=-1), torch.ones(4, 9), atol=1e-5))

        # CMC strictly fixed to 2 views without Cosmo 9-view fusion
        v_cmc = build_cmc_two_views(r1, r2, num_positive=2)
        self.assertEqual(tuple(v_cmc.shape), (4, 2, 128))
        with self.assertRaises(ValueError):
            build_cmc_two_views(r1, r2, num_positive=9)


class TestContrastiveLossAndTailBatch(unittest.TestCase):
    def test_tail_batch_scheme_c_vs_drop_last(self) -> None:
        s_513 = TailSafeBatchSampler(
            dataset_size=513, batch_size=64, training=True, tail_strategy="redistribute", shuffle_seed=19
        )
        batches_513 = list(s_513)
        self.assertEqual([len(b) for b in batches_513], [64] * 7 + [33, 32])
        self.assertEqual(len({idx for b in batches_513 for idx in b}), 513)

        s_drop = TailSafeBatchSampler(
            dataset_size=513, batch_size=64, training=True, tail_strategy="drop_last", shuffle_seed=19
        )
        batches_drop = list(s_drop)
        self.assertEqual([len(b) for b in batches_drop], [64] * 8)

    def test_eq4_contrastive_loss_sum_vs_mean_and_reference(self) -> None:
        loss_sum = ContrastiveFusionLoss(temperature=0.07, reduction="sum")
        loss_mean = ContrastiveFusionLoss(temperature=0.07, reduction="mean")
        self.assertAlmostEqual(loss_sum.temperature, 0.07)

        def independent_eq4_sum(features: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
            n_b, n_p, dim = features.shape
            flat = F.normalize(features.reshape(n_b * n_p, dim), p=2, dim=1)
            sim = (flat @ flat.T) / tau
            acc = torch.zeros((), dtype=features.dtype)
            for i in range(n_b):
                group = [i * n_p + p for p in range(n_p)]
                for s in group:
                    denom_idx = [a for a in range(n_b * n_p) if a != s]  # S \ {s}: PN - 1 terms
                    log_denom = torch.logsumexp(sim[s, denom_idx], dim=0)
                    pos_idx = [p for p in group if p != s]
                    acc = acc - (sim[s, pos_idx] - log_denom).mean()
            return acc

        torch.manual_seed(303)
        for bsz in (64, 33, 32):
            anchors = bsz * 9
            base = F.normalize(torch.randn(bsz, 9, 128, dtype=torch.float64), p=2, dim=-1)
            f_sum = base.clone().requires_grad_(True)
            f_mean = base.clone().requires_grad_(True)

            val_sum = loss_sum(f_sum)
            val_mean = loss_mean(f_mean)
            val_ref = independent_eq4_sum(base, tau=0.07)

            self.assertLess(abs(float(val_sum.item() - val_ref.item())), 1e-10)
            self.assertLess(abs(float(val_sum.item() - anchors * val_mean.item())), 1e-10)

            val_sum.backward()
            val_mean.backward()
            assert f_sum.grad is not None and f_mean.grad is not None
            self.assertTrue(
                torch.allclose(f_sum.grad, anchors * f_mean.grad, atol=1e-10, rtol=1e-10)
            )


class TestAttentionQoMAndConcatenation(unittest.TestCase):
    def test_attention_additive_separability_d04(self) -> None:
        torch.manual_seed(404)
        attn_ind = IndependentModalityAttention(imu_dim=256, skeleton_dim=128, hidden_dim=64).double().eval()
        z1 = torch.randn(2, 256, dtype=torch.float64)
        z2 = torch.randn(2, 128, dtype=torch.float64)

        log_odds = np.zeros((2, 2), dtype=np.float64)
        for i in (0, 1):
            for j in (0, 1):
                beta, scores = attn_ind(z1[i : i + 1], z2[j : j + 1])
                lo = float(torch.log(beta[0, 1] / beta[0, 0]).item())
                self.assertLess(abs(lo - float((scores[0, 1] - scores[0, 0]).item())), 1e-12)
                log_odds[i, j] = lo
        mixed_diff = abs(log_odds[0, 0] - log_odds[0, 1] - log_odds[1, 0] + log_odds[1, 1])
        self.assertLess(mixed_diff, 1e-12)

        # V0 joint MLP is NOT additively separable
        attn_v0 = JointMLPAttentionV0(imu_dim=256, skeleton_dim=128).double().eval()
        v0_scores = np.zeros((2, 2), dtype=np.float64)
        for i in (0, 1):
            for j in (0, 1):
                _, sc = attn_v0(z1[i : i + 1], z2[j : j + 1])
                v0_scores[i, j] = float((sc[0, 1] - sc[0, 0]).item())
        v0_mixed = abs(v0_scores[0, 0] - v0_scores[0, 1] - v0_scores[1, 0] + v0_scores[1, 1])
        self.assertGreater(v0_mixed, 1e-8)

    def test_qom_formula_eq7_l1_renorm_and_eq9_weighted_concat(self) -> None:
        rng = np.random.RandomState(505)
        x_noise = rng.uniform(-1.0, 1.0, size=(24, 32))
        x_clustered = np.vstack([rng.randn(8, 32) * 0.1 + c * 8.0 for c in range(3)])
        h_noise, _ = compute_hopkins_statistic(x_noise, num_repeats=20, seed=1)
        h_clust, _ = compute_hopkins_statistic(x_clustered, num_repeats=20, seed=1)
        self.assertGreater(h_clust, h_noise)

        rids = [f"u_{i}" for i in range(24)]
        report = estimate_modality_quality_from_matrices(
            x_imu_flat=x_noise,
            x_skel_flat=x_clustered,
            unlabel_record_ids=rids,
            forbidden_record_ids=["test_1"],
            qom_space="input",
            num_classes=4,
            seed=11,
            k_max=8,
            kmeans_n_init=3,
        )
        self.assertAlmostEqual(sum(report.beta_qom), 1.0, places=12)

        beta_attn = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float32)
        beta_final, _ = apply_quality_guidance_eq7(
            beta_attn, guide_flag=1, lamda=0.8, beta_qom=report.beta_qom
        )
        self.assertTrue(torch.allclose(beta_final.sum(dim=1), torch.ones(2), atol=1e-6))

        z1 = torch.randn(2, 64)
        z2 = torch.randn(2, 32)
        fused = weighted_concat_eq9(z1, z2, beta_final)
        self.assertEqual(tuple(fused.shape), (2, 96))
        self.assertTrue(torch.equal(fused[:, :64], beta_final[:, 0:1] * z1))
        self.assertTrue(torch.equal(fused[:, 64:], beta_final[:, 1:2] * z2))


class TestAlternatingFreezeCheckpointAndSelection(unittest.TestCase):
    def test_t_iter_boundaries_freeze_invariance_and_zero_routing(self) -> None:
        # T_iter=5 exact 5-epoch blocks
        phases = [resolve_supervised_phase(ep, "iterative", 5) for ep in range(1, 21)]
        self.assertEqual(
            phases,
            ["encoder"] * 5 + ["classifier"] * 5 + ["encoder"] * 5 + ["classifier"] * 5,
        )
        # T_iter=0 routes directly to joint finetune without modulo
        self.assertEqual(resolve_supervised_phase(1, "iterative", 0), "joint")
        self.assertEqual(resolve_supervised_phase(5, "finetune", 5), "joint")

        class MiniTwoPartModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Flatten(), nn.Linear(120 * 6, 16), nn.BatchNorm1d(16), nn.ReLU()
                )
                self.classifier = nn.Sequential(
                    nn.Linear(16, 12), nn.BatchNorm1d(12), nn.ReLU(), nn.Linear(12, 3)
                )

            def forward(self, x1: torch.Tensor, x2: torch.Tensor):
                return self.classifier(self.encoder(x1)), {}

        rng = np.random.RandomState(606)
        ds = UTDPairedDataset(
            rng.randn(6, 120, 6),
            rng.randn(6, 40, 20, 3),
            [0, 1, 2, 0, 1, 2],
            [f"s_{i}" for i in range(6)],
        )
        loader, sampler = build_paired_dataloader(ds, batch_size=3, training=True, shuffle_seed=9)

        torch.manual_seed(77)
        m_iter = MiniTwoPartModel()
        m_zero = copy.deepcopy(m_iter)
        m_fine = copy.deepcopy(m_iter)
        crit = nn.CrossEntropyLoss()

        cfg_iter = ExperimentConfig(
            method="cosmo", stage="supervised", iterative_epochs=5, selected_classes=(1, 2, 3)
        )
        opts_iter = build_supervised_optimizers(m_iter.encoder, m_iter.classifier, cfg_iter)

        enc_sha_0 = module_state_sha256(m_iter.encoder)
        clf_sha_0 = module_state_sha256(m_iter.classifier)
        for ep in range(1, 6):
            run_supervised_epoch(m_iter, loader, sampler, crit, opts_iter, cfg_iter, ep, torch.device("cpu"))
        self.assertEqual(module_state_sha256(m_iter.classifier), clf_sha_0)
        enc_sha_5 = module_state_sha256(m_iter.encoder)
        self.assertNotEqual(enc_sha_5, enc_sha_0)

        for ep in range(6, 11):
            run_supervised_epoch(m_iter, loader, sampler, crit, opts_iter, cfg_iter, ep, torch.device("cpu"))
        self.assertEqual(module_state_sha256(m_iter.encoder), enc_sha_5)
        self.assertNotEqual(module_state_sha256(m_iter.classifier), clf_sha_0)

        # T_iter=0 and finetune update both sides simultaneously and match bitwise
        cfg_z = ExperimentConfig(
            method="cosmo", stage="supervised", iterative_epochs=0, selected_classes=(1, 2, 3)
        )
        cfg_f = ExperimentConfig(
            method="cosmo", stage="supervised", sup_train_mode="finetune", selected_classes=(1, 2, 3)
        )
        run_supervised_epoch(
            m_zero, loader, sampler, crit,
            build_supervised_optimizers(m_zero.encoder, m_zero.classifier, cfg_z),
            cfg_z, 1, torch.device("cpu"),
        )
        run_supervised_epoch(
            m_fine, loader, sampler, crit,
            build_supervised_optimizers(m_fine.encoder, m_fine.classifier, cfg_f),
            cfg_f, 1, torch.device("cpu"),
        )
        self.assertEqual(module_state_sha256(m_zero), module_state_sha256(m_fine))
        self.assertNotEqual(module_state_sha256(m_zero.encoder), enc_sha_0)
        self.assertNotEqual(module_state_sha256(m_zero.classifier), clf_sha_0)

    def test_checkpoint_identity_and_cmc_cosmo_cross_load_rejection(self) -> None:
        cat = load_utd_catalog()
        cfg_cmc_s1 = ExperimentConfig(method="cmc", stage="pretrain", seed=2026, trial_id=0)
        manifest = build_split_manifest(cfg_cmc_s1, catalog=cat)
        norm = NormalizationStats(
            norm_mode="train_only",
            scope="train_subjects_excluding_val_and_test",
            contains_val_or_test_features=False,
            split_id="s7_s8",
            imu_mean=PUBLISHED_IMU_MEAN,
            imu_std=PUBLISHED_IMU_STD,
            skeleton_mean=PUBLISHED_SKELETON_MEAN,
            skeleton_std=PUBLISHED_SKELETON_STD,
            fit_record_ids=manifest.train_only_norm_fit_ids,
        )

        # CMC and Cosmo share identical DualModalEncoder tensor shapes (C08 regression test!)
        cmc_s1_model = build_stage1_model(cfg_cmc_s1)
        cosmo_s2_model = build_supervised_model(
            ExperimentConfig(method="cosmo", stage="supervised", seed=2026, trial_id=0),
            beta_qom=(0.4, 0.6),
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            with self.assertRaises(TypeError):
                save_pure_checkpoint(td_path / "ns.pth", {"opt": argparse.Namespace(x=1)})

            cmc_ckpt = td_path / "cmc_stage1.pth"
            save_stage1_checkpoint_bundle(
                ckpt_path=cmc_ckpt,
                encoder=nn.DataParallel(cmc_s1_model.encoder),
                projection_heads=cmc_s1_model.projection_heads,
                config=cfg_cmc_s1,
                split_manifest=manifest,
                norm_stats=norm,
                epochs_completed=1,
            )

            # Positive: CMC Stage 2 loads CMC Stage 1
            cmc_s2_cfg = ExperimentConfig(
                method="cmc", stage="supervised", seed=2026, trial_id=0, stage1_ckpt_path=str(cmc_ckpt)
            )
            cmc_s2_model = build_supervised_model(cmc_s2_cfg)
            verify_and_load_stage1_checkpoint(
                str(cmc_ckpt), cmc_s2_model.encoder, cmc_s2_cfg, manifest, norm
            )

            # Negative C08: Cosmo Stage 2 MUST reject CMC Stage 1 checkpoint despite identical state_dict keys!
            cosmo_s2_cfg = ExperimentConfig(
                method="cosmo", stage="supervised", seed=2026, trial_id=0, stage1_ckpt_path=str(cmc_ckpt)
            )
            with self.assertRaises(CheckpointIdentityError):
                verify_and_load_stage1_checkpoint(
                    str(cmc_ckpt), cosmo_s2_model.encoder, cosmo_s2_cfg, manifest, norm
                )

            # Negative C08: tampering with .pth file bytes invalidates SHA-256
            save_pure_checkpoint(
                cmc_ckpt,
                {
                    "format": "cosmo_v1_pure_state_dict",
                    "stage": "pretrain",
                    "method": "cmc",
                    "epoch": 1,
                    "encoder": extract_clean_state_dict(cosmo_s2_model.encoder),
                },
            )
            with self.assertRaises(CheckpointIdentityError):
                verify_and_load_stage1_checkpoint(
                    str(cmc_ckpt), cmc_s2_model.encoder, cmc_s2_cfg, manifest, norm
                )

    def test_validation_checkpoint_selection_never_reads_test_set(self) -> None:
        sig = inspect.signature(select_best_epoch_from_validation)
        self.assertEqual(list(sig.parameters.keys()), ["val_top1_history"])

        # Ties pick earliest epoch
        best_ep, best_val = select_best_epoch_from_validation([0.30, 0.75, 0.60, 0.75, 0.70])
        self.assertEqual(best_ep, 2)
        self.assertAlmostEqual(best_val, 0.75)

        def dummy_bundle(ep: int, acc_num: int, total: int, split_name: str) -> EvaluationBundle:
            yt = [0] * total
            yp = [0] * acc_num + [1] * (total - acc_num)
            m = compute_classification_metrics(yt, yp, num_classes=2)
            return EvaluationBundle(
                epoch=ep, split_name=split_name, loss=0.5, metrics=m, sample_predictions=[], attention_summary={}
            )

        # Two trackers with identical validation curves [2/5, 4/5, 3/5, 4/5] but opposite test curves
        t_high_early = CheckpointSelectionTracker()
        t_high_late = CheckpointSelectionTracker()
        val_hits = [2, 4, 3, 4]
        test_hits_a = [5, 1, 2, 0]
        test_hits_b = [0, 2, 1, 5]
        for ep in range(1, 5):
            vb = dummy_bundle(ep, val_hits[ep - 1], 5, "val")
            t_high_early.update(ep, vb, dummy_bundle(ep, test_hits_a[ep - 1], 5, "test"))
            t_high_late.update(ep, vb, dummy_bundle(ep, test_hits_b[ep - 1], 5, "test"))

        self.assertEqual(t_high_early.best_val_epoch, 2)
        self.assertEqual(t_high_late.best_val_epoch, 2)
        self.assertEqual(t_high_early.diag_peak_epoch, 1)
        self.assertEqual(t_high_late.diag_peak_epoch, 4)

        # 5-trial aggregation takes arithmetic mean & std of all 5 runs without cherry-picking
        summaries = [
            {
                "primary_val_selected_C": {"selected_epoch": ep, "top1_acc": v, "macro_f1": v, "equal_class_recall": v},
                "last_epoch_B_result": {"selected_epoch": 500, "top1_acc": v, "macro_f1": v, "equal_class_recall": v},
                "diagnostic_test_peak_A": {"selected_epoch": ep, "top1_acc": v, "macro_f1": v, "equal_class_recall": v},
            }
            for ep, v in [(10, 0.40), (25, 0.50), (15, 0.60), (40, 0.70), (35, 0.80)]
        ]
        agg = aggregate_multi_trial_summaries(summaries)
        self.assertEqual(agg["num_trials"], 5)
        self.assertAlmostEqual(agg["primary_val_selected_C"]["top1_acc"]["mean"], 0.60)

    def test_v0_readonly_boundaries_intact(self) -> None:
        info = verify_readonly_boundaries(check_git=True)
        self.assertEqual(info["checked_v0_files"], 22)
        self.assertTrue(info["git_readonly_clean"])


if __name__ == "__main__":
    unittest.main()
