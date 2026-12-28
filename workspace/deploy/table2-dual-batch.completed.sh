# 在已登录的云端Bash中整段执行，接着跑完V1(sum)与V2-Loss(mean)各5组，共享四项监督基线。
# 自动核查trial_0 V2-Loss CMC的已知中断现场，通过后只在独立目录重跑该监督任务。
# 保持SSH窗口打开。遇到其他残缺目录或异常直接停下，保留并贴回报错，不要移动或删除。
(
    set -eu
    cd /root/sj-tmp/utd-table2-42935fb/cosmo-42935fb/workspace
    python -B -u - <<'PY'
import fcntl
import gzip
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from v1 import runner
from v1.checkpoint import (
    Stage1Manifest, extract_clean_state_dict, load_clean_state_dict, load_pure_checkpoint,
    save_pure_checkpoint, verify_and_load_stage1_checkpoint,
)
from v1.config import ExperimentConfig, build_run_layout, prepare_run_directory
from v1.contrastive import build_paired_dataloader
from v1.data import ClassLabelMapper, SplitManifest, UTDPairedDataset, load_raw_arrays_by_ids, load_utd_catalog
from v1.evaluation import evaluate_supervised_dataloader, write_confusion_csv, write_predictions_csv
from v1.models.methods import build_supervised_model
from v1.normalization import NormalizationStats
from v1.provenance import sha256_file
from v1.training import build_supervised_optimizers, resolve_supervised_phase, run_supervised_epoch


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def report(tag, **fields):
    print(tag + ':', json.dumps(fields, allow_nan=False, separators=(',', ':')), flush=True)


def load_data(ids, catalog, stats, mapper):
    imu, skel, actions = load_raw_arrays_by_ids(ids, catalog)
    return UTDPairedDataset(*stats.transform(imu, skel), [mapper.action_to_index(int(a)) for a in actions], ids)


def save_model(path, model, epoch, selection):
    return save_pure_checkpoint(path, {
        'format': 'cosmo_v1_pure_state_dict', 'stage': 'supervised',
        'selection': selection, 'epoch': epoch,
        'encoder': extract_clean_state_dict(model.encoder),
        'classifier': extract_clean_state_dict(model.classifier),
    })


def validate_only(cfg, output_root, catalog, manifest, stats, model, beta):
    layout = prepare_run_directory(cfg, output_root=output_root)
    manifest.save_json(layout.split_manifest_path)
    stats.save_json(layout.norm_stats_path)
    mapper = ClassLabelMapper(manifest.selected_actions)
    assert set(manifest.test_ids).isdisjoint(set(manifest.sup_train_ids) | set(manifest.val_ids))
    train = load_data(manifest.sup_train_ids, catalog, stats, mapper)
    val = load_data(manifest.val_ids, catalog, stats, mapper)
    loader, sampler = build_paired_dataloader(
        train, cfg.sup_batch_size, training=True, tail_strategy=cfg.tail_strategy,
        shuffle_seed=cfg.shuffle_seed, num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(val, batch_size=cfg.sup_batch_size, shuffle=False, num_workers=cfg.num_workers)
    device = torch.device(cfg.device)
    model = model.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizers = build_supervised_optimizers(model.encoder, model.classifier, cfg)
    best_path = layout.checkpoints_dir / 'best_val.pth'
    best = None
    best_sha = None
    scores = []
    train_scores = []
    nonconstant = 0

    def evaluate(model, epoch):
        return evaluate_supervised_dataloader(model=model, loader=val_loader, criterion=criterion,
                                             mapper=mapper, device=device, epoch=epoch, split_name='val', catalog=catalog)

    def pairs(bundle):
        return [(p['record_id'], p['y_pred']) for p in bundle.sample_predictions]

    with layout.metrics_jsonl_path.open('x', encoding='utf-8') as f:
        for epoch in range(1, cfg.sup_epochs + 1):
            row = run_supervised_epoch(model, loader, sampler, criterion, optimizers, cfg, epoch, device, verify_freeze_hash=True)
            assert row['frozen_side_unchanged'] and row['num_samples'] == len(train)
            expected_phase = resolve_supervised_phase(epoch, str(cfg.sup_train_mode), int(cfg.iterative_epochs or 0))
            assert row['phase'] == expected_phase, (cfg.method, epoch, row['phase'], expected_phase)
            bundle = evaluate(model, epoch)
            pred_counts = Counter(p['y_pred'] for p in bundle.sample_predictions)
            assert {p['record_id'] for p in bundle.sample_predictions} == set(manifest.val_ids)
            hits = sum(p['y_true'] == p['y_pred'] for p in bundle.sample_predictions)
            assert len(bundle.sample_predictions) == len(val) and hits == bundle.metrics['num_correct']
            nonconstant += len(pred_counts) > 1
            scores.append(hits)
            train_scores.append(row['train_top1_acc'])
            new_best = best is None or hits > best.metrics['num_correct']
            if new_best:
                best = bundle
                best_sha = save_model(best_path, model, epoch, 'best_val_C')
            if epoch == 300 and cfg.sup_epochs > 300:
                save_model(layout.checkpoints_dir / 'epoch_300.pth', model, epoch, 'snapshot_epoch_300')
            row.update(val=bundle.to_summary_dict(), confusion_matrix=bundle.confusion_matrix.tolist(),
                       sample_predictions=bundle.sample_predictions)
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            f.flush()
            if new_best or epoch % 50 == 0 or epoch == cfg.sup_epochs:
                report('MEAN_VAL_TRACE', trial=cfg.trial_id, method=cfg.method, epoch=epoch, phase=row['phase'],
                       hits=hits, predicted_classes=len(pred_counts), train_top1=row['train_top1_acc'])

    assert best is not None and best.epoch == 1 + scores.index(max(scores))
    last_sha = save_model(layout.checkpoints_dir / 'last.pth', model, cfg.sup_epochs, 'last_epoch_B')
    assert sha256_file(best_path) == best_sha
    replay = build_supervised_model(cfg, beta_qom=beta).to(device)
    payload = load_pure_checkpoint(best_path)
    assert payload['epoch'] == best.epoch
    load_clean_state_dict(replay.encoder, payload['encoder'], strict=True)
    load_clean_state_dict(replay.classifier, payload['classifier'], strict=True)
    assert pairs(evaluate(replay, best.epoch)) == pairs(best)
    result = dict(
        method=cfg.method, trial_id=cfg.trial_id, stage='supervised', protocol='V2-Loss_validation_only',
        test_evaluated=False, val_samples=len(val), epochs_completed=cfg.sup_epochs,
        best_epoch=best.epoch, best_val_hits=max(scores), last_val_hits=scores[-1],
        nonconstant_val_epochs=nonconstant, train_top1_mean_last_50=sum(train_scores[-50:])/len(train_scores[-50:]),
        replay_best_val_verified=True, run_dir=str(layout.run_dir),
        best_ckpt_sha256=best_sha, last_ckpt_sha256=last_sha,
        validation_archive_sha256=sha256_file(layout.metrics_jsonl_path),
    )
    with (layout.artifacts_dir / 'validation_summary.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=4, allow_nan=False)
    return result


METHODS = ('cosmo', 'cmc', 'imu_only', 'skeleton_only', 'deepsense', 'attnsense')
STAGED = METHODS[:2]
SOURCE = '42935fb085485a2dfc7965e7096a67943f3ee9c2'
LOCK_SHA = 'a59161f3ae3ad0bfa793d30c1927bd9d3add75405c9d0d7b69b7b4ba324e8907'


def write_once(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=4, allow_nan=False)


def epochs(path, n):
    with path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert [r['epoch'] for r in rows] == list(range(1, n + 1)), path
    return rows


def bound_inputs(layout, cfg, manifest, catalog, expected_stats=None):
    assert ExperimentConfig.from_dict(read(layout.config_json_path)) == cfg, layout.config_json_path
    assert SplitManifest.load_json(layout.split_manifest_path, catalog=catalog) == manifest, layout.split_manifest_path
    stats = NormalizationStats.load_json(layout.norm_stats_path)
    assert stats.norm_mode == 'train_only' and not stats.contains_val_or_test_features
    assert len(stats.fit_record_ids) == 619 and set(stats.fit_record_ids) == set(manifest.train_only_norm_fit_ids)
    if expected_stats is not None:
        assert stats.stats_sha256() == expected_stats.stats_sha256(), layout.norm_stats_path
    return stats


def pretrain(cfg, root, catalog, manifest, expected_stats):
    layout = build_run_layout(cfg, output_root=root)
    reused = layout.run_dir.exists()
    if not reused:
        runner.execute_experiment(cfg, output_root=root, catalog=catalog, split_manifest=manifest,
                                  norm_stats=expected_stats, echo_stdout=False)
    stats = bound_inputs(layout, cfg, manifest, catalog, expected_stats)
    rows = epochs(layout.metrics_jsonl_path, 300)
    assert all(r['batch_sizes'] == [64] * 7 + [33, 32] and r['num_unique_records'] == 513
               and r['non_finite_steps'] == 0 and math.isfinite(r['sample_weighted_loss']) for r in rows), layout.run_dir
    ckpt = layout.checkpoints_dir / 'stage1_last.pth'
    identity = Stage1Manifest.load_json(layout.stage1_manifest_path)
    summary = read(layout.summary_json_path)
    assert summary['status'] == 'completed' and summary['run_id'] == cfg.run_id()
    assert (identity.trial_id, identity.method, identity.split_seed, identity.epochs_completed) == (
        cfg.trial_id, cfg.method, manifest.split_seed, 300), layout.stage1_manifest_path
    assert identity.unlabel_ids_sha256 == manifest.unlabel_ids_sha256 and identity.norm_stats_sha256 == stats.stats_sha256()
    assert identity.ckpt_sha256 == summary['ckpt_sha256'] == sha256_file(ckpt)
    payload = load_pure_checkpoint(ckpt)
    assert (payload['stage'], payload['method'], payload['epoch']) == ('pretrain', cfg.method, 300)
    del payload
    if cfg.method == 'cosmo':
        assert layout.qom_report_path.is_file() and identity.beta_qom is not None and identity.qom_space == 'input'
    report('PRETRAIN_OK', trial=cfg.trial_id, method=cfg.method, reduction=cfg.loss_reduction, reused=reused)
    return ckpt, identity, stats


def supervised_formal(cfg, root, catalog, manifest, stats, identity):
    layout = build_run_layout(cfg, output_root=root)
    archive = layout.artifacts_dir / 'epoch_val_test.jsonl.gz'
    diag_path = layout.checkpoints_dir / 'diag_test_peak_A.pth'
    audit_path = layout.artifacts_dir / 'batch_receipt.json'
    reused = layout.run_dir.exists()
    if not reused:
        original = runner.evaluate_supervised_dataloader
        stream = None
        best_test_hits = -1
        diag_sha = None

        def observe(**kwargs):
            nonlocal stream, best_test_hits, diag_sha
            b = original(**kwargs)
            if b.split_name in ('val', 'test'):
                if stream is None:
                    stream = gzip.open(archive, 'xt', encoding='utf-8', compresslevel=1)
                row = {'summary': b.to_summary_dict(is_diagnostic_only=b.split_name == 'test'),
                       'confusion_matrix': b.confusion_matrix.tolist(), 'sample_predictions': b.sample_predictions}
                stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
                if b.split_name == 'test' and b.metrics['num_correct'] > best_test_hits:
                    best_test_hits = b.metrics['num_correct']
                    diag_sha = save_model(diag_path, kwargs['model'], b.epoch, 'diag_test_peak_A')
            return b

        try:
            with patch.object(runner, 'evaluate_supervised_dataloader', observe):
                runner.execute_experiment(cfg, output_root=root, catalog=catalog, split_manifest=manifest,
                                          norm_stats=stats, echo_stdout=False)
        finally:
            if stream is not None:
                stream.close()
        assert diag_sha == sha256_file(diag_path)
    bound_inputs(layout, cfg, manifest, catalog, stats)
    summary = read(layout.summary_json_path)
    assert summary['status'] == 'completed' and summary['run_id'] == cfg.run_id()
    if identity is not None:
        assert summary['stage1_ckpt_sha256'] == identity.ckpt_sha256
    checks = summary['checkpoints']
    assert checks['replay_best_val_verified'] and (layout.checkpoints_dir / 'epoch_300.pth').is_file()
    for tag, name in (('best_val_C', 'best_val.pth'), ('last_B', 'last.pth')):
        assert sha256_file(layout.checkpoints_dir / name) == checks[f'{tag}_sha256']
    train = epochs(layout.metrics_jsonl_path, 500)
    if cfg.method == 'cosmo':
        assert all(r['frozen_side_unchanged'] and r['phase'] == ('encoder' if (r['epoch'] - 1) // 5 % 2 == 0 else 'classifier') for r in train)
    else:
        assert all(r['phase'] == 'joint' for r in train)
    if reused:
        receipt = read(audit_path if audit_path.is_file() else layout.artifacts_dir / 'pilot_receipt.json')
        assert receipt['epoch_archive_sha256'] == sha256_file(archive)
        assert receipt['diagnostic_checkpoint_sha256'] == sha256_file(diag_path)
    else:
        ids = {'val': set(manifest.val_ids), 'test': set(manifest.test_ids)}
        scores = {'val': {}, 'test': {}}
        with gzip.open(archive, 'rt', encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                s = row['summary']
                split, e = s['split_name'], s['selected_epoch']
                preds = row['sample_predictions']
                assert e not in scores[split] and len(preds) == len(ids[split]) and {p['record_id'] for p in preds} == ids[split]
                correct = sum(p['y_true'] == p['y_pred'] for p in preds)
                assert correct == s['num_correct'] and math.isclose(correct / len(preds), s['top1_acc'], abs_tol=1e-12, rel_tol=0)
                scores[split][e] = correct
        assert all(set(series) == set(range(1, 501)) for series in scores.values())
        c = min(scores['val'], key=lambda e: (-scores['val'][e], e))
        a = min(scores['test'], key=lambda e: (-scores['test'][e], e))
        assert c == summary['selected_val_epoch_C'] and a == summary['diagnostic_test_peak_epoch_A']
        assert load_pure_checkpoint(diag_path)['epoch'] == a
        for e, key in ((c, 'primary_val_selected_C'), (500, 'last_epoch_B_result'), (a, 'diagnostic_test_peak_A')):
            assert scores['test'][e] == summary[key]['num_correct']
        write_once(audit_path, {'source_commit': SOURCE, 'seed_lock_sha256': LOCK_SHA,
                                'epoch_archive_sha256': sha256_file(archive), 'diagnostic_checkpoint_sha256': diag_sha})
    report('SUPERVISED_OK', variant='V1', trial=cfg.trial_id, method=cfg.method,
           reused=reused, c_epoch=summary['selected_val_epoch_C'])
    return summary


def mean_supervised_root(cfg, root, catalog, manifest, stats):
    original = build_run_layout(cfg, output_root=root)
    if (cfg.method, cfg.stage, cfg.trial_id, cfg.sup_train_mode, cfg.iterative_epochs) != ('cmc', 'supervised', 0, 'finetune', 0):
        return root

    retry_root = root / 'retries/cmc_t0_phase_assert'
    retry = build_run_layout(cfg, output_root=retry_root)
    original_receipt = original.artifacts_dir / 'validation_summary.json'
    assert not original.run_dir.is_symlink() and original.run_dir.resolve() == original.run_dir, original.run_dir
    if not original.run_dir.exists() or original_receipt.is_file():
        assert not retry.run_dir.exists() and not retry.run_dir.is_symlink(), ('Ambiguous CMC recovery state', retry.run_dir)
        return root

    run_dir = original.run_dir
    assert run_dir.is_dir() and run_dir.resolve() == run_dir, run_dir
    entries = sorted(run_dir.iterdir())
    checkpoints = sorted(original.checkpoints_dir.iterdir()) if original.checkpoints_dir.is_dir() and not original.checkpoints_dir.is_symlink() else None
    artifacts = sorted(original.artifacts_dir.iterdir()) if original.artifacts_dir.is_dir() and not original.artifacts_dir.is_symlink() else None
    report('CMC_INTERRUPTED_INVENTORY', run_dir=str(run_dir),
           entries=[{'name': p.name, 'kind': 'symlink' if p.is_symlink() else 'dir' if p.is_dir() else 'file' if p.is_file() else 'other',
                     'bytes': p.stat().st_size if not p.is_symlink() and p.is_file() else None} for p in entries],
           checkpoints=None if checkpoints is None else [p.name for p in checkpoints],
           artifacts=None if artifacts is None else [p.name for p in artifacts])
    expected_files = (original.config_json_path, original.split_manifest_path,
                      original.norm_stats_path, original.metrics_jsonl_path)
    assert set(entries) == {*expected_files, original.checkpoints_dir, original.artifacts_dir}, ('Unexpected CMC files', run_dir)
    assert all(p.is_file() and not p.is_symlink() for p in expected_files), run_dir
    assert checkpoints == [] and artifacts == [] and original.metrics_jsonl_path.stat().st_size == 0, ('Not the known CMC epoch-1 interruption', run_dir)
    assert read(original.config_json_path)['run_id'] == cfg.run_id(), run_dir
    bound_inputs(original, cfg, manifest, catalog, stats)
    assert retry_root.resolve() == retry_root and retry.run_dir.resolve() == retry.run_dir, retry.run_dir
    report('CMC_RETRY_PATH', original=str(run_dir), retry=str(retry.run_dir), run_id=cfg.run_id())
    return retry_root


def supervised_mean(cfg, root, catalog, manifest, stats, identity):
    root = mean_supervised_root(cfg, root, catalog, manifest, stats)
    layout = build_run_layout(cfg, output_root=root)
    reused = layout.run_dir.exists()
    path = layout.artifacts_dir / 'validation_summary.json'
    if not reused:
        model = build_supervised_model(cfg, beta_qom=(0.5, 0.5) if cfg.method == 'cosmo' else None)
        loaded, payload = verify_and_load_stage1_checkpoint(cfg.stage1_ckpt_path, model.encoder, cfg, manifest, stats)
        assert payload['epoch'] == loaded.epochs_completed == 300 and loaded.ckpt_sha256 == identity.ckpt_sha256
        del payload
        if cfg.method == 'cosmo':
            model.classifier.set_beta_qom(identity.beta_qom)
        validate_only(cfg, root, catalog, manifest, stats, model, identity.beta_qom)
    bound_inputs(layout, cfg, manifest, catalog, stats)
    s = read(path)
    assert (s['method'], s['trial_id'], s['epochs_completed']) == (cfg.method, cfg.trial_id, 500)
    assert s['replay_best_val_verified'] and not s['test_evaluated'] and (layout.checkpoints_dir / 'epoch_300.pth').is_file()
    assert sha256_file(layout.metrics_jsonl_path) == s['validation_archive_sha256']
    val = epochs(layout.metrics_jsonl_path, 500)
    hits = [r['val']['num_correct'] for r in val]
    assert s['best_epoch'] == 1 + hits.index(max(hits)) and s['best_val_hits'] == max(hits)
    for name, key in (('best_val.pth', 'best_ckpt_sha256'), ('last.pth', 'last_ckpt_sha256')):
        assert sha256_file(layout.checkpoints_dir / name) == s[key]
    report('SUPERVISED_OK', variant='V2-Loss', trial=cfg.trial_id, method=cfg.method,
           reused=reused, c_epoch=s['best_epoch'], val_hits=s['best_val_hits'])
    return (cfg, layout, s, manifest, stats, identity.beta_qom)


def evaluate_mean(job, catalog):
    cfg, layout, val, manifest, stats, beta = job
    artifact = layout.artifacts_dir / 'frozen_CB_test'
    result_path = artifact / 'test_summary.json'
    result = {'run_id': cfg.run_id(), 'method': cfg.method, 'trial_id': cfg.trial_id,
              'selection_archive_sha256': val['validation_archive_sha256'], 'selected_val_epoch_C': val['best_epoch']}
    if artifact.exists():
        saved = read(result_path)
        assert all(saved[k] == v for k, v in result.items()), result_path
        assert all(sha256_file(artifact / name) == digest for name, digest in saved['file_sha256'].items())
        return saved
    artifact.mkdir()
    mapper = ClassLabelMapper(manifest.selected_actions)
    test = load_data(manifest.test_ids, catalog, stats, mapper)
    loader = DataLoader(test, batch_size=cfg.sup_batch_size, shuffle=False, num_workers=cfg.num_workers)
    device = torch.device(cfg.device)
    model = build_supervised_model(cfg, beta_qom=beta).to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    result['file_sha256'] = {}
    for tag, epoch, name, digest, key in (
        ('C', val['best_epoch'], 'best_val.pth', val['best_ckpt_sha256'], 'primary_val_selected_C'),
        ('B', 500, 'last.pth', val['last_ckpt_sha256'], 'last_epoch_B_result'),
    ):
        path = layout.checkpoints_dir / name
        assert sha256_file(path) == digest
        ckpt = load_pure_checkpoint(path)
        assert ckpt['epoch'] == epoch
        load_clean_state_dict(model.encoder, ckpt['encoder'], strict=True)
        load_clean_state_dict(model.classifier, ckpt['classifier'], strict=True)
        bundle = evaluate_supervised_dataloader(model, loader, criterion, mapper, device, epoch, 'test', catalog)
        preds = bundle.sample_predictions
        assert len(preds) == len(test) and {p['record_id'] for p in preds} == set(manifest.test_ids)
        assert sum(p['y_true'] == p['y_pred'] for p in preds) == bundle.metrics['num_correct']
        p = artifact / f'predictions_{tag}.csv'
        c = artifact / f'confusion_{tag}.csv'
        write_predictions_csv(p, preds)
        write_confusion_csv(c, bundle.confusion_matrix, mapper)
        result['file_sha256'].update({x.name: sha256_file(x) for x in (p, c)})
        result[key] = bundle.to_summary_dict()
    write_once(result_path, result)
    report('MEAN_TEST_OK', trial=cfg.trial_id, method=cfg.method, c_epoch=val['best_epoch'])
    return result


def aggregate(table, keys):
    from statistics import mean, pstdev, stdev

    assert set(table) == {(m, t) for m in METHODS for t in range(5)}
    assert len({s['run_id'] for s in table.values()}) == 30
    result = {}
    for method in METHODS:
        runs = [table[(method, t)] for t in range(5)]
        assert all(s['method'] == method for s in runs)
        result[method] = {'n': 5, 'run_ids': [s['run_id'] for s in runs],
                          'c_epochs': [s['selected_val_epoch_C'] for s in runs]}
        for key in keys:
            result[method][key] = {}
            for metric in ('top1_acc', 'macro_f1', 'equal_class_recall'):
                values = [s[key][metric] for s in runs]
                result[method][key][metric] = dict(values=values, mean=mean(values), ddof0=pstdev(values), ddof1=stdev(values))
    return result


def batch(base):
    started = time.perf_counter()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    locked = base / 'locked_inputs'
    seed_file = locked / 'seed_lock.json'
    assert sha256_file(seed_file) == LOCK_SHA
    lock = read(seed_file)
    assert len(lock['manifests']) == len(lock['trials']) == 5
    digests = {x['path']: x['sha256'] for x in lock['manifests']}
    catalog = load_utd_catalog()
    inputs = []
    for trial in range(5):
        rel = f'trial_{trial}/split_manifest.json'
        path = locked / rel
        assert sha256_file(path) == digests[rel]
        m = SplitManifest.load_json(path, catalog=catalog)
        assert m.split_seed == lock['trials'][trial]['split_seed'] and m.protocol == 'strict' and m.split_id == 's7_s8'
        assert (len(m.sup_train_ids), len(m.unlabel_pretrain_ids), len(m.val_ids), len(m.test_ids)) == (27, 513, 27, 215)
        inputs.append((path, m))
    assert len({p[1].sup_ids_sha256 for p in inputs}) == 5
    v1_root = base / 'formal'
    # 沿用已有mean首跑的路径，以复用完成的两阶段产物。
    mean_root = base / 'diagnostics/v2_loss_mean_val_only'
    assert shutil.disk_usage(base).free >= 4 * 1024**3, 'Less than 4 GiB free; stop before launching the batch'
    report('TABLE2_BATCH_START', source_commit=SOURCE, seed_lock_sha256=LOCK_SHA,
           gpu=torch.cuda.get_device_name(0), pytorch=torch.__version__, trials=5)
    v1 = {}
    v2 = {}
    jobs = []
    for trial, (path, manifest) in enumerate(inputs):
        def config(method, stage, **extra):
            cfg = ExperimentConfig(method=method, stage=stage, seed=2026, trial_id=trial, num_trials=5,
                                   split_id='s7_s8', protocol='strict', label_rate=5, norm_mode='train_only',
                                   device='cuda', split_manifest_path=str(path), **extra)
            assert all(getattr(cfg, k) == v for k, v in lock['trials'][trial].items())
            return cfg

        stats = None
        stage1 = {}
        for method in STAGED:
            for reduction, root in (('sum', v1_root), ('mean', mean_root)):
                assert shutil.disk_usage(base).free >= 512 * 1024**2
                pre = config(method, 'pretrain', loss_reduction=reduction)
                ckpt, identity, stats = pretrain(pre, root, catalog, manifest, stats)
                stage1[(method, reduction)] = (ckpt, identity)
            if method == 'cosmo':
                assert stage1[(method, 'sum')][1].beta_qom == stage1[(method, 'mean')][1].beta_qom, ('QoM differs', trial)
        for method in METHODS:
            assert shutil.disk_usage(base).free >= 512 * 1024**2
            ckpt, identity = stage1.get((method, 'sum'), (None, None))
            cfg = config(method, 'supervised', stage1_ckpt_path=str(ckpt) if ckpt else None)
            v1[(method, trial)] = supervised_formal(cfg, v1_root, catalog, manifest, stats, identity)
            if method in STAGED:
                mean_ckpt, mean_identity = stage1[(method, 'mean')]
                mean_cfg = cfg.with_overrides(stage1_ckpt_path=str(mean_ckpt))
                jobs.append(supervised_mean(mean_cfg, mean_root, catalog, manifest, stats, mean_identity))
            else:
                v2[(method, trial)] = v1[(method, trial)]
        report('TRIAL_OK', trial=trial, supervised_unique=8, timings_seconds=round(time.perf_counter() - started, 1))

    freeze = {'source_commit': SOURCE, 'seed_lock_sha256': LOCK_SHA,
              'mean_selected': [{'run_id': cfg.run_id(), 'trial_id': cfg.trial_id, 'method': cfg.method,
                                 'best_epoch': val['best_epoch'], 'best_ckpt_sha256': val['best_ckpt_sha256'],
                                 'last_ckpt_sha256': val['last_ckpt_sha256']}
                                for cfg, _, val, _, _, _ in jobs]}
    assert {(j[0].method, j[0].trial_id) for j in jobs} == {(m, t) for m in STAGED for t in range(5)} and len(jobs) == 10
    frozen = base / 'v2_loss_selection_lock.json'
    if frozen.is_file():
        assert read(frozen) == freeze
    else:
        write_once(frozen, freeze)
    report('MEAN_SELECTION_FROZEN', runs=len(jobs), sha256=sha256_file(frozen))
    for job in jobs:
        cfg = job[0]
        v2[(cfg.method, cfg.trial_id)] = evaluate_mean(job, catalog)
    cb = ('primary_val_selected_C', 'last_epoch_B_result')
    result = dict(source_commit=SOURCE, seed_lock_sha256=LOCK_SHA,
                  V1_sum=aggregate(v1, cb + ('diagnostic_test_peak_A',)),
                  V2_Loss_mean=aggregate(v2, cb))
    result_path = base / 'table2_v1_and_v2_loss_summary.json'
    if result_path.is_file():
        assert read(result_path) == result
    else:
        write_once(result_path, result)
    for method in METHODS:
        report('TABLE2_C', method=method, n=5,
               v1=result['V1_sum'][method][cb[0]]['top1_acc'],
               v2_loss=result['V2_Loss_mean'][method][cb[0]]['top1_acc'])
    report('TABLE2_BATCH_OK', summary=str(result_path), elapsed_seconds=round(time.perf_counter() - started, 1))


def main():
    base = Path.cwd() / 'runs/table2_v1'
    with (base / '.dual_batch.lock').open('a', encoding='utf-8') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        batch(base)


if __name__ == '__main__':
    main()
PY
)
