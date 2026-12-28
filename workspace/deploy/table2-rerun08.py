#!/usr/bin/env python3
"""Re-run the 15 shared supervised baselines (checkpoint part 08) on a fresh instance.

Inputs are locked split manifests and the original per-run config.json and
normalization_stats.json extracted from the verified evidence archive.
Outputs go to a brand-new root workspace/runs/table2_rerun_08_v1 and never
touch workspace/runs/table2_v1. ASCII only.
"""
from __future__ import annotations

import fcntl
import gzip
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import torch

from v1 import runner
from v1.checkpoint import extract_clean_state_dict, load_pure_checkpoint, save_pure_checkpoint
from v1.config import ExperimentConfig, build_run_layout
from v1.data import SplitManifest, load_utd_catalog
from v1.normalization import NormalizationStats
from v1.provenance import sha256_file


SOURCE_COMMIT = '42935fb085485a2dfc7965e7096a67943f3ee9c2'
SEED_LOCK_SHA256 = 'a59161f3ae3ad0bfa793d30c1927bd9d3add75405c9d0d7b69b7b4ba324e8907'
CLOUD_WORKSPACE_ROOT = '/root/sj-tmp/utd-table2-42935fb/cosmo-42935fb/workspace'
METHODS = ('imu_only', 'skeleton_only', 'deepsense')
CHECKPOINT_NAMES = ('best_val.pth', 'diag_test_peak_A.pth', 'epoch_300.pth', 'last.pth')
LOG_PATH = None


def log_line(text):
    print(text, flush=True)
    if LOG_PATH is not None:
        with Path(LOG_PATH).open('a', encoding='utf-8') as f:
            f.write(text + '\n')


def report(tag, **fields):
    log_line(tag + ' ' + json.dumps(fields, sort_keys=True, allow_nan=False, separators=(',', ':')))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_once(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=4, allow_nan=False)


def epochs(path, n):
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert [r['epoch'] for r in rows] == list(range(1, n + 1)), path
    return rows


def save_model(path, model, epoch, selection):
    return save_pure_checkpoint(path, {
        'format': 'cosmo_v1_pure_state_dict', 'stage': 'supervised',
        'selection': selection, 'epoch': epoch,
        'encoder': extract_clean_state_dict(model.encoder),
        'classifier': extract_clean_state_dict(model.classifier),
    })


def bound_inputs(layout, cfg, manifest, catalog, expected_stats):
    assert ExperimentConfig.from_dict(read_json(layout.config_json_path)) == cfg, layout.config_json_path
    assert SplitManifest.load_json(layout.split_manifest_path, catalog=catalog) == manifest, layout.split_manifest_path
    stats = NormalizationStats.load_json(layout.norm_stats_path)
    assert stats.norm_mode == 'train_only' and not stats.contains_val_or_test_features
    assert len(stats.fit_record_ids) == 619 and set(stats.fit_record_ids) == set(manifest.train_only_norm_fit_ids)
    assert stats.stats_sha256() == expected_stats.stats_sha256(), layout.norm_stats_path
    return stats


def load_jobs(workspace):
    locked = workspace / 'runs/table2_v1/locked_inputs'
    seed_path = locked / 'seed_lock.json'
    assert sha256_file(seed_path) == SEED_LOCK_SHA256, seed_path
    lock = read_json(seed_path)
    assert len(lock['manifests']) == len(lock['trials']) == 5
    digests = {x['path']: x['sha256'] for x in lock['manifests']}
    catalog = load_utd_catalog()
    manifests = {}
    for trial in range(5):
        rel = 'trial_%d/split_manifest.json' % trial
        path = locked / rel
        assert sha256_file(path) == digests[rel], path
        manifest = SplitManifest.load_json(path, catalog=catalog)
        assert manifest.split_seed == lock['trials'][trial]['split_seed'], path
        assert manifest.protocol == 'strict' and manifest.split_id == 's7_s8', path
        assert (len(manifest.sup_train_ids), len(manifest.unlabel_pretrain_ids),
                len(manifest.val_ids), len(manifest.test_ids)) == (27, 513, 27, 215), path
        assert len(manifest.train_only_norm_fit_ids) == 619, path
        manifests[trial] = (path, manifest)
    inputs_root = workspace / 'rerun08_inputs'
    by_key = {}
    for input_dir in sorted(p for p in inputs_root.iterdir() if p.is_dir()):
        cfg_raw = read_json(input_dir / 'config.json')
        cfg = ExperimentConfig.from_dict(cfg_raw)
        assert cfg.run_id() == input_dir.name, (cfg.run_id(), input_dir.name)
        assert cfg.stage == 'supervised' and cfg.method in METHODS, input_dir.name
        assert cfg.config_hash() == cfg_raw['config_hash'], input_dir.name
        assert cfg_raw['run_id'] == cfg.run_id(), input_dir.name
        key = (cfg.method, cfg.trial_id)
        assert key not in by_key, input_dir.name
        by_key[key] = (input_dir, cfg, NormalizationStats.load_json(input_dir / 'normalization_stats.json'))
    assert set(by_key) == {(m, t) for m in METHODS for t in range(5)}
    jobs = []
    for trial in range(5):
        manifest_path, manifest = manifests[trial]
        for method in METHODS:
            input_dir, cfg, stats = by_key[(method, trial)]
            expected_path = CLOUD_WORKSPACE_ROOT + '/runs/table2_v1/locked_inputs/trial_%d/split_manifest.json' % trial
            assert cfg.split_manifest_path == expected_path, (cfg.method, cfg.trial_id, cfg.split_manifest_path)
            assert cfg.stage1_ckpt_path is None and cfg.guide_flag == 0, input_dir.name
            assert stats.norm_mode == 'train_only' and not stats.contains_val_or_test_features, input_dir.name
            assert len(stats.fit_record_ids) == 619, input_dir.name
            assert set(stats.fit_record_ids) == set(manifest.train_only_norm_fit_ids), input_dir.name
            jobs.append({
                'method': method, 'trial_id': trial, 'input_dir': input_dir, 'cfg': cfg,
                'manifest': manifest, 'stats': stats,
            })
    return catalog, jobs


def verify_completed(layout, job, catalog, receipt):
    cfg, manifest, stats = job['cfg'], job['manifest'], job['stats']
    bound_inputs(layout, cfg, manifest, catalog, stats)
    summary = read_json(layout.summary_json_path)
    assert summary['status'] == 'completed' and summary['run_id'] == cfg.run_id()
    assert summary['stage1_ckpt_path'] is None and summary['stage1_ckpt_sha256'] is None
    checks = summary['checkpoints']
    assert checks['replay_best_val_verified'] and (layout.checkpoints_dir / 'epoch_300.pth').is_file()
    for tag, name in (('best_val_C', 'best_val.pth'), ('last_B', 'last.pth')):
        assert sha256_file(layout.checkpoints_dir / name) == checks[tag + '_sha256']
    assert set(p.name for p in layout.checkpoints_dir.iterdir()) == set(CHECKPOINT_NAMES)
    train = epochs(layout.metrics_jsonl_path, 500)
    assert all(r['phase'] == 'joint' for r in train)
    archive = layout.artifacts_dir / 'epoch_val_test.jsonl.gz'
    diag_path = layout.checkpoints_dir / 'diag_test_peak_A.pth'
    assert receipt['source_commit'] == SOURCE_COMMIT and receipt['seed_lock_sha256'] == SEED_LOCK_SHA256
    assert receipt['origin_run_id'] == cfg.run_id()
    assert receipt['origin_config_sha256'] == sha256_file(job['input_dir'] / 'config.json')
    assert receipt['origin_stats_sha256'] == stats.stats_sha256()
    assert receipt['epoch_archive_sha256'] == sha256_file(archive)
    assert receipt['diagnostic_checkpoint_sha256'] == sha256_file(diag_path)
    ids = {'val': set(manifest.val_ids), 'test': set(manifest.test_ids)}
    scores = {'val': {}, 'test': {}}
    with gzip.open(archive, 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            s = row['summary']
            split, e = s['split_name'], s['selected_epoch']
            preds = row['sample_predictions']
            assert e not in scores[split] and len(preds) == len(ids[split])
            assert {p['record_id'] for p in preds} == ids[split]
            correct = sum(p['y_true'] == p['y_pred'] for p in preds)
            assert correct == s['num_correct']
            assert math.isclose(correct / len(preds), s['top1_acc'], abs_tol=1e-12, rel_tol=0)
            scores[split][e] = correct
    assert all(set(series) == set(range(1, 501)) for series in scores.values())
    c = min(scores['val'], key=lambda e: (-scores['val'][e], e))
    a = min(scores['test'], key=lambda e: (-scores['test'][e], e))
    assert c == summary['selected_val_epoch_C'] and a == summary['diagnostic_test_peak_epoch_A']
    assert load_pure_checkpoint(diag_path)['epoch'] == a
    for e, key in ((c, 'primary_val_selected_C'), (500, 'last_epoch_B_result'), (a, 'diagnostic_test_peak_A')):
        assert scores['test'][e] == summary[key]['num_correct']
    weights = {}
    for name in CHECKPOINT_NAMES:
        path = layout.checkpoints_dir / name
        weights[name] = {'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
    return summary, weights


def run(workspace, out_root):
    started = time.perf_counter()
    assert str(workspace.resolve()) == CLOUD_WORKSPACE_ROOT, str(workspace.resolve())
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    free = shutil.disk_usage(out_root).free
    assert free >= 6 * 1024 ** 3, ('Less than 6 GiB free; stop before launching', free)
    catalog, jobs = load_jobs(workspace)
    report('RERUN08_START', source_commit=SOURCE_COMMIT, seed_lock_sha256=SEED_LOCK_SHA256,
           gpu=torch.cuda.get_device_name(0), pytorch=torch.__version__,
           runs=len(jobs), free_bytes=free)
    rows = []
    for job in jobs:
        cfg, manifest, stats = job['cfg'], job['manifest'], job['stats']
        assert shutil.disk_usage(out_root).free >= 512 * 1024 ** 2, 'Less than 512 MiB free; stop'
        layout = build_run_layout(cfg, output_root=out_root)
        resolved = layout.run_dir.resolve()
        assert resolved.is_relative_to(out_root.resolve()) and resolved != out_root.resolve(), layout.run_dir
        receipt_path = layout.artifacts_dir / 'batch_receipt.json'
        archive = layout.artifacts_dir / 'epoch_val_test.jsonl.gz'
        diag_path = layout.checkpoints_dir / 'diag_test_peak_A.pth'
        receipt_fields = {
            'source_commit': SOURCE_COMMIT,
            'seed_lock_sha256': SEED_LOCK_SHA256,
            'origin_run_id': cfg.run_id(),
            'origin_config_sha256': sha256_file(job['input_dir'] / 'config.json'),
            'origin_stats_sha256': stats.stats_sha256(),
        }
        if layout.run_dir.exists():
            assert receipt_path.is_file(), ('Partial run directory exists; stop and inspect', str(layout.run_dir))
            receipt = read_json(receipt_path)
            for key, value in receipt_fields.items():
                assert receipt[key] == value, (key, receipt[key], value)
            reused = True
        else:
            original = runner.evaluate_supervised_dataloader
            stream = None
            best_test_hits = -1
            diag_sha = None

            def observe(**kwargs):
                nonlocal stream, best_test_hits, diag_sha
                bundle = original(**kwargs)
                if bundle.split_name in ('val', 'test'):
                    if stream is None:
                        stream = gzip.open(archive, 'xt', encoding='utf-8', compresslevel=1)
                    row = {'summary': bundle.to_summary_dict(is_diagnostic_only=bundle.split_name == 'test'),
                           'confusion_matrix': bundle.confusion_matrix.tolist(),
                           'sample_predictions': bundle.sample_predictions}
                    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
                    if bundle.split_name == 'test' and bundle.metrics['num_correct'] > best_test_hits:
                        best_test_hits = bundle.metrics['num_correct']
                        diag_sha = save_model(diag_path, kwargs['model'], bundle.epoch, 'diag_test_peak_A')
                return bundle

            try:
                with patch.object(runner, 'evaluate_supervised_dataloader', observe):
                    runner.execute_experiment(cfg, output_root=out_root, catalog=catalog, split_manifest=manifest,
                                              norm_stats=stats, echo_stdout=False)
            finally:
                if stream is not None:
                    stream.close()
            assert diag_sha == sha256_file(diag_path)
            receipt = dict(receipt_fields)
            receipt['epoch_archive_sha256'] = sha256_file(archive)
            receipt['diagnostic_checkpoint_sha256'] = diag_sha
            write_once(receipt_path, receipt)
            reused = False
        summary, weights = verify_completed(layout, job, catalog, receipt)
        for name in CHECKPOINT_NAMES:
            rows.append({'method': cfg.method, 'trial_id': cfg.trial_id, 'run_id': cfg.run_id(),
                         'name': name, 'bytes': weights[name]['bytes'], 'sha256': weights[name]['sha256']})
        report('RERUN08_RUN_OK', method=cfg.method, trial=cfg.trial_id, reused=reused,
               c_epoch=summary['selected_val_epoch_C'], a_epoch=summary['diagnostic_test_peak_epoch_A'],
               c_top1=summary['primary_val_selected_C']['top1_acc'],
               b_top1=summary['last_epoch_B_result']['top1_acc'],
               a_top1=summary['diagnostic_test_peak_A']['top1_acc'])
    result = {'source_commit': SOURCE_COMMIT, 'seed_lock_sha256': SEED_LOCK_SHA256,
              'runs': len(jobs), 'weights': rows}
    result_path = out_root / 'rerun08_weights.json'
    if result_path.is_file():
        assert read_json(result_path) == result
    else:
        write_once(result_path, result)
    lines = ['\t'.join(('method', 'trial', 'run_id', 'checkpoint', 'bytes', 'sha256'))]
    for r in rows:
        lines.append('\t'.join((r['method'], str(r['trial_id']), r['run_id'], r['name'],
                                str(r['bytes']), r['sha256'])))
    tsv = out_root / 'rerun08_weights.tsv'
    text = '\n'.join(lines) + '\n'
    if tsv.is_file():
        assert tsv.read_text(encoding='utf-8') == text
    else:
        with tsv.open('x', encoding='utf-8', newline='\n') as f:
            f.write(text)
    report('RERUN08_ALL_OK', runs=len(jobs), weights=len(rows),
           elapsed_seconds=round(time.perf_counter() - started, 1))


def main():
    global LOG_PATH
    workspace = Path(__file__).resolve().parent
    out_root = workspace / 'runs/table2_rerun_08_v1'
    out_root.mkdir(parents=True, exist_ok=True)
    LOG_PATH = out_root / 'rerun08.log'
    try:
        with (out_root / '.rerun08.lock').open('a', encoding='utf-8') as lf:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(workspace, out_root)
    except BaseException:
        log_line('RERUN08_FAILED ' + traceback.format_exc().replace('\n', ' | '))
        raise


if __name__ == '__main__':
    main()
