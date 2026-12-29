"""课程第21题：12类、6名受试者的配对对照，先封存选轮再测测试集。"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader

from v1.checkpoint import verify_and_load_stage1_checkpoint
from v1.config import ExperimentConfig
from v1.contrastive import build_paired_dataloader
from v1.data import ClassLabelMapper, SplitManifest, UTD_DATA_ROOT, load_utd_catalog, validate_split_manifest
from v1.evaluation import evaluate_supervised_dataloader
from v1.missing_batch import checkpoint_load, make_dataset, predictions, read, require, save_model, verify, write, write_eval
from v1.models.methods import build_supervised_model
from v1.normalization import build_normalized_datasets, fit_normalization_stats
from v1.provenance import V1_ROOT, WORKSPACE_ROOT, sha256_file
from v1.runner import run_stage1_pretrain
from v1.training import build_supervised_optimizers, run_supervised_epoch

ACTIONS = tuple(range(1, 13))
TRAIN = ('s1', 's2', 's3', 's4')
TEST = ('s7', 's8')
METHODS = ('imu_only', 'skeleton_only', 'deepsense', 'cosmo')
TAGS = ('B', 'C')
GIB = 1024 ** 3


def course_split(cfg, catalog):
    rng = random.Random(cfg.split_seed)
    sup, unlabel, val, test = [], [], [], []
    for action in ACTIONS:
        train_ids = sorted(r.record_id for r in catalog.values() if r.action == action and r.subject in TRAIN)
        test_ids = sorted(r.record_id for r in catalog.values() if r.action == action and r.subject in TEST)
        require(len(train_ids) in (15, 16) and len(test_ids) == 8, f'COURSE_BAD_ACTION_COUNT {action}')
        rng.shuffle(train_ids)
        sup.append(train_ids[0])
        val.append(train_ids[1])
        unlabel.extend(train_ids[2:])
        test.extend(test_ids)
    manifest = SplitManifest(cfg.dataset, cfg.split_id, cfg.protocol, cfg.label_rate, cfg.split_seed,
                             ACTIONS, TRAIN, TEST, tuple(sup), tuple(unlabel), tuple(val), (), tuple(test))
    validate_split_manifest(manifest, catalog, check_quotas=False)
    actual = set(sup + unlabel + val + test)
    expected = {r.record_id for r in catalog.values() if r.action in ACTIONS and r.subject in TRAIN + TEST}
    require(actual == expected and (len(sup), len(unlabel), len(val), len(test)) == (12, 167, 12, 96), 'COURSE_BAD_PARTITIONS')
    return manifest


def loader(dataset, cfg):
    return DataLoader(dataset, batch_size=cfg.sup_batch_size, shuffle=False, num_workers=0)


def eval_on(model, dataset_loader, catalog, mapper, device, epoch, split, ids):
    bundle = evaluate_supervised_dataloader(model, dataset_loader, torch.nn.CrossEntropyLoss(),
                                            mapper, device, epoch, split, catalog)
    require([r['record_id'] for r in bundle.sample_predictions] == sorted(ids), f'COURSE_EVAL_IDS {split}')
    return bundle


def train(cfg, run, model, sup_loader, sampler, val_loader, catalog, mapper, device, manifest):
    run.mkdir(exist_ok=False)
    write(run / 'config.json', cfg.to_dict(include_code_version=False))
    optimizers = build_supervised_optimizers(model.encoder, model.classifier, cfg)
    criterion = torch.nn.CrossEntropyLoss()
    best, best_predictions = -1, None
    best_epoch, best_sha = None, None
    with (run / 'validation.jsonl').open('x', encoding='utf-8', newline='\n') as log:
        for epoch in range(1, cfg.sup_epochs + 1):
            row = run_supervised_epoch(model, sup_loader, sampler, criterion, optimizers, cfg, epoch, device)
            require(row['frozen_side_unchanged'] and row['batch_sizes'] == [12], 'COURSE_TRAIN_BUDGET')
            bundle = eval_on(model, val_loader, catalog, mapper, device, epoch, 'val', manifest.val_ids)
            hits = bundle.metrics['num_correct']
            if hits > best:
                best, best_epoch = hits, epoch
                best_predictions = predictions(bundle.sample_predictions)
                best_sha = save_model(run / 'best_val.pth', model, epoch, 'best_val_C', cfg.method)
            row['val'] = bundle.to_summary_dict()
            log.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            log.flush()
            if epoch == 1 or epoch % 50 == 0 or epoch == cfg.sup_epochs:
                print('COURSE_TRAIN_PROGRESS', cfg.trial_id, cfg.method, epoch, hits, best_epoch, flush=True)
    last_sha = save_model(run / 'last.pth', model, cfg.sup_epochs, 'last_epoch_B', cfg.method)
    checkpoint_load(model, run / 'best_val.pth', best_epoch, best_sha, 'best_val_C', cfg.method)
    replay = eval_on(model, val_loader, catalog, mapper, device, best_epoch, 'val', manifest.val_ids)
    require(predictions(replay.sample_predictions) == best_predictions, 'COURSE_VAL_REPLAY_MISMATCH')
    receipt = {'trial': cfg.trial_id, 'method': cfg.method, 'best_epoch': best_epoch,
               'best_val_hits': best, 'last_epoch': cfg.sup_epochs,
               'best_ckpt_sha256': best_sha, 'last_ckpt_sha256': last_sha,
               'validation_sha256': sha256_file(run / 'validation.jsonl'),
               'config_sha256': sha256_file(run / 'config.json')}
    write(run / 'selection.json', receipt)
    return receipt


def export_summary(out, rows):
    expected = {(t, tag, method) for t in {r['trial'] for r in rows} for tag in TAGS for method in METHODS}
    require(len(rows) == len(expected) and {(r['trial'], r['selection'], r['method']) for r in rows} == expected,
            'COURSE_EVAL_ROSTER')
    def stats(values):
        return mean(values), stdev(values) if len(values) > 1 else ''

    columns = [('top1', 'top1_acc'), ('macro_f1', 'macro_f1')]
    with (out / 'summary.csv').open('x', encoding='utf-8', newline='') as overview, \
         (out / 'per_class_f1.csv').open('x', encoding='utf-8', newline='') as detail:
        ow, dw = csv.writer(overview), csv.writer(detail)
        ow.writerow(['selection', 'method', 'trials', 'top1_mean', 'top1_sample_sd', 'macro_f1_mean', 'macro_f1_sample_sd'])
        dw.writerow(['selection', 'method', 'action', 'test_support', 'trials', 'f1_mean', 'f1_sample_sd'])
        for tag in TAGS:
            for method in METHODS:
                group = [r for r in rows if (r['selection'], r['method']) == (tag, method)]
                summary = [value for _, key in columns for value in stats([r[key] for r in group])]
                ow.writerow([tag, method, len(group), *summary])
                for i, action in enumerate(ACTIONS):
                    dw.writerow([tag, method, action, 8, len(group), *stats([r['per_class_f1'][i] for r in group])])
                print('COURSE_RESULT', tag, method, 'top1', f'{100 * summary[0]:.2f}%',
                      'macro_f1', f'{100 * summary[2]:.2f}%', flush=True)
    write(out / 'matrix_rows.json', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.output.resolve()
    require(not out.exists() and not args.output.is_symlink(), f'COURSE_OUTPUT_EXISTS {out}')
    require(args.smoke or ((WORKSPACE_ROOT / 'runs').resolve() in out.parents and args.device == 'cuda'),
            'COURSE_FULL_REQUIRES_WORKSPACE_RUNS_AND_CUDA')
    require(args.device != 'cuda' or torch.cuda.is_available(), 'COURSE_CUDA_UNAVAILABLE')
    require(shutil.disk_usage(out.parent).free >= (2 if args.smoke else 13) * GIB, 'COURSE_INSUFFICIENT_DISK')
    trials = 1 if args.smoke else 5
    pre_epochs, sup_epochs = (2, 6) if args.smoke else (300, 500)
    device = torch.device(args.device)
    catalog = load_utd_catalog()
    base = ExperimentConfig(method='cosmo', stage='pretrain', selected_classes=ACTIONS,
                            device=args.device, num_trials=trials, loss_reduction='mean',
                            pretrain_epochs=pre_epochs, sup_epochs=sup_epochs, snapshot_epochs=())
    cases = [(base.with_overrides(trial_id=t), course_split(base.with_overrides(trial_id=t), catalog)) for t in range(trials)]
    all_ids = [rid for rid, rec in catalog.items() if rec.action in ACTIONS and rec.subject in TRAIN + TEST]
    for rid in all_ids:
        rec = catalog[rid]
        require((UTD_DATA_ROOT / rec.imu_rel_path).is_file() and (UTD_DATA_ROOT / rec.skeleton_rel_path).is_file(),
                f'COURSE_MISSING_ARRAY {rid}')
    out.mkdir(exist_ok=False)
    source_paths = [*V1_ROOT.rglob('*.py'), Path(__file__).resolve()]
    source = {p.relative_to(V1_ROOT).as_posix() if p.is_relative_to(V1_ROOT) else p.name: sha256_file(p)
              for p in sorted(set(source_paths))}
    write(out / 'protocol.json', {'experiment': 'course_subset_a1_a12_s1_s4_to_s7_s8_v2_loss_mean',
                                  'smoke': args.smoke, 'trials': trials, 'methods': METHODS,
                                  'actions': ACTIONS, 'train_subjects': TRAIN, 'test_subjects': TEST,
                                  'counts': {'supervised': 12, 'validation': 12, 'unlabeled': 167, 'test': 96},
                                  'selections': {'B': 'last epoch', 'C': 'highest validation Top-1, earliest tie'},
                                  'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                                  'device': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                                  'source_sha256': source})
    print('COURSE_PREFLIGHT_OK', len(all_ids), 'TRIALS', trials, 'DISK_FREE_BYTES', shutil.disk_usage(out).free, flush=True)
    receipts = []
    mapper = ClassLabelMapper(ACTIONS)
    for pre, manifest in cases:
        require(shutil.disk_usage(out).free >= 3 * GIB if not args.smoke else True, 'COURSE_DISK_RESERVE')
        trial = out / f'trial_{pre.trial_id}'
        trial.mkdir(exist_ok=False)
        manifest.save_json(trial / 'split_manifest.json')
        stat, stage1_sets, _ = build_normalized_datasets(pre, manifest, catalog, include_supervised=False)
        require(len(stat.fit_record_ids) == 179 and not stat.contains_val_or_test_features, 'COURSE_NORM_SCOPE')
        stat.save_json(trial / 'normalization_stats.json')
        print('COURSE_PRETRAIN_START', pre.trial_id, pre_epochs, flush=True)
        stage1 = run_stage1_pretrain(pre, output_root=trial / 'pretrain', enforce_workspace_boundary=not args.smoke,
                                     catalog=catalog, split_manifest=manifest, norm_stats=stat,
                                     datasets=stage1_sets, echo_stdout=True)
        identity = stage1['stage1_manifest']
        ckpt = stage1['stage1_ckpt_path']
        write(trial / 'pretrain_receipt.json', {'checkpoint': ckpt.relative_to(out).as_posix(),
              'sha256': identity.ckpt_sha256, 'epoch': pre_epochs, 'beta_qom': identity.beta_qom})
        # 此处只构造监督训练和验证数据；目前尚未读取测试数组。
        context = argparse.Namespace(stats=stat, split=manifest)
        sup_ds = make_dataset(context, manifest.sup_train_ids, catalog)
        val_ds = make_dataset(context, manifest.val_ids, catalog)
        for method in METHODS:
            require(args.smoke or shutil.disk_usage(out).free >= 3 * GIB, 'COURSE_DISK_RESERVE')
            cfg = ExperimentConfig(method=method, stage='supervised', selected_classes=ACTIONS,
                                   seed=pre.seed, trial_id=pre.trial_id, num_trials=trials,
                                   device=args.device, loss_reduction='mean', pretrain_epochs=pre_epochs,
                                   sup_epochs=sup_epochs, snapshot_epochs=(),
                                   stage1_ckpt_path=str(ckpt) if method == 'cosmo' else None)
            beta = identity.beta_qom if method == 'cosmo' else None
            model = build_supervised_model(cfg, beta_qom=beta)
            if method == 'cosmo':
                loaded, unused = verify_and_load_stage1_checkpoint(str(ckpt), model.encoder, cfg, manifest, stat)
                require(loaded == identity and loaded.epochs_completed == pre_epochs, 'COURSE_STAGE1_ID')
                del unused
            sup_loader, sampler = build_paired_dataloader(sup_ds, cfg.sup_batch_size, training=True,
                tail_strategy=cfg.tail_strategy, shuffle_seed=cfg.shuffle_seed, num_workers=0)
            receipt = train(cfg, trial / method, model.to(device), sup_loader, sampler,
                            loader(val_ds, cfg), catalog, mapper, device, manifest)
            receipts.append(receipt)
            del model
    lock = out / 'selection_lock.json'
    write(lock, {'runs': receipts})
    lock_sha = sha256_file(lock)
    print('COURSE_SELECTION_LOCKED', len(receipts), lock_sha, flush=True)
    rows = []
    for pre, manifest in cases:
        trial = out / f'trial_{pre.trial_id}'
        stat = fit_normalization_stats(manifest, catalog, norm_mode='train_only')
        context = argparse.Namespace(stats=stat, split=manifest)
        test_loader = loader(make_dataset(context, manifest.test_ids, catalog), pre)
        require(Counter(catalog[rid].action for rid in manifest.test_ids) == {a: 8 for a in ACTIONS}, 'COURSE_TEST_SUPPORT')
        for method in METHODS:
            run = trial / method
            rec = next(r for r in receipts if (r['trial'], r['method']) == (pre.trial_id, method))
            verify(run / 'config.json', rec['config_sha256'])
            cfg = ExperimentConfig.from_dict(read(run / 'config.json'))
            beta = read(trial / 'pretrain_receipt.json')['beta_qom'] if method == 'cosmo' else None
            model = build_supervised_model(cfg, beta_qom=beta).to(device)
            for tag, name, ek, dk, selection in (
                ('B', 'last.pth', 'last_epoch', 'last_ckpt_sha256', 'last_epoch_B'),
                ('C', 'best_val.pth', 'best_epoch', 'best_ckpt_sha256', 'best_val_C'),
            ):
                epoch, digest = rec[ek], rec[dk]
                checkpoint_load(model, run / name, epoch, digest, selection, method)
                dest = out / 'test' / trial.name / tag / method
                bundle = eval_on(model, test_loader, catalog, mapper, device, epoch, 'test', manifest.test_ids)
                summary = write_eval(dest, bundle, context, method, 'full')
                rows.append({'trial': pre.trial_id, 'selection': tag, 'method': method,
                             'checkpoint_sha256': digest, 'prediction_sha256': sha256_file(dest / 'predictions.csv'), **summary})
            del model
        print('COURSE_TEST_OK', pre.trial_id, flush=True)
    export_summary(out, rows)
    write(out / 'completed.json', {'smoke': args.smoke, 'trials': trials, 'pretrainings': trials,
                                   'trainings': len(receipts), 'evaluations': len(rows),
                                   'selection_lock_sha256': lock_sha, 'seconds': time.perf_counter() - started})
    print('COURSE_BATCH_COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
