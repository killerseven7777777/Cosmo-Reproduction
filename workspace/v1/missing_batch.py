"""已锁定的UTD缺模态批次：先重放原基线，再训练、封存、评估。"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import time

import torch
from torch.utils.data import DataLoader

from .checkpoint import extract_clean_state_dict, load_clean_state_dict, load_pure_checkpoint
from .checkpoint import save_pure_checkpoint, verify_and_load_stage1_checkpoint
from .config import ExperimentConfig
from .contrastive import build_paired_dataloader
from .data import ClassLabelMapper, SplitManifest, UTDPairedDataset, load_raw_arrays_by_ids, load_utd_catalog
from .evaluation import evaluate_supervised_dataloader, write_confusion_csv, write_predictions_csv
from .missing_modalities import CONDITIONS, STRATEGIES, TRAINED, ConditionModel, EarlyFusion, augmented_objective
from .models.methods import build_supervised_model
from .normalization import NormalizationStats
from .provenance import V1_ROOT, WORKSPACE_ROOT, assert_inside_workspace, get_code_version, sha256_file
from .training import build_supervised_optimizers, module_state_sha256, run_supervised_epoch

SOURCE = '42935fb085485a2dfc7965e7096a67943f3ee9c2'
SEED_LOCK_SHA = 'a59161f3ae3ad0bfa793d30c1927bd9d3add75405c9d0d7b69b7b4ba324e8907'
MEAN_ROOT = Path('diagnostics/v2_loss_mean_val_only')
SELECTIONS = {'B': ('last.pth', 'last_ckpt_sha256'), 'C': ('best_val.pth', 'best_ckpt_sha256')}
BASE_MODE = {'gated': 'baseline', 'late': 'augmented_gated'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, indent=4, allow_nan=False)
        f.write('\n')


def verify(path, digest):
    require(sha256_file(path) == digest, f'SHA256_MISMATCH {path}')


def simple_name(value):
    require(value and value not in ('.', '..') and Path(value).name == value and '/' not in value
            and '\\' not in value, f'INVALID_RUN_ID {value!r}')
    return value


@dataclass(frozen=True)
class Job:
    trial: int
    cfg: ExperimentConfig
    split: SplitManifest
    stats: NormalizationStats
    pre: Path
    sup: Path
    beta: tuple[float, float]
    selection: dict
    stage1_sha: str
    archived_prediction_hashes: dict

    def epoch(self, tag):
        return 500 if tag == 'B' else self.selection['best_epoch']


def load_jobs(root, catalog):
    lock_path = root / 'locked_inputs/seed_lock.json'
    verify(lock_path, SEED_LOCK_SHA)
    lock = read(lock_path)
    freeze_path = root / 'v2_loss_selection_lock.json'
    freeze = read(freeze_path)
    require((freeze['source_commit'], freeze['seed_lock_sha256']) == (SOURCE, SEED_LOCK_SHA), 'SELECTION_LOCK_IDENTITY')
    entries = [r for r in freeze['mean_selected'] if r['method'] == 'cosmo']
    selected = {r['trial_id']: r for r in entries}
    require(len(entries) == 5 and set(selected) == set(range(5)), 'SELECTION_LOCK_MISSING_TRIALS')
    digests = {x['path']: x['sha256'] for x in lock['manifests']}
    jobs = []
    for t in range(5):
        rel = f'trial_{t}/split_manifest.json'
        split_path = root / 'locked_inputs' / rel
        verify(split_path, digests[rel])
        split = SplitManifest.load_json(split_path, catalog=catalog)
        require((split.split_id, split.protocol, split.selected_actions) == ('s7_s8', 'strict', tuple(range(1, 28)))
                and (len(split.sup_train_ids), len(split.unlabel_pretrain_ids), len(split.val_ids),
                     len(split.idle_train_ids), len(split.test_ids)) == (27, 513, 27, 79, 215), f'SPLIT_PROTOCOL {t}')
        sel = selected[t]
        sup = root / MEAN_ROOT / 'cosmo_supervised' / simple_name(sel['run_id'])
        cfg_raw = read(sup / 'config.json')
        cfg = ExperimentConfig.from_dict(cfg_raw)
        require(cfg.run_id() == cfg_raw['run_id'] == sel['run_id'] and cfg.config_hash() == cfg_raw['config_hash'], f'SUP_CONFIG_ID {t}')
        require(all(getattr(cfg, k) == v for k, v in lock['trials'][t].items()), f'SUP_SEEDS {t}')
        require((cfg.method, cfg.stage, cfg.sup_train_mode, cfg.iterative_epochs, cfg.sup_epochs,
                 cfg.sup_batch_size, cfg.sup_lr, cfg.encoder_lr, cfg.lr_schedule, cfg.momentum,
                 cfg.weight_decay, cfg.guide_flag, cfg.lamda, cfg.qom_space, cfg.attn_type, cfg.encoder_arch_id,
                 cfg.tail_strategy, cfg.norm_mode, cfg.num_classes)
                == ('cosmo', 'supervised', 'iterative', 5, 500, 16, .001, .001, 'constant', .9, .0001,
                    1, .8, 'input', 'independent', 'G2_encoder_time_gru120x2', 'redistribute', 'train_only', 27), f'SUP_PROTOCOL {t}')
        pre = root / MEAN_ROOT / 'cosmo_pretrain' / simple_name(Path(cfg.stage1_ckpt_path).parent.parent.name)
        pre_cfg_raw = read(pre / 'config.json')
        pre_cfg = ExperimentConfig.from_dict(pre_cfg_raw)
        require(pre_cfg.run_id() == pre.name == pre_cfg_raw['run_id'] and pre_cfg.config_hash() == pre_cfg_raw['config_hash'], f'PRE_CONFIG_ID {t}')
        require((pre_cfg.method, pre_cfg.stage, pre_cfg.loss_reduction, pre_cfg.pretrain_epochs, pre_cfg.trial_id)
                == ('cosmo', 'pretrain', 'mean', 300, t), f'PRE_PROTOCOL {t}')
        require(all(getattr(pre_cfg, k) == v for k, v in lock['trials'][t].items()), f'PRE_SEEDS {t}')
        for p in (pre, sup):
            require(SplitManifest.load_json(p / 'split_manifest.json', catalog=catalog) == split, f'SPLIT_MISMATCH {p}')
        stats = NormalizationStats.load_json(sup / 'normalization_stats.json')
        require(stats == NormalizationStats.load_json(pre / 'normalization_stats.json')
                and stats.norm_mode == 'train_only' and not stats.contains_val_or_test_features
                and len(stats.fit_record_ids) == 619 and set(stats.fit_record_ids) == set(split.train_only_norm_fit_ids), f'NORM_MISMATCH {t}')
        ident = read(pre / 'checkpoints/stage1_last.manifest.json')
        qom = read(pre / 'checkpoints/qom_report.json')
        require(ident['beta_qom'] == qom['beta_qom'] and ident['qom_space'] == qom['qom_space'] == 'input'
                and ident['norm_stats_sha256'] == stats.stats_sha256() and qom['num_unlabeled'] == 513
                and qom['unlabel_ids_sha256'] == split.unlabel_ids_sha256 and not qom['is_v0_hardcoded_prior'], f'QOM_MISMATCH {t}')
        val = read(sup / 'artifacts/validation_summary.json')
        archive = sup / 'artifacts/frozen_CB_test'
        test = read(archive / 'test_summary.json')
        require((val['epochs_completed'], val['best_epoch'], val['test_evaluated']) == (500, sel['best_epoch'], False)
                and (test['run_id'], test['selected_val_epoch_C'], test['selection_archive_sha256'])
                == (sel['run_id'], sel['best_epoch'], val['validation_archive_sha256']), f'BASELINE_SELECTION_MISMATCH {t}')
        for tag, (filename, key) in SELECTIONS.items():
            require(val[key] == sel[key], f'BASELINE_LOCK_MISMATCH {t} {tag}')
            verify(sup / 'checkpoints' / filename, sel[key])
            pred_name = f'predictions_{tag}.csv'
            verify(archive / pred_name, test['file_sha256'][pred_name])
        cfg = cfg.with_overrides(split_manifest_path=str(split_path), stage1_ckpt_path=str(pre / 'checkpoints/stage1_last.pth'))
        jobs.append(Job(t, cfg, split, stats, pre, sup, tuple(ident['beta_qom']), sel, ident['ckpt_sha256'], test['file_sha256']))
    require(all(job.split.test_ids == jobs[0].split.test_ids for job in jobs), 'TEST_IDS_NOT_SHARED')
    return jobs


def make_dataset(job, ids, catalog):
    imu, skel, actions = load_raw_arrays_by_ids(ids, catalog)
    mapper = ClassLabelMapper(job.split.selected_actions)
    return UTDPairedDataset(*job.stats.transform(imu, skel), [mapper.action_to_index(int(a)) for a in actions], ids)


def stage_model(job, strategy, device):
    model = build_supervised_model(job.cfg, beta_qom=job.beta)
    if strategy == 'early':
        initial = module_state_sha256(model.classifier.mlp)
        model.classifier = EarlyFusion(model.classifier)
        require(module_state_sha256(model.classifier.mlp) == initial, 'EARLY_HEAD_INIT_CHANGED')
    return model.to(device)


def checkpoint_load(model, path, epoch, digest, selection, strategy=None):
    verify(path, digest)
    data = load_pure_checkpoint(path)
    require((data['epoch'], data['stage'], data['selection']) == (epoch, 'supervised', selection), f'CHECKPOINT_IDENTITY {path}')
    if strategy is not None:
        require(data['missing_strategy'] == strategy, f'CHECKPOINT_STRATEGY {path}')
    load_clean_state_dict(model.encoder, data['encoder'], strict=True)
    load_clean_state_dict(model.classifier, data['classifier'], strict=True)


def eval_loader(job, ids, catalog):
    return DataLoader(make_dataset(job, ids, catalog), batch_size=job.cfg.sup_batch_size,
                      shuffle=False, num_workers=job.cfg.num_workers)


def evaluate(job, model, loader, catalog, device, epoch, split):
    mapper = ClassLabelMapper(job.split.selected_actions)
    bundle = evaluate_supervised_dataloader(model, loader, torch.nn.CrossEntropyLoss(), mapper, device, epoch, split, catalog)
    expected = job.split.test_ids if split == 'test' else job.split.val_ids
    require([p['record_id'] for p in bundle.sample_predictions] == sorted(expected), f'PREDICTION_IDS {job.trial} {split}')
    return bundle


def predictions(rows):
    return [(r['record_id'], int(r['y_true']), int(r['y_pred'])) for r in rows]


def replay_baseline(job, catalog, device):
    model = stage_model(job, 'baseline', device)
    ident, payload = verify_and_load_stage1_checkpoint(job.cfg.stage1_ckpt_path, model.encoder, job.cfg, job.split, job.stats)
    require(ident.ckpt_sha256 == job.stage1_sha and payload['epoch'] == ident.epochs_completed == 300, 'PRE_CHECKPOINT_IDENTITY')
    del payload
    loader = eval_loader(job, job.split.test_ids, catalog)
    rows = {}
    for tag, (filename, key) in SELECTIONS.items():
        epoch = job.epoch(tag)
        selection = 'last_epoch_B' if tag == 'B' else 'best_val_C'
        checkpoint_load(model, job.sup / 'checkpoints' / filename, epoch, job.selection[key], selection)
        output = evaluate(job, model, loader, catalog, device, epoch, 'test')
        with (job.sup / f'artifacts/frozen_CB_test/predictions_{tag}.csv').open(encoding='utf-8', newline='') as f:
            expected = sorted(predictions(csv.DictReader(f)))
        actual = predictions(output.sample_predictions)
        n = sum(a != b for a, b in zip(actual, expected)) + abs(len(actual) - len(expected))
        require(n == 0, f'BASELINE_REPLAY_MISMATCH trial={job.trial} selection={tag} mismatched={n}/{len(expected)}')
        rows[tag] = {'epoch': epoch, 'n': len(actual), 'correct': output.metrics['num_correct']}
    print('BASELINE_REPLAY_OK', job.trial, json.dumps(rows), flush=True)
    return rows


def save_model(path, model, epoch, selection, strategy):
    return save_pure_checkpoint(path, {'format': 'cosmo_v1_pure_state_dict', 'stage': 'supervised',
        'selection': selection, 'missing_strategy': strategy, 'epoch': epoch,
        'encoder': extract_clean_state_dict(model.encoder), 'classifier': extract_clean_state_dict(model.classifier)})


def train(job, strategy, root, catalog, device, epochs, source):
    path = root / f'trial_{job.trial}' / strategy
    path.mkdir(parents=True, exist_ok=False)
    model = stage_model(job, strategy, device)
    ident, payload = verify_and_load_stage1_checkpoint(job.cfg.stage1_ckpt_path, model.encoder, job.cfg, job.split, job.stats)
    require(ident.ckpt_sha256 == job.stage1_sha and payload['epoch'] == 300, 'PRE_CHECKPOINT_IDENTITY')
    del payload
    train_loader, sampler = build_paired_dataloader(make_dataset(job, job.split.sup_train_ids, catalog),
        job.cfg.sup_batch_size, training=True, tail_strategy=job.cfg.tail_strategy,
        shuffle_seed=job.cfg.shuffle_seed, num_workers=job.cfg.num_workers)
    val_loader = eval_loader(job, job.split.val_ids, catalog)
    job.split.save_json(path / 'split_manifest.json')
    job.stats.save_json(path / 'normalization_stats.json')
    write(path / 'config.json', {'variant': strategy, 'seed_lock_sha256': SEED_LOCK_SHA,
        'epochs_this_run': epochs, 'config': job.cfg.to_dict(include_code_version=False), 'source': source,
        'init_mlp_sha256': module_state_sha256(model.classifier.mlp), 'stage1_sha256': job.stage1_sha, 'beta_qom': job.beta})
    optimizers = build_supervised_optimizers(model.encoder, model.classifier, job.cfg)
    criterion = torch.nn.CrossEntropyLoss()
    objective = None if strategy == 'early' else augmented_objective(strategy == 'augmented_gated')
    best, best_epoch, best_hash, best_predictions = -1, None, None, None
    with (path / 'validation.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, epochs + 1):
            row = run_supervised_epoch(model, train_loader, sampler, criterion, optimizers, job.cfg, epoch, device, objective=objective)
            require(row['frozen_side_unchanged'] and row['num_samples'] == 27 and row['batch_sizes'] == [16, 11], 'SUPERVISED_BUDGET')
            bundle = evaluate(job, model, val_loader, catalog, device, epoch, 'val')
            hits = bundle.metrics['num_correct']
            if hits > best:
                best, best_epoch, best_predictions = hits, epoch, predictions(bundle.sample_predictions)
                best_hash = save_model(path / 'best_val.pth', model, epoch, 'best_val_C', strategy)
            row.update(val=bundle.to_summary_dict(), sample_predictions=bundle.sample_predictions)
            log.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            log.flush()
            if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
                print('TRAIN_PROGRESS', job.trial, strategy, epoch, hits, best_epoch, flush=True)
    last_hash = save_model(path / 'last.pth', model, epochs, 'last_epoch_B', strategy)
    checkpoint_load(model, path / 'best_val.pth', best_epoch, best_hash, 'best_val_C', strategy)
    require(predictions(evaluate(job, model, val_loader, catalog, device, best_epoch, 'val').sample_predictions)
            == best_predictions, 'VAL_REPLAY_MISMATCH')
    receipt = {'trial': job.trial, 'strategy': strategy, 'best_epoch': best_epoch, 'last_epoch': epochs,
        'best_ckpt_sha256': best_hash, 'last_ckpt_sha256': last_hash, 'best_val_hits': best,
        'validation_sha256': sha256_file(path / 'validation.jsonl'), 'stage1_sha256': job.stage1_sha,
        'config_sha256': sha256_file(path / 'config.json')}
    write(path / 'selection.json', receipt)
    return receipt


def write_eval(path, bundle, job, strategy, form):
    path.mkdir(parents=True, exist_ok=False)
    rows = bundle.sample_predictions
    summary = bundle.to_summary_dict()
    if strategy == 'early' or (strategy == 'late' and form == 'full'):
        summary.pop('attention_summary')
        keys = ('record_id', 'subject', 'action_id', 'pred_action_id', 'y_true', 'y_pred', 'correct', 'confidence')
        with (path / 'predictions.csv').open('x', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows({k: r[k] for k in keys} for r in rows)
    else:
        write_predictions_csv(path / 'predictions.csv', rows)
    write_confusion_csv(path / 'confusion.csv', bundle.confusion_matrix, ClassLabelMapper(job.split.selected_actions))
    write(path / 'metrics.json', summary)
    return summary


def evaluate_matrix(jobs, root, selections, catalog, device, split):
    rows = []
    for job in jobs:
        ids = job.split.test_ids if split == 'test' else job.split.val_ids
        loader = eval_loader(job, ids, catalog)
        for tag, (filename, key) in SELECTIONS.items():
            for strategy in STRATEGIES:
                weight_mode = BASE_MODE.get(strategy, strategy)
                model = stage_model(job, weight_mode, device)
                if weight_mode == 'baseline':
                    checkpoint = job.sup / 'checkpoints' / filename
                    digest, epoch = job.selection[key], job.epoch(tag)
                else:
                    receipt = selections[(job.trial, weight_mode)]
                    checkpoint = root / f'trial_{job.trial}' / weight_mode / filename
                    digest, epoch = receipt[key], receipt['last_epoch' if tag == 'B' else 'best_epoch']
                checkpoint_load(model, checkpoint, epoch, digest,
                                'last_epoch_B' if tag == 'B' else 'best_val_C',
                                None if weight_mode == 'baseline' else weight_mode)
                for form in CONDITIONS:
                    m = ConditionModel(model, form, gated=strategy in ('gated', 'augmented_gated', 'late'), late=strategy == 'late')
                    bundle = evaluate(job, m, loader, catalog, device, epoch, split)
                    dest = root / split / f'trial_{job.trial}' / tag / strategy / form
                    report = write_eval(dest, bundle, job, strategy, form)
                    if (strategy == 'late' and form != 'full') or (strategy == 'gated' and form == 'full'):
                        earlier = dest.parent.parent / weight_mode / form / 'predictions.csv'
                        require(sha256_file(dest / 'predictions.csv') == sha256_file(earlier), f'SHARED_PREDICTIONS_DIFFER {dest}')
                    rows.append({'trial': job.trial, 'selection': tag, 'strategy': strategy, 'condition': form,
                        'checkpoint_sha256': digest, 'prediction_sha256': sha256_file(dest / 'predictions.csv'),
                        'top1_acc': report['top1_acc'], 'macro_f1': report['macro_f1'],
                        'num_correct': report['num_correct'], 'per_class_f1': report['per_class_f1']})
                del model, m
        print('MATRIX_OK', split, job.trial, flush=True)
    return rows


def aggregate(rows, root):
    n = len({r['trial'] for r in rows})
    require(len(rows) == n * len(SELECTIONS) * len(STRATEGIES) * len(CONDITIONS), 'MISSING_RESULT_ROWS')
    by = {(r['trial'], r['selection'], r['strategy'], r['condition']): r for r in rows}
    require(len(by) == len(rows), 'DUPLICATE_RESULT_ROWS')
    trials = sorted({r['trial'] for r in rows})
    measures = ('top1_acc', 'macro_f1')
    comparisons = (('baseline', 'early'), ('gated', 'baseline'), ('augmented', 'baseline'),
                   ('augmented_gated', 'gated'), ('augmented_gated', 'augmented'), ('late', 'augmented_gated'))

    def describe(values):
        return {'mean': mean(values), 'sample_std': stdev(values) if n > 1 else None, 'per_trial': values}

    out = {}
    for tag in SELECTIONS:
        def value(trial, strategy, form, metric):
            if form == 'worst':
                return min(by[(trial, tag, strategy, c)]['macro_f1'] for c in CONDITIONS)
            return by[(trial, tag, strategy, form)][metric]

        def metrics(form):
            return ('macro_f1',) if form == 'worst' else measures

        forms = (*CONDITIONS, 'worst')
        out[tag] = {
            'trial_order': trials,
            'absolute': {s: {c: {m: describe([value(t, s, c, m) for t in trials])
                                  for m in metrics(c)} for c in forms} for s in STRATEGIES},
            'paired_difference': {f'{a}_minus_{b}': {c: {m: describe([value(t, a, c, m) - value(t, b, c, m) for t in trials])
                                  for m in metrics(c)} for c in forms if a != 'late' or c == 'full'} for a, b in comparisons},
        }
    write(root / 'aggregate.json', out)
    write(root / 'matrix_rows.json', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('replay', 'smoke', 'full'))
    p.add_argument('--inputs', required=True, type=Path, help='含locked_inputs和diagnostics的原批次根目录')
    p.add_argument('--output', type=Path, help='smoke/full使用的全新输出目录，须位于workspace/runs')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args()
    if args.mode != 'replay' and args.output is None:
        p.error('smoke/full需要--output')
    if args.device == 'cuda':
        require(torch.cuda.is_available(), 'CUDA_UNAVAILABLE')
    elif args.mode == 'full':
        p.error('正式批次要求CUDA')
    device = torch.device(args.device)
    root = args.inputs.resolve()
    output = None
    if args.output is not None:
        output = assert_inside_workspace(args.output)
        runs = (WORKSPACE_ROOT / 'runs').resolve()
        require(runs in output.parents and not output.exists() and output != root and root not in output.parents
                and output not in root.parents, f'INVALID_OR_EXISTING_OUTPUT {output}')
        required = 9 * 1024**3 if args.mode == 'full' else 2 * 1024**3
        require(shutil.disk_usage(WORKSPACE_ROOT).free >= required, f'INSUFFICIENT_OUTPUT_DISK need={required}')
    catalog = load_utd_catalog()
    jobs = load_jobs(root, catalog)
    provenance = {'reference_source': SOURCE, 'repo': get_code_version(), 'torch': str(torch.__version__),
              'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
              'source_sha256': {str(s.relative_to(V1_ROOT)): sha256_file(s) for s in sorted(V1_ROOT.rglob('*.py'))}}
    print('ENVIRONMENT', json.dumps(provenance['repo']), provenance['torch'], provenance['cuda'], provenance['device'], flush=True)
    started = time.perf_counter()
    replay = {job.trial: replay_baseline(job, catalog, device) for job in jobs}
    if args.mode == 'replay':
        print('REPLAY_COMPLETE', len(replay), flush=True)
        return
    if args.mode == 'smoke':
        jobs = jobs[:1]
    epochs = 6 if args.mode == 'smoke' else 500
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'replay.json', {'origin': str(root), 'source': provenance, 'trials': replay})
    selections = {(job.trial, variant): train(job, variant, output, catalog, device, epochs, provenance)
                  for job in jobs for variant in TRAINED}
    write(output / 'selection_lock.json', {'runs': list(selections.values()), 'source': provenance})
    split = 'val' if args.mode == 'smoke' else 'test'
    aggregate(evaluate_matrix(jobs, output, selections, catalog, device, split), output)
    write(output / 'completed.json', {'mode': args.mode, 'trials': len(jobs), 'trainings': len(selections),
        'selection_lock_sha256': sha256_file(output / 'selection_lock.json'), 'seconds': time.perf_counter() - started})
    print('MISSING_BATCH_COMPLETE', args.mode, output, flush=True)


if __name__ == '__main__':
    main()
