"""第五轮：只读原始数组、执行原加载与评测函数；训练及文件写入均由内存探针替代。"""
import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import io
import os
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import Mock, patch

import numpy as np
from sklearn.metrics import f1_score
import torch

from recheck import isolated
import verify

BASE = 'supervised-baselines/'
SUP = {'IMU': BASE+'single_main_ce.py', 'Skeleton': BASE+'single_main_ce.py',
       'DeepSense': BASE+'deepsense_main_ce.py', 'AttnSense': BASE+'attnsense_main_ce.py',
       'CMC': 'CMC/main_linear.py', 'Cosmo': 'Cosmo/main_linear_iterative.py'}
PRE = {m: m+'/main_con.py' for m in ('Cosmo', 'CMC')}
DATA = verify.SOURCE / 'UTD-data/split-6-2'
ROWS = {r['sample_id']: r for r in verify.read_csv(verify.HERE.parent/'splits/utd_records.csv')}
LABEL, POOL, TEST = ({k for k, r in ROWS.items() if r['published_group'] == g}
                     for g in ('label', 'unlabel', 'test'))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, verify.SOURCE / Path(path).parent / (name+'.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def options(path, *args):
    parse = argparse.ArgumentParser.parse_args
    def controlled(parser):
        opt = parse(parser, list(args))
        if path == PRE['Cosmo']:  # R01：仅补路径构造所需字段，未改文件。
            assert not hasattr(opt, 'trial')
            opt.trial = '0'
        return opt
    with patch.object(argparse.ArgumentParser, 'parse_args', controlled), patch.object(os, 'makedirs'):
        opt = isolated(path, 'parse_option')()
    opt.num_workers = 0
    return opt


def reference():
    # 独立按原始数组与两种掩码计算统计量。按float32的实际张量字节反查ID，不猜采样顺序。
    assert len(ROWS) == 861 and (len(LABEL), len(POOL), len(TEST)) == (27, 619, 215)
    train = np.array([r['subject'] not in ('s7', 's8') for r in ROWS.values()])
    assert {k for k, t in zip(ROWS, train) if t} == LABEL | POOL
    imu, sk = [np.stack([np.load(DATA/r[key], allow_pickle=False) for r in ROWS.values()])
               for key in ('imu_path', 'skeleton_path')]
    stats = verify.read_csv(verify.HERE.parent/'splits/normalization_audit.csv')
    channels = [imu[:, :, :3], imu[:, :, 3:]] + [sk[:, :, i, :] for i in range(3)]
    for i, x in enumerate(channels):
        pair = stats[i*2:i*2+2]
        mean, std = x.mean(), x.std()
        tmean, tstd = x[train].mean(), x[train].std()
        assert [mean, std] == [float(r['published']) for r in pair]
        assert [tmean, tstd] == [float(r['train_pool_646']) for r in pair]
        assert mean != tmean and std != tstd
        z = (x-mean)/std
        delta = z[train] - (x[train]-tmean)/tstd
        print(pair[0]['channel'], '训练侧标准化差异RMS', f'{np.mean(delta**2)**.5:.7f}')
        x[:] = z
    index = {}
    for array in (imu, sk.transpose(0, 3, 1, 2)):
        for key, x in zip(ROWS, array):
            digest = sha256(x.astype(np.float32).tobytes()).digest()
            assert digest not in index
            index[digest] = key
    return index


def identify(loader, index):
    assert isinstance(loader.sampler, torch.utils.data.RandomSampler) and not loader.drop_last
    ids = []
    for *xs, y in loader.dataset:
        pair = {index[sha256(x.numpy().tobytes()).digest()] for x in xs}
        assert len(pair) == 1
        key = pair.pop()
        assert int(y) == int(ROWS[key]['action'])-1
        ids.append(key)
    assert len(set(ids)) == len(ids) == len(loader.dataset)
    return ids


def load(path, opt, index):
    # 每次相当于新导入data_pre（原文件中seed(0)）；5%不重定向到其他档位或改动文件名。
    data = module(path, 'data_pre')
    original = np.load
    root = verify.SOURCE / Path(path).parent
    def read(name):
        target = (root/name).resolve()
        assert target.is_relative_to(DATA)
        if opt.label_rate != 5 and 'train' in target.parts:
            sample, sensor = target.stem.rsplit('_', 1)
            assert sample in LABEL | POOL and sensor in ('inertial', 'skeleton')
            target = DATA / ROWS[sample]['imu_path' if sensor == 'inertial' else 'skeleton_path']
        return original(target, allow_pickle=False)
    fn = isolated(path, 'set_loader', data=data)
    with patch.object(np, 'load', read), redirect_stdout(io.StringIO()):
        loaders = fn(opt)
        if path in PRE.values():
            return identify(loaders, index)
        train, test = loaders
        a, b = identify(train, index), identify(test, index)
        assert set(b) == TEST and set(a) <= LABEL | POOL
        if opt.label_rate == 5:
            assert set(a) == LABEL
            again = fn(opt)
            assert set(identify(again[0], index)) == LABEL and set(identify(again[1], index)) == TEST
        return set(a), test


def splits(index):
    # 三份数据脚本的可执行语法相同，额外档位只抽一条发布实现演示同ID重定向。
    assert len({ast.dump(verify.tree(str(Path(p).parent/'data_pre.py'))) for p in SUP.values()}) == 1
    pre = []
    for name, path in PRE.items():
        opt = options(path)
        ids = load(path, opt, index)
        assert len(ids) == 513 and set(ids) <= POOL
        assert set(Counter(ROWS[k]['action'] for k in ids).values()) == {19}
        print(name, '预训练批量/轮数', opt.batch_size, opt.epochs, '有序ID摘要', sha256(','.join(ids).encode()).hexdigest())
        pre.append(ids)
    assert pre[0] == pre[1]
    rest = POOL - set(pre[0])
    assert Counter(Counter(ROWS[k]['action'] for k in rest).values()) == {4: 25, 3: 2}
    for group in (LABEL, set(pre[0]), rest, TEST):
        print('按人计数', sorted(Counter(ROWS[k]['subject'] for k in group).items()))
    previous = (LABEL, set(pre[0]))
    for rate in (10, 15, 20, 30, 40):
        args = ('--label_rate', str(rate))
        labeled, _ = load(SUP['DeepSense'], options(SUP['DeepSense'], *args), index)
        unlabeled = set(load(PRE['Cosmo'], options(PRE['Cosmo'], *args), index))
        assert not labeled & unlabeled and len(labeled) == rate//5*27 and len(labeled | unlabeled) == 540
        a, b = previous
        print(rate, '监督/预训练/与前档共享监督/共享全部训练/前档监督转预训练',
              len(labeled), len(unlabeled), len(labeled & a), len((labeled | unlabeled) & (a | b)), len(a & unlabeled))
        # 15%只在代码的六档中，图11(b)相邻两档应直接比较10%和20%。
        if rate == 10:
            ten = labeled, unlabeled
        if rate == 20:
            x, y = ten
            overlap = (len(x & labeled), len((x | y) & (labeled | unlabeled)),
                       len(x & unlabeled), len(x-labeled-unlabeled))
            assert overlap == (7, 450, 35, 12)
            print('图11(b)10%到20%：共同监督/共同训练/转预训练/退出', overlap)
        previous = labeled, unlabeled


def validate(name, path, opt, loader):
    # 使用真实测试标签、合成无并列最高分的logits；检验小尾批权重与宏F1，不测模型质量。
    util = module(path, 'util')
    fn = isolated(path, 'validate', time=time, f1_score=f1_score, AverageMeter=util.AverageMeter,
                  accuracy=util.accuracy)
    loader.pin_memory = False  # CPU路径不固定页内存
    batches = list(loader)
    labels = torch.cat([b[-1] for b in batches])
    assert len(labels) == 215 and len(batches[-1][-1]) < opt.batch_size
    runs = []
    for correct in (180, 120, 160, 100):
        pred = labels.clone()
        pred[correct:] = (pred[correct:]+1) % 27
        scores = iter(torch.nn.functional.one_hot(pred, 27).float().split(opt.batch_size))
        def forward(*inputs):
            logits = next(scores)
            return (logits, None, None) if name in ('Cosmo', 'CMC', 'AttnSense') else logits
        model = Mock(side_effect=forward)
        model.encoder.side_effect = lambda a, b: (a, b)
        models = (model, Mock(side_effect=forward)) if name in PRE else (model,)
        with redirect_stdout(io.StringIO()):
            result = fn(batches, *models, torch.nn.CrossEntropyLoss(), opt)
        _, acc, cm, f1 = result
        expected = np.zeros((27, 27))
        np.add.at(expected, (labels.numpy(), pred.numpy()), 1)
        assert np.array_equal(cm, expected) and cm.trace() == correct
        assert abs(float(acc)-100*correct/215) < 1e-5
        assert abs(f1 - (2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()) < 1e-12
        runs.append(result)
    return runs


def record(name, path, opt, runs):
    # 执行原main的循环、汇总及命名；不进入训练、构造真实模型或落盘。
    opt.trial, opt.epochs, opt.save_freq = 2, 2, 1
    save, txt, logger = Mock(), Mock(), Mock()
    models = (Mock(), Mock(), Mock()) if name in PRE else (Mock(), Mock())
    fn = isolated(path, 'main', parse_option=lambda: opt, set_loader=lambda _: (None, None),
                  set_model=lambda _: models, set_optimizer=lambda *_: SimpleNamespace(param_groups=[{'lr': 0.001}]),
                  optim=Mock(), tb_logger=logger,
                  adjust_learning_rate=Mock(), train=Mock(return_value=(0., 0.)), time=time,
                  validate=Mock(side_effect=runs), save_model=save)
    out = io.StringIO()
    with redirect_stdout(out), patch.object(np, 'savetxt', txt):
        fn()
    summary = [float(line.split(':')[-1]) for line in out.getvalue().splitlines() if line.startswith('mean accuracy:')]
    expected = [100*170/215, 100*110/215, (runs[1][3]+runs[3][3])/2]
    assert len(summary) == 3 and np.allclose(summary, expected, rtol=0, atol=1e-5)
    matrices = [args[1] for args, _ in txt.call_args_list if args[1].ndim == 2]
    curves = [args[1] for args, _ in txt.call_args_list if args[1].ndim == 1]
    assert len(matrices) == 2 and all(np.array_equal(m, r[2]) for m, r in zip(matrices, runs[1::2]))
    if name in ('IMU', 'Skeleton'):
        assert not curves
    else:
        assert len(curves) == 2 and np.allclose(np.ravel(curves), [float(r[1]) for r in runs])
    text = [args[0] for args, _ in txt.call_args_list]
    ckpt = [args[-1] for args, _ in save.call_args_list]
    assert len(set(text)) == (len(text)//2 if name == 'CMC' else len(text))
    if name in PRE:
        assert not ckpt
    else:
        assert len(ckpt) == 6 and ckpt[:3] == ckpt[3:]
        assert logger.Logger.call_count == 2 and len({kw['logdir'] for _, kw in logger.Logger.call_args_list}) == 1
    print(name, '三列均值', summary, '文本写入/唯一路径', len(text), len(set(text)), '模型写入/唯一路径', len(ckpt), len(set(ckpt)))
    return text


def evaluation(index):
    for name, path in SUP.items():
        args = ('--modality', 'skeleton') if name == 'Skeleton' else ()
        opt = options(path, *args)
        _, loader = load(path, opt, index)
        print(name, '批量/轮数/重复参数', opt.batch_size, opt.epochs, repr(opt.trial), '训练批/测试批',
              (27+opt.batch_size-1)//opt.batch_size, len(loader))
        if name not in PRE:
            other = options(path, *args, '--label_rate', '10')
            assert (opt.save_folder, opt.tb_folder) == (other.save_folder, other.tb_folder)
        runs = validate(name, path, opt, loader)
        text = record(name, path, options(path, *args, '--trial', '2'), runs)
        if name == 'Cosmo':
            assert record(name, path, options(path, '--guide_flag', '0'), runs) == text
            assert options(PRE[name], '--num_positive', '5').save_folder == options(PRE[name]).save_folder


def arithmetic():
    # 单位万分之一，正数半入。混合分母只构造反例，不声称实际换了划分。
    targets = [2279, 4008, 3348, 2930, 5062, 6093]
    for n in (215, 216):
        d = n*5
        nearest = [(v*d+5000)//10000 for v in targets]
        assert set(targets) & {(20000*k+d)//(2*d) for k in range(d+1)} == (
            {2279, 2930, 6093} if n == 215 else {6093})
        print(n, '最近总正确数', nearest, '对应比例', [f'{k/d:.7f}' for k in nearest])
    # 保持215条、五次、最近的总正确数都不变，仅改变类别权重。
    counts = Counter(int(ROWS[k]['action']) for k in TEST)
    assert counts == {a: 7 if a == 27 else 8 for a in range(1, 28)}
    for v in targets:
        k = (v*1075+5000)//10000
        feasible = []
        for b in range(36):
            a = k-b
            if 0 <= a <= 1040 and (20000*(7*a+8*b)+7560)//15120 == v:
                feasible.append((a, b))
        assert len(feasible) == 1
        a, b = feasible[0]
        # 构造5张整数混淆矩阵。每行先放命中数，剩余误判给下一类。
        support = np.tile([counts[i] for i in range(1, 28)], (5, 1))
        hits = np.empty_like(support)
        hits[:, :26] = ((np.arange(130) < a % 130)+a//130).reshape(26, 5).T
        hits[:, 26] = (np.arange(5) < b % 5)+b//5
        assert np.all((0 <= hits) & (hits <= support))
        cm = np.zeros((5, 27, 27), dtype=int)
        labels = np.arange(27)
        cm[:, labels, labels] = hits
        cm[:, labels, (labels+1) % 27] = support-hits
        diag = np.diagonal(cm, axis1=1, axis2=2)
        macro = (diag/cm.sum(2)).mean(1).mean()
        assert cm.sum() == 1075 and diag.sum() == k and abs(macro-v/10000) < .00005
        print(v, '固定215条按类等权反例', a, b, f'{macro:.8f}')
    # 只检查提前舍入的可能性，不把屏幕显示当成内存聚合。
    xs = [42, 63, 85, 85, 85]
    assert sum(xs) == 360 and sum((20000*x+215)//430 for x in xs) == 16742
    for v, x, y in zip(targets, [39, 175, 137, 106, 161, 236], [207, 257, 224, 210, 385, 421]):
        assert 0 <= x <= 2*215 and 0 <= y <= 3*216
        k, d = x*216 + y*215, 5*215*216
        assert (20000*k+d)//(2*d) == v
        print(v, '反例：两次215、三次216', x, y, f'{k/d:.8f}')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    verify.guard()
    torch.set_num_threads(2)
    torch.manual_seed(147)
    with patch.object(torch.cuda, 'is_available', return_value=False):
        lookup = reference()
        splits(lookup)
        evaluation(lookup)
    arithmetic()
