"""C1修复前审计：用发布读取器的真实批次核对图16、式(2)至(4)。只读、CPU、无参数更新。"""
import contextlib
import hashlib
import io
import os
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import verify
from recheck import isolated


ENTRY = 'Cosmo/main_con.py'
BATCHES = (16, 32, 64, 128, 256)


def first_error():
    # 只导入脚本，不执行__main__。写目录和训练均不触发。
    cmd = [sys.executable, '-B', '-c', 'import main_con']
    result = subprocess.run(cmd, cwd=verify.SOURCE / 'Cosmo', capture_output=True,
                            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}, encoding='utf-8')
    print('入口导入：', result.stderr.strip().splitlines()[-1] if result.returncode else '通过')
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from unittest.mock import patch
        with patch.object(sys, 'argv', ['main_con.py', '--batch_size', '32', '--label_rate', '5',
                                        '--learning_rate', '0.01']), patch.object(os, 'makedirs', side_effect=AssertionError):
            verify.expect(AttributeError, isolated(ENTRY, 'parse_option'), 'trial')
    print('R01：隔离依赖后，README参数触发未声明的trial。')


def batch_check(data, model):
    loader_fn = isolated(ENTRY, 'set_loader', data=data)
    net = model.MyUTDModelFeature(1).train()
    original_dir = os.getcwd()
    try:
        os.chdir(verify.SOURCE / 'Cosmo')  # 作者读取器使用相对路径
        for size in BATCHES:
            random.seed(0)
            torch.manual_seed(147)
            opt = SimpleNamespace(num_train_unlabel_basic=1, label_rate=5, num_class=27,
                                  batch_size=size, num_workers=0)
            with contextlib.redirect_stdout(io.StringIO()):
                loader = loader_fn(opt)
            assert not loader.drop_last and len(loader.dataset) == 513
            groups = list(loader.batch_sampler)
            assert len(groups) == 512//size + 1 and len(groups[-1]) == 1
            assert sorted(i for group in groups for i in group) == list(range(513))
            x, y, _ = loader.collate_fn([loader.dataset[i] for i in groups[-1]])
            with torch.no_grad():
                verify.expect(ValueError, lambda: net(x, y), 'more than 1 value')
            print(f'R02：批大小{size}，{len(groups)-1}个完整批＋1条，训练态BN拒绝。')
            if size == 64:
                full = loader.collate_fn([loader.dataset[i] for i in groups[0]])[:2]
    finally:
        os.chdir(original_dir)
    # 单独的随机初始化模型，避免失败的前向污染后续BN缓冲区。
    torch.manual_seed(147)
    with torch.no_grad():
        features = model.MyUTDModelFeature(1).train()(*full)
    for z in features:
        assert z.shape == (64, 128) and torch.allclose(z.norm(dim=1), torch.ones(64), atol=1e-6)
    return tuple(z.double().requires_grad_() for z in features)


def weight_check(design):
    left, right = torch.eye(2, dtype=torch.float64).split(1)
    sets = {}
    for p in range(1, 12):
        f = design.FeatureConstructor(left, right, p)[0]
        assert torch.allclose(f.sum(1), torch.ones(p, dtype=f.dtype))
        sets[p] = f[:, 0].tolist()
    assert all(w[0] == 0.1 for w in sets.values())
    assert sets[9] == [i/10 for i in range(1, 10)]
    assert torch.isnan(design.ConFusionLoss()(design.FeatureConstructor(left, right, 1)))
    assert 1 - sets[11][-1] < 0
    for low, high in [(0.1, 0.9), (0.2, 0.8), (0.3, 0.7), (0.4, 0.6)]:
        matches = [p for p, w in sets.items() if (min(w), max(w)) == (low, high)]
        print(f'D02/C04：区间[{low},{high}]，端点匹配的视图数：{matches}')
        assert matches == ([9] if low == 0.1 else [])


def loss_check(design, x, y):
    # 发布版按视图排；参考式按样本排，掩码从样本ID独立推导。
    features = design.FeatureConstructor(x, y, 9)
    n, p, dim = features.shape
    w = torch.arange(1, p+1, dtype=x.dtype).reshape(1, p, 1)/10
    expected = x[:, None] * w + y[:, None] * (1 - w)
    assert torch.allclose(features, expected)
    val = design.ConFusionLoss(temperature=0.07)(features)
    v = F.normalize(expected.reshape(n*p, dim), dim=1)
    source = torch.arange(n).repeat_interleave(p)
    same = source[:, None] == source[None, :]
    self_mask = torch.eye(n*p, dtype=torch.bool)
    positives = same & ~self_mask
    negatives = ~same
    assert torch.all(positives.sum(1) == 8) and torch.all(negatives.sum(1) == 567)
    sim = (v @ v.T)/0.07
    pos_mean = sim.masked_fill(~positives, 0).sum(1)/(p-1)
    formula = (sim.masked_fill(self_mask, -torch.inf).logsumexp(1) - pos_mean).mean()
    neg_only = (sim.masked_fill(same, -torch.inf).logsumexp(1) - pos_mean).mean()
    assert torch.isfinite(val) and abs(float((val-formula).detach())) < 1e-10
    assert not torch.allclose(val, neg_only)
    grad_a = torch.autograd.grad(val, (x, y))
    grad_b = torch.autograd.grad(formula, (x, y))
    errors = [(a-b).abs().max().item() for a, b in zip(grad_a, grad_b)]
    assert max(errors) < 1e-10
    print(f'D06：64×9，8正、567负、575分母项。发布版={val.item():.10f}，式4均值={formula.item():.10f}，仅负项={neg_only.item():.10f}')
    print('D06：两路投影特征梯度最大绝对差', errors)


def read_chart():
    path = verify.ROOT / 'paper' / 'clean' / 'Fig16.png'
    print('图16净图SHA256：', hashlib.sha256(path.read_bytes()).hexdigest())
    with Image.open(path) as image:
        assert image.size == (1416, 518)
        r, g, b = np.asarray(image.convert('RGB'), dtype=int).transpose(2, 0, 1)
    green = (g-r > 50) & (b-r > 30) & (g > b)
    cols = green.sum(0) > 30
    spans = np.flatnonzero(np.diff(np.r_[False, cols, False])).reshape(-1, 2)
    assert len(spans) == 14
    for i, (x0, x1) in enumerate(spans):
        ys = np.flatnonzero(green[:, x0:x1].sum(1) > 2)
        assert abs(ys[-1]-415) <= 1
        # 图片纵轴人工标定：底部y=416对应45，顶部y=45对应65或60。
        approx = 45 + (416-ys[0])/(416-45) * (20 if i < 9 else 15)
        panel = 'a' if i < 4 else ('b' if i < 9 else 'c')
        print(f'图16{panel}：x={x0}:{x1}，柱顶y={ys[0]}，约{approx:.1f}%')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    verify.guard()
    sys.path.insert(0, str(verify.SOURCE))
    from Cosmo import cosmo_design, cosmo_model_guide, data_pre
    torch.set_num_threads(2)
    first_error()
    weight_check(cosmo_design)
    loss_check(cosmo_design, *batch_check(data_pre, cosmo_model_guide))
    read_chart()
