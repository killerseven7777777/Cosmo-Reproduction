"""只读核验作者快照。仅执行局部函数，不创建训练目录，不下载权重、不运行完整实验。"""
import argparse
import ast
import csv
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'Cosmo' / 'sample-code-UTD'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def guard():
    rows = read_csv(HERE / 'source_manifest.csv')
    assert len(rows) == 22
    for row in rows:
        path = ROOT / row['file']
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == row['working_copy_sha256'], path
        assert row['upstream_7f6d849_blob'] == row['local_76a0d15_blob']
        if path.suffix == '.py':
            assert row['upstream_7f6d849_blob'] == row['early_0221e28_blob']
    assert {r['file'] for r in rows if r['file'].endswith('.py')} == {
        p.relative_to(ROOT).as_posix() for p in SOURCE.glob('*/*.py')}
    entries = read_csv(HERE / '问题台账.csv')
    assert len({r['编号'] for r in entries}) == len(entries)
    assert all(None not in r and all(r.values()) for r in entries)
    assert {int(v) for r in entries for v in r['来源编号'].split(';') if v.isdigit()} == set(range(1, 17))
    print('台账分类：', dict(Counter(r['类别'] for r in entries)))
    print('Python', sys.version.split()[0], 'NumPy', np.__version__, 'PyTorch', torch.__version__)


def tree(name):
    return ast.parse((SOURCE / name).read_text(encoding='utf-8'))


def expect(error, func, text):
    try:
        func()
    except error as ex:
        assert text in str(ex), str(ex)
        return
    raise AssertionError(f'未触发预期的{error.__name__}：{text}')


def trial_check():
    for model in ('attnsense', 'deepsense', 'single'):
        file = f'supervised-baselines/{model}_main_ce.py'
        arg = next(n for n in ast.walk(tree(file)) if isinstance(n, ast.Call) and n.args
                   and isinstance(n.args[0], ast.Constant) and n.args[0].value == '--trial')
        parser = argparse.ArgumentParser()
        eval(compile(ast.Expression(arg), file, 'eval'), {'parser': parser})
        for args in ([], ['--trial', '5']):
            n = parser.parse_args(args).trial
            if model == 'single':
                assert np.zeros((n, 3)).shape == (int(n), 3)
            else:
                expect(TypeError, lambda: np.zeros((n, 3)), 'str')
    print('R09：两种多模态监督入口的默认值和5次均触发类型错误，单模态通过。')


def training_check(util):
    # 只取原始train函数，注入两个微型线性层。无投影头、无下载或磁盘写入。
    file = 'Cosmo/main_linear_iterative.py'
    fn = next(n for n in tree(file).body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    ns = dict(torch=torch, time=time, sys=sys, AverageMeter=util.AverageMeter, accuracy=util.accuracy)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), file, 'exec'), ns)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 4)

        def encoder(self, x, y):
            return self.layer(x), y

    class Classifier(torch.nn.Linear):
        def forward(self, x, y):
            return super().forward(x), None, None

    a, b = Encoder(), Classifier(4, 5)
    opt = SimpleNamespace(iterative_epochs=5, print_freq=99, learning_rate=0.001,
                          cosine=False, lr_decay_epochs=[350, 400, 450], lr_decay_rate=0.9)
    optimizer = torch.optim.SGD([{'params': a.parameters(), 'lr': 0.0001},
                                 {'params': b.parameters(), 'lr': 0.001}])
    util.adjust_learning_rate(opt, optimizer, 1)
    assert [g['lr'] for g in optimizer.param_groups] == [0.001, 0.001]
    batch = [(torch.eye(3), torch.zeros(3), torch.arange(3))]

    def run(epoch):
        ns['train'](batch, a, b, torch.nn.CrossEntropyLoss(), optimizer, epoch, opt)

    modes = []
    with patch.object(torch.cuda, 'is_available', return_value=False):
        for epoch in range(1, 13):
            before = [w.detach().clone() for w in (a.layer.weight, b.weight)]
            run(epoch)
            assert a.training != b.training
            modes.append('E' if a.training else 'C')
            assert not torch.equal(a.layer.weight, before[0]) and not torch.equal(b.weight, before[1])
        opt.iterative_epochs = 0
        expect(ZeroDivisionError, lambda: run(1), 'zero')
    assert ''.join(modes) == 'EEEECCCCCEEE'
    print('T01/T02/T04/T05：模式', ''.join(modes), '，两组权重每步都变；首轮学习率均0.001；周期0除零。')


def checks():
    sys.path.insert(0, str(SOURCE))
    from Cosmo import cosmo_model_guide as model, util
    from CMC import cmc_design, cmc_model
    torch.set_num_threads(2)
    torch.manual_seed(147)
    trial_check()
    expect(TypeError, lambda: model.LinearClassifierAttn(27, 1), 'positional')
    expect(NameError, cmc_design.CMCLoss, 'ConFusionLoss')
    for module in (model, cmc_model):
        net = module.MyUTDModelFeature(1)
        with torch.no_grad():
            expect(ValueError, lambda: net(torch.zeros(1, 1, 120, 6), torch.zeros(1, 1, 40, 20, 3)),
                   'more than 1 value')
    print('R02/R05/R08：两模型单条输入的BN、注意力构造、CMC损失构造均触发预期错误。')
    training_check(util)
    stats = read_csv(HERE.parent / 'splits/normalization_audit.csv')
    assert len(stats) == 10 and all(float(r['abs_diff_all']) == 0 and
                                    float(r['abs_diff_train_pool']) > 1e-12 for r in stats)
    print('T06：已有核验表10项与全体一致、0项与训练池一致。此处只读核验表，不重算。')
    raw = torch.tensor([[1., -1.], [-1., 1.]]).softmax(1)
    limits = model.weight_revise(raw)[:, 1]
    assert torch.allclose(limits, 0.56 + 0.2 * raw[:, 1])
    print('P01：默认修正后骨架权重边界', limits.tolist())
    for n in (215, 216):
        possible = {f'{k / (n*5):.4f}' for k in range(n*5 + 1)}
        vals = ['0.2279', '0.4008', '0.3348', '0.2930', '0.5062', '0.6093']
        print('P02：每次测试', n, '条时无法按指定口径得到', sorted(set(vals) - possible))
        assert len(set(vals) - possible) == (3 if n == 215 else 5)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    guard()
    checks()
