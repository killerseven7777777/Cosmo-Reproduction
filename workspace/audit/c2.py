"""C2修复前取证：隔离原监督训练函数，逐次重置，单批探测，不加载或输出检查点。"""
import ast
import contextlib
import hashlib
import io
import os
import random
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

import verify
from recheck import isolated

COSMO = 'Cosmo/main_linear_iterative.py'
CMC = 'CMC/main_linear.py'
MODEL = 'Cosmo/cosmo_model_guide.py'


def options(entry, *args):
    with patch.object(sys, 'argv', [entry, *args]):
        return isolated(entry, 'parse_option')()


def labeled_batch(data):
    random.seed(0)
    torch.manual_seed(147)
    cwd = os.getcwd()
    try:
        os.chdir(verify.SOURCE / 'Cosmo')
        with contextlib.redirect_stdout(io.StringIO()):
            inputs = data.load_data(27, np.ones(27, dtype=int), 1, 5)
        dataset = data.Multimodal_dataset(*inputs)
        assert len(dataset) == 27
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)))
    finally:
        os.chdir(cwd)
    assert [tuple(x.shape) for x in batch] == [(16, 1, 120, 6), (16, 1, 40, 20, 3), (16,)]
    print('UTD监督首批标签（从0开始）：', batch[2].tolist())
    return batch


def attention_fixture(net, guide):
    # R05使原构造器不可调用。仅提取其四条属性赋值，保留实际Attn类型与原forward。
    cls = next(c for c in verify.tree(MODEL).body if isinstance(c, ast.ClassDef) and c.name == 'Attn')
    init = next(f for f in cls.body if f.name == '__init__')
    fields = init.body[1:]
    assert [ast.unparse(f.targets[0]) for f in fields] == [
        'self.reduce_d1', 'self.reduce_d2', 'self.weight', 'self.guide_flag']
    obj = net.Attn.__new__(net.Attn)
    nn.Module.__init__(obj)
    exec(compile(ast.Module(body=fields, type_ignores=[]), MODEL, 'exec'),
         dict(self=obj, guide=guide, nn=nn))
    return obj


def setup(entry, net, opt):
    torch.manual_seed(147)
    model = net.MyUTDModelFeature(input_size=1)
    if entry == COSMO:
        attn = attention_fixture(net, opt.guide_flag)
        with patch.object(net, 'Attn', return_value=attn):
            classifier = net.LinearClassifierAttn(opt.num_class, opt.guide_flag)
        assert classifier.attn.guide_flag == 1 and isinstance(classifier.attn, net.Attn)
    else:
        classifier = net.LinearClassifierAttn(opt.num_class)
    # 不执行损坏的入口或加载权重；只执行原set_model的冻结循环和main的SGD构造语句。
    funcs = {f.name: f for f in verify.tree(entry).body if isinstance(f, ast.FunctionDef)}
    freeze, = [n for n in funcs['set_model'].body if isinstance(n, ast.For)]
    sgd, = [n for n in ast.walk(funcs['main']) if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == 'optimizer']
    scope = dict(model=model, classifier=classifier, opt=opt, optim=torch.optim)
    exec(compile(ast.Module(body=[freeze, sgd], type_ignores=[]), entry, 'exec'), scope)
    assert all(p.requires_grad == name.startswith('encoder.') for name, p in model.named_parameters())
    assert all(p.requires_grad for p in classifier.parameters())
    return model, classifier, scope['optimizer']


def training(entry, util):
    return isolated(entry, 'train', time=time, sys=sys, AverageMeter=util.AverageMeter,
                    accuracy=util.accuracy)


def schedule(util):
    train = training(COSMO, util)
    opt = options(COSMO)
    assert (opt.epochs, opt.iterative_epochs, opt.batch_size) == (500, 5, 16)
    a, b = nn.Identity(), nn.Identity()
    # 空迭代器仅执行原函数的模式切换，绝不将这500个索引算作训练。
    def mode(i):
        train([], a, b, None, None, i, opt)
        assert a.training != b.training
        return 'E' if a.training else 'C'
    opt.iterative_epochs = 0
    verify.expect(ZeroDivisionError, lambda: mode(1), 'zero')
    print('T04：周期0在读批之前除零。')
    for t in (5, 10, 20, 50):
        opt.iterative_epochs = t
        actual = ''.join(mode(i) for i in range(1, 501))
        expected = (('E'*t + 'C'*t) * (500//(2*t) + 1))[:500]
        diff = [i for i, (x, y) in enumerate(zip(actual, expected), 1) if x != y]
        assert diff == list(range(t, 501, t)) and actual.count('E') == (259 if t == 20 else 250)
        print(f'T05：T={t}，首段{actual.index("C")}轮，末轮{actual[-1]}，E共{actual.count("E")}轮，与整段口径错位{len(diff)}轮。')


def learning_rates(opt, optimizer, util):
    def rates():
        return [g['lr'] for g in optimizer.param_groups]
    assert rates() == [0.0001, 0.001]
    changes = {}
    for i in range(1, 501):
        old = rates()
        util.adjust_learning_rate(opt, optimizer, i)
        assert rates()[0] == rates()[1]
        if rates() != old:
            changes[i] = rates()[0]
    assert list(changes) == [1, 351, 401, 451]
    print('T02：两组共同学习率的变点', changes)


def digest(*modules):
    h = hashlib.sha256()
    for module in modules:
        for name, value in module.state_dict().items():
            h.update(name.encode())
            h.update(value.numpy().tobytes())
    return h.hexdigest()


def probe(entry, net, util, batch, epoch, method=None):
    opt = options(entry, '--method', method) if method else options(entry)
    model, classifier, optimizer = setup(entry, net, opt)
    if method != 'finetune' and epoch == 4:
        learning_rates(opt, optimizer, util)
    util.adjust_learning_rate(opt, optimizer, epoch)
    assert [g['lr'] for g in optimizer.param_groups] == [0.001, 0.001]
    before = digest(model, classifier)
    groups = [model.encoder.imu_cnn_layers, model.encoder.skeleton_cnn_layers,
              classifier.attn, classifier.gru, classifier.classifier]
    old = [[p.detach().clone() for p in g.parameters()] for g in groups]
    head = digest(model.head_1, model.head_2)
    bn = [[m for m in g.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
          for g in (model.encoder, classifier)]
    assert [len(group) for group in bn] == [8, 5]
    drops = [m for m in model.encoder.modules() if isinstance(m, nn.Dropout)]
    assert len(drops) == 6
    torch.manual_seed(314)
    with contextlib.redirect_stdout(io.StringIO()):
        loss, _ = training(entry, util)([batch], model, classifier, nn.CrossEntropyLoss(),
                                        optimizer, epoch, opt)
    assert digest(model.head_1, model.head_2) == head
    assert all(p.grad is None for h in (model.head_1, model.head_2) for p in h.parameters())
    mode = (model.training, classifier.training)
    assert mode == ((True, True) if entry == CMC else (epoch == 4, epoch == 5))
    assert all(d.training == mode[0] for d in drops)
    for group, on in zip(bn, mode):
        for m in group:
            assert m.training == on and m.num_batches_tracked.item() == int(on)
            assert bool(m.running_mean.count_nonzero()) == on
            assert bool((m.running_var != 1).any()) == on
    counts = []
    for group, snapshots in zip(groups, old):
        params = list(group.parameters())
        grad = sum(p.grad is not None and bool(p.grad.count_nonzero()) for p in params)
        changed = sum(not torch.equal(p, prev) for p, prev in zip(params, snapshots))
        assert grad == changed == len(params) and all(torch.isfinite(p.grad).all() for p in params)
        counts.append((grad, changed, len(params)))
    assert [n for _, _, n in counts] == [16, 16, 16, 8, 10]
    print(entry.split('/')[0], method, epoch, mode, f'loss={loss:.8f}', '非零梯度/变化/总张量', counts)
    return before, loss, digest(model, classifier)


@torch.no_grad()
def mode_only(net, batch):
    model, classifier, _ = setup(COSMO, net, options(COSMO))
    original = digest(model, classifier)
    buffers = [(b, b.clone()) for m in (model, classifier) for b in m.buffers()]
    losses = []
    for e, c in [(True, False), (False, True), (True, False), (False, True)]:
        model.train(e)
        classifier.train(c)
        torch.manual_seed(314)
        logits, _, _ = classifier(*model.encoder(*batch[:2]))
        losses.append(nn.functional.cross_entropy(logits, batch[2]).item())
        for buf, initial in buffers:
            buf.copy_(initial)
        assert digest(model, classifier) == original
    assert losses[:2] == losses[2:] and abs(losses[0] - losses[1]) > 1e-5
    print('模式反例：无反传、无更新、每次还原缓冲区，E/C/E/C损失', losses)
    return original, losses[:2]


def figure15():
    path = verify.ROOT / 'paper' / 'clean' / 'Fig15.png'
    with Image.open(path) as image:
        assert image.size == (1494, 507)
        r, g, b = np.asarray(image.convert('RGB'), dtype=int).transpose(2, 0, 1)
    green = (g-r > 50) & (b-r > 30) & (g > b)
    # 仅图15(a)，用0和60刻度标定；排除居中的黑色误差棒。
    for x in [131, 231, 331, 431]:
        ys = np.flatnonzero(green[:, x-20:x+20].sum(1) > 24)
        assert abs(ys[-1]-352) <= 1
        print(f'图15(a)：x={x}，y={ys[0]}，约{(353-ys[0])*60/(353-93.5):.1f}%')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    verify.guard()
    sys.path.insert(0, str(verify.SOURCE))
    from Cosmo import cosmo_model_guide as net, data_pre, util
    from CMC import cmc_model, util as cmc_util
    torch.set_num_threads(1)
    figure15()
    schedule(util)
    batch = labeled_batch(data_pre)
    with patch.object(torch.cuda, 'is_available', return_value=False):
        initial, loss_pair = mode_only(net, batch)
        for epoch, loss in zip((4, 5), loss_pair):
            a = probe(COSMO, net, util, batch, epoch, 'iterative')
            b = probe(COSMO, net, util, batch, epoch, 'finetune')
            assert a == b and a[0] == initial and abs(a[1]-loss) < 1e-5
        print('T03：两处边界探测中，方法名不改变损失及整个模型更新前后状态哈希。')
        probe(CMC, cmc_model, cmc_util, batch, 4)
