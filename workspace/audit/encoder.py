"""D03/D05、图15(b)左图：用同一批记录跟踪原始模型的前向，测试候选距离的可比性。"""
import ast
import hashlib
import sys
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

import c2
import verify


def entrypoints():
    for name, second in [('Cosmo', c2.COSMO), ('CMC', c2.CMC)]:
        for path, funcs in [(name+'/main_con.py', ['train']), (second, ['train', 'validate'])]:
            for fn in verify.tree(path).body:
                if not isinstance(fn, ast.FunctionDef) or fn.name not in funcs:
                    continue
                calls = [(ast.unparse(n.func), n.lineno) for n in ast.walk(fn) if isinstance(n, ast.Call)]
                steps = sorted((line, f) for f, line in calls if f in ('model', 'model.encoder', 'classifier'))
                assert [f for _, f in steps] == (['model'] if path != second else ['model.encoder', 'classifier'])
                print(path, fn.name, steps)
    for file in verify.SOURCE.glob('*/*.py'):
        names = [ast.unparse(n.func).lower() for n in ast.walk(verify.tree(file.relative_to(verify.SOURCE)))
                 if isinstance(n, ast.Call)]
        assert not any('distance' in key or 'cosine_similarity' in key or 'cdist' in key for key in names)


@contextmanager
def trace(**modules):
    seen = {}
    def capture(key):
        def hook(_, args, output):
            assert key not in seen, key
            seen[key] = (args, output)
        return hook
    handles = [module.register_forward_hook(capture(k)) for k, module in modules.items()]
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def check_gru(name, seq, gru, conv, weights=None):
    assert (gru.batch_first, gru.num_layers, gru.hidden_size) == (True, 2, 120)
    blocks = []
    for i, y in enumerate(conv):
        assert y.shape[1:] in [(16, 118, 4), (16, 24, 7, 1)]
        block = y.flatten(2)
        if weights is not None:
            block = block * weights[i][:, None, None]
        blocks.append(block)
    # 逐元素而非只看形状：GRU第k步输入整个由第k个卷积通道的展平结果构成。
    assert torch.equal(seq[0][0], torch.cat(blocks, dim=2))
    assert seq[1][0].shape == (len(conv[0]), 16, 120)
    print(name, 'CNN', [tuple(y.shape) for y in conv], '→GRU', tuple(seq[0][0].shape), '→', tuple(seq[1][0].shape))


def cosine(a, b):
    return (1-F.cosine_similarity(a.double(), b.double(), dim=1)).mean().item()


def attention_basis(clf, conv, result, u, v):
    # 对骨架降维坐标整体取反，并让打分器首层按新坐标读入。不是改变质量先验。
    old = c2.digest(clf)
    reduce = clf.attn.reduce_d2
    score = clf.attn.weight[0]
    w = score.weight.clone()
    w[:, 1280:] *= -1
    remap = {'attn.reduce_d2.weight': -reduce.weight, 'attn.reduce_d2.bias': -reduce.bias,
             'attn.weight.0.weight': w}
    with trace(u=clf.attn.reduce_d1, v=reduce, score=score) as seen:
        other = torch.func.functional_call(clf, remap, conv)
    assert c2.digest(clf) == old
    assert torch.equal(seen['u'][1], u) and torch.equal(seen['v'][1], -v)
    assert torch.equal(seen['score'][1], score(torch.cat((u, v), dim=1)))
    assert all(torch.equal(x, y) for x, y in zip(result, other))
    before, after = cosine(u, v), cosine(seen['u'][1], seen['v'][1])
    assert abs(before+after-2) < 1e-12 and abs(before-after) > 1e-4
    print('Cosmo：骨架降维坐标取反并补偿，权重和logits逐元素不变，1280维余弦距离', before, '→', after)


def two_stage(name, entry, net, inputs):
    model, clf, _ = c2.setup(entry, net, c2.options(entry))
    model.eval()
    clf.eval()
    assert not any(isinstance(m, nn.RNNBase) for m in model.modules())
    assert not any('gru' in k for k in model.state_dict())
    assert len([k for k in clf.state_dict() if k.startswith('gru.')]) == 8
    attn = clf.attn
    watch = dict(encoder=model.encoder, h1=model.head_1, h2=model.head_2,
                 u=attn.reduce_d1, v=attn.reduce_d2, attn=attn, gru=clf.gru)
    with trace(**watch) as first:
        p, q = model(*inputs)
    assert list(first) == ['encoder', 'h1', 'h2']
    assert p.shape == q.shape == (16, 128)
    assert all(torch.allclose(z.norm(dim=1), torch.ones(16), atol=1e-6) for z in (p, q))
    with trace(**watch) as second:
        conv = model.encoder(*inputs)
        logits, a, b = clf(*conv)
    assert list(second) == ['encoder', 'u', 'v', 'attn', 'gru']
    assert all(torch.equal(x, y) for x, y in zip(first['encoder'][1], conv))
    assert logits.shape == (16, 27)
    check_gru(name, second['gru'], clf.gru, conv, [a, b])
    # 另用3条，避免批大小16恰与通道数相同导致轴解释混淆。
    with trace(gru=clf.gru) as short:
        small = model.encoder(*(x[:3] for x in inputs))
        _, a3, b3 = clf(*small)
    check_gru(name+'短批', short['gru'], clf.gru, small, [a3, b3])
    left, right = [t.flatten(1) for t in conv]
    assert (left.shape[1], right.shape[1]) == (7552, 2688)
    verify.expect(RuntimeError, lambda: cosine(left, right), 'must match')
    u, v = second['u'][1], second['v'][1]
    assert u.shape == v.shape == (16, 1280)
    if entry == c2.COSMO:
        attention_basis(clf, conv, (logits, a, b), u, v)
    # 单独调用已保留的两头作为只读探针，不是原监督前向的一部分。
    aux = [F.normalize(head(z), dim=1) for head, z in ((model.head_1, left), (model.head_2, right))]
    assert torch.equal(aux[0], p) and torch.equal(aux[1], q)
    print(name, '调用次序', list(first), list(second), '另行调用投影头逐元素相同')
    print(name, '候选1−cos均值（非论文实测）：128维投影', cosine(p, q), '1280维注意力降维', cosine(u, v))


def fused_baseline(name, cls, inputs):
    torch.manual_seed(147)
    model = cls(1, 27).eval()
    with trace(imu=model.imu_cnn_layers.features, skel=model.skeleton_cnn_layers.features, gru=model.gru) as seen:
        result = model(*inputs)
    weights = result[1:] if isinstance(result, tuple) else None
    assert (weights is not None) == (name == 'AttnSense')
    check_gru(name, seen['gru'], model.gru, [seen['imu'][1], seen['skel'][1]], weights)


def single_baselines(cls, inputs):
    torch.manual_seed(147)
    hidden = []
    for modality, data in zip(('inertial', 'skeleton'), inputs):
        model = cls(1, 27, modality).double().eval()
        block = model.cnn_layers
        with trace(conv=block.features, gru=block.gru, fc=block.classifier[0]) as seen:
            logits = model(data.double())
        check_gru(modality, seen['gru'], block.gru, [seen['conv'][1]])
        hidden.append(seen['fc'][0][0])
        assert torch.equal(hidden[-1], seen['gru'][1][0].flatten(1))
    # 单独的反例：对骨架分支末层GRU隐藏单元统一倒序，同时补偿后续线性层。
    # 只传递临时参数映射，不改模型文件、输入记录、原模型参数或IMU分支。
    state = model.state_dict()
    old = c2.digest(model)
    perm = torch.arange(119, -1, -1)
    rows = torch.cat([perm + k*120 for k in range(3)])
    changed = {}
    for part in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'):
        key = 'cnn_layers.gru.' + part + '_l1'
        value = state[key][rows]
        changed[key] = value[:, perm] if part == 'weight_hh' else value
    key = 'cnn_layers.classifier.0.weight'
    changed[key] = state[key].view(-1, 16, 120)[:, :, perm].reshape_as(state[key])
    with trace(fc=block.classifier[0]) as test:
        other = torch.func.functional_call(model, changed, (data.double(),))
    new_hidden = test['fc'][0][0]
    assert torch.allclose(new_hidden, hidden[1].view(-1, 16, 120)[:, :, perm].flatten(1), atol=1e-12, rtol=0)
    assert c2.digest(model) == old
    error = (other-logits).abs().max().item()
    assert error < 1e-12 and torch.equal(other.argmax(1), logits.argmax(1))
    before, after = cosine(*hidden), cosine(hidden[0], new_hidden)
    assert abs(before-after) > 1e-4
    print('SingleModal：重排骨架隐藏单元前后，logits最大绝对差', error, '两路1920维余弦距离', before, '→', after)


@torch.no_grad()
def main():
    verify.guard()
    paper = verify.ROOT / 'paper' / 'Cosmo-mobicom22-final.pdf'
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == '004eac2685e8b8705f1d2a091c1163aba845a97c6fa3c38f352b389cb0290cb3'
    entrypoints()
    torch.set_num_threads(1)
    sys.path.insert(0, str(verify.SOURCE))
    sys.path.insert(0, str(verify.SOURCE / 'supervised-baselines'))
    from Cosmo import cosmo_model_guide, data_pre
    from CMC import cmc_model
    import attnsense_model, deepsense_model, single_model
    inputs = c2.labeled_batch(data_pre)[:2]
    two_stage('Cosmo', c2.COSMO, cosmo_model_guide, inputs)
    two_stage('CMC', c2.CMC, cmc_model, inputs)
    fused_baseline('DeepSense', deepsense_model.MyUTDmodel, inputs)
    fused_baseline('AttnSense', attnsense_model.MyUTDmodel, inputs)
    single_baselines(single_model.MyUTDmodel, inputs)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    main()
