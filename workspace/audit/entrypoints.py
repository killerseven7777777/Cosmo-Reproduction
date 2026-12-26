"""第六轮：按锁定README探测七个入口，不进入训练；只在内存中比较检查点和前向。"""
import ast
from contextlib import contextmanager, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import pickle
import runpy
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

import c2
from evaluation import DATA, PRE, ROWS, SUP, module, options
from recheck import isolated
import verify

P = ('--batch_size', '32', '--label_rate', '5', '--learning_rate', '0.01')
S = ('--batch_size', '16', '--label_rate', '5', '--learning_rate', '0.001')
CASES = {
    69: (PRE['Cosmo'], P),
    70: (SUP['Cosmo'], S+('--guide_flag', '1', '--method', 'iterative')),
    75: (PRE['CMC'], P), 76: (SUP['CMC'], S),
    82: (SUP['AttnSense'], S), 83: (SUP['DeepSense'], S),
    84: (SUP['IMU'], ('--modality', 'inertial')+S),
    85: (SUP['Skeleton'], ('--modality', 'skeleton')+S),
}


@contextmanager
def cwd(directory):
    saved = Path.cwd()
    try:
        os.chdir(directory)
        yield
    finally:
        os.chdir(saved)


class StopBeforeTraining(Exception):
    pass


@contextmanager
def isolate_imports(local):
    # 仅还原作者同名模块及日志占位，不回滚PyTorch的延迟导入和算子注册。
    keys = local | {'tensorboard_logger'}
    saved = {k: sys.modules.pop(k) for k in keys if k in sys.modules}
    try:
        yield
    finally:
        for key in keys:
            sys.modules.pop(key, None)
        sys.modules.update(saved)


def start(line, stub=False):
    path, args = CASES[line]
    entry = verify.SOURCE / path
    # 不导入其他入口缓存的同名util或data_pre。只给第二轮的日志接口占位。
    local = {p.stem for p in entry.parent.glob('*.py')}
    logger = SimpleNamespace(Logger=Mock(side_effect=StopBeforeTraining('Logger')))
    def forbid(*args, **kwargs):
        raise AssertionError('不应产生写入或迭代训练批次')
    with cwd(entry.parent), patch.object(sys, 'argv', [entry.name, *args]), \
            patch.object(sys, 'path', [str(entry.parent), *sys.path]), isolate_imports(local), \
            patch.object(os, 'makedirs') as mkdir, patch.object(torch, 'save', forbid), \
            patch.object(np, 'savetxt', forbid), patch.object(torch.utils.data.DataLoader, '__iter__', forbid), \
            redirect_stdout(io.StringIO()):
        if stub:
            sys.modules['tensorboard_logger'] = logger
        try:
            runpy.run_path(str(entry), run_name='__main__')
        except (ImportError, AttributeError, NameError, TypeError, FileNotFoundError, StopBeforeTraining) as e:
            frames = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename) == entry]
            at = frames[-1].lineno
            result = type(e).__name__, str(e).replace(str(entry.parent), '.'), at
        else:
            raise AssertionError('未在预期位置停止')
        if not stub:
            mkdir.assert_not_called()
        if line in (84, 85) and stub:
            logger.Logger.assert_called_once()
    print('占位' if stub else '本机', line, path, result)
    return result


def first_errors():
    # 本机快照实验：已有依赖、已有权重时不能沿用下面的“首错”。
    assert importlib.util.find_spec('tensorboard_logger') is None
    assert not (verify.SOURCE/'CMC/save').exists()
    assert set(p for p, _ in CASES.values()) == {p.relative_to(verify.SOURCE).as_posix()
                                                for p in verify.SOURCE.glob('*/*main*.py')}
    for line in CASES:
        kind, msg, at = start(line)
        if line == 70:
            assert (kind, at) == ('NameError', 142) and 'guide_flag' in msg
        elif line == 76:
            assert (kind, at) == ('FileNotFoundError', 143) and 'bsz_27' in msg
        else:
            assert kind == 'ModuleNotFoundError' and 'tensorboard_logger' in msg
    for line, expected in [(69, 'AttributeError'), (75, 'ImportError'), (82, 'TypeError'),
                           (83, 'TypeError'), (84, 'StopBeforeTraining'), (85, 'StopBeforeTraining')]:
        kind, msg, at = start(line, True)
        assert kind == expected and {69: 'trial', 75: 'TwoCropTransform', 82: 'str', 83: 'str',
                                     84: 'Logger', 85: 'Logger'}[line] in msg


def hidden_errors():
    net = module(SUP['Cosmo'], 'cosmo_model_guide')
    opt = options(SUP['Cosmo'], *CASES[70][1])
    fn = isolated(SUP['Cosmo'], 'set_model', MyUTDModelFeature=net.MyUTDModelFeature,
                  LinearClassifierAttn=net.LinearClassifierAttn, guide_flag=opt.guide_flag)
    verify.expect(TypeError, lambda: fn(opt), 'positional')
    verify.expect(NameError, net.Attn, 'guide')
    with patch.object(net, 'guide', 1, create=True):
        verify.expect(TypeError, net.Attn, 'positional')
    design = module(PRE['CMC'], 'cmc_design')
    cmc = module(PRE['CMC'], 'cmc_model')
    opt = options(PRE['CMC'], *P)
    deps = dict(MyUTDModelFeature=cmc.MyUTDModelFeature, CMCLoss=design.CMCLoss)
    for extra in ({}, {'ConFusionLoss': design.CMCLoss}):
        fn = isolated(PRE['CMC'], 'set_model', **deps, **extra)
        try:
            fn(opt)
        except NameError as e:
            assert 'ConFusionLoss' in str(e)
            last = traceback.extract_tb(e.__traceback__)[-1]
            print('R07/R08', Path(last.filename).name, last.lineno, str(e))
            assert last.lineno == (25 if extra else 152)
        else:
            raise AssertionError('未触发预期的名称错误')
    # 只执行原第一条savetxt语句，父目录不存在才试，不会改写任何已存在的结果。
    node = next(n for n in ast.walk(verify.tree(SUP['Cosmo'])) if isinstance(n, ast.Expr) and n.lineno == 350)
    expr = compile(ast.Module(body=[node], type_ignores=[]), SUP['Cosmo'], 'exec')
    with cwd(verify.SOURCE/'Cosmo'):
        assert not Path('record').exists()
        scope = dict(np=np, opt=options(SUP['Cosmo']), trial_id=0, confusion=np.zeros((27, 27)))
        verify.expect(FileNotFoundError, lambda: exec(expr, scope), 'record')
        assert not Path('record').exists()
    print('R05：构造参数、guide名称和父类调用分列；R04：首次写矩阵缺少父目录。')


def stage_loader(name):
    net = module(SUP[name], 'cosmo_model_guide' if name == 'Cosmo' else 'cmc_model')
    # 只隔离分类器，模型和载入分支均取原实现。
    fn = isolated(SUP[name], 'set_model', MyUTDModelFeature=net.MyUTDModelFeature,
                  LinearClassifierAttn=lambda **kw: nn.Identity(), guide_flag=1, cudnn=SimpleNamespace())
    return net, fn


def paths(name, fn):
    opt = options(SUP[name], *S)
    with patch.object(torch, 'load', side_effect=FileNotFoundError('内存截停')) as load:
        for batch in ('16', '27', '64'):
            verify.expect(FileNotFoundError, lambda: fn(options(SUP[name], '--batch_size', batch)), '内存截停')
    requests = {Path(c.args[0]) for c in load.call_args_list}
    assert len(requests) == 1
    target = requests.pop()
    print(name, '第二阶段请求', target.as_posix())
    for batch in (27, 32, 64):
        produced = Path(options(PRE[name], '--batch_size', str(batch)).save_folder)/'last.pth'
        assert (produced == target) == (batch == (32 if name == 'Cosmo' else 27))
        print(name, '第一阶段批量', batch, '路径相同', produced == target)
    return opt


def checkpoint(name):
    net, fn = stage_loader(name)
    opt = paths(name, fn)
    source = net.MyUTDModelFeature(1)
    util = module(PRE[name], 'util')
    pre = options(PRE[name], *P)
    optimizer = util.set_optimizer(pre, source)
    # 仅由本进程新建的内存流，保留原torch.load默认策略，不读取外部模型。
    raw_load = torch.load
    with io.BytesIO() as buf, redirect_stdout(io.StringIO()):
        util.save_model(source, optimizer, pre, 300, buf)
        buf.seek(0)
        with patch.object(torch, 'load', lambda path, **kw: raw_load(buf, **kw)):
            verify.expect(pickle.UnpicklingError, lambda: fn(opt), 'argparse.Namespace')
    print(name, 'C01：原save_model的完整内存包被本机默认加载器拒绝')
    state = source.state_dict()
    with io.BytesIO() as buf:
        torch.save({'model': state}, buf)
        buf.seek(0)
        with patch.object(torch, 'load', lambda path, **kw: raw_load(buf, **kw)):
            loaded, _, _ = fn(opt)
        assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in state.items())
    del loaded
    # 只在CPU模拟键名分支。DataParallel只包装encoder，两个head保持原名。
    parallel = nn.DataParallel
    def wrap(module):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            return parallel(module)
    for wrapped in (False, True):
        if wrapped:
            source.encoder = wrap(source.encoder)
        weights = source.state_dict()
        for devices in (0, 1, 2):
            with patch.object(torch.cuda, 'is_available', return_value=devices > 0), \
                    patch.object(torch.cuda, 'device_count', return_value=devices), \
                    patch.object(nn.Module, 'cuda', lambda self: self), patch.object(nn, 'DataParallel', wrap), \
                    patch.object(torch, 'load', return_value={'model': weights}):
                ok = devices == 1 or (devices == 2) == wrapped
                if not ok:
                    verify.expect(RuntimeError, lambda: fn(opt), 'Missing key')
                else:
                    model, _, _ = fn(opt)
                    normalized = {k.replace('module.', ''): v for k, v in model.state_dict().items()}
                    assert normalized.keys() == state.keys() and all(torch.equal(normalized[k], v) for k, v in state.items())
                    del model
                print(name, 'C02源包装', wrapped, '目标设备数分支', devices, '严格加载', ok)
    # 内容与路径是两件事：按对方的预训练模型创建状态，并保留不相符的实验元数据。
    other = 'CMC' if name == 'Cosmo' else 'Cosmo'
    foreign, _ = stage_loader(other)
    weights = foreign.MyUTDModelFeature(1).state_dict()
    packet = dict(model=weights, opt={'method': other, 'label_rate': 10}, epoch=1)
    with patch.object(torch, 'load', return_value=packet):
        model, _, _ = fn(opt)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in weights.items())
    print(name, '错误来源对照：', other, '随机初始状态也被接受，键数', len(weights))


def switches():
    assert importlib.util.find_spec('apex') is None
    for path in sorted({p for p, _ in CASES.values()}):
        opt = options(path, '--dataset', 'USC-HAR', '--warm')
        assert opt.dataset == 'USC-HAR' and opt.warm
        tree = verify.tree(path)
        calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
        assert 'warmup_learning_rate' not in calls
        util = module(path, 'util')
        dummy = SimpleNamespace(param_groups=[{}])
        schedule = []
        for warm in (False, True):
            flags = options(path, *(['--warm'] if warm else []))
            values = []
            for epoch in range(1, flags.epochs+1):
                util.adjust_learning_rate(flags, dummy, epoch)
                values.append(dummy.param_groups[0]['lr'])
            schedule.append(values)
        assert schedule[0] == schedule[1]
        if path.startswith('supervised-baselines'):
            assert len(values) == 300 and set(values) == {.001}
        # 截取真实首个读取请求，不伪造USC数组。
        data = module(path, 'data_pre')
        loader = isolated(path, 'set_loader', data=data)
        with patch.object(np, 'load', side_effect=StopBeforeTraining('首个数据路径')) as load:
            verify.expect(StopBeforeTraining, lambda: loader(opt), '首个数据路径')
            assert '../UTD-data/split-6-2/' in load.call_args.args[0]
        if hasattr(opt, 'syncBN'):
            assert not opt.syncBN
            opt.syncBN = True
            build = isolated(path, 'set_model', MyUTDmodel=Mock(), MyUTDModelFeature=Mock(), ConFusionLoss=Mock())
            verify.expect(NameError, lambda: build(opt), 'apex')
        print(path, 'USC标识仍请求UTD；warm不改变逐轮学习率；含syncBN选项', hasattr(opt, 'syncBN'))
    a = options(PRE['CMC'])
    b = options(PRE['CMC'], '--method', 'ConFusion')
    assert a.save_folder != b.save_folder
    for fn in verify.tree(PRE['CMC']).body:
        if isinstance(fn, ast.FunctionDef) and fn.name in ('train', 'set_model'):
            assert 'opt.method' not in ast.unparse(fn)
    # 用原代码的参数和分类头检查三类子集的Top-5失败，第四类也同理。
    path = SUP['IMU']
    data = module(path, 'data_pre')
    with cwd(verify.SOURCE/Path(path).parent), redirect_stdout(io.StringIO()):
        train, test = isolated(path, 'set_loader', data=data)(options(path, '--num_class', '3'))
    assert sorted(train.dataset.labels.tolist()) == [0, 1, 2] and len(test.dataset) == 24
    net = module(path, 'single_model').MyUTDmodel(1, 3, 'inertial').eval()
    x, y = train.collate_fn(list(train.dataset))
    with torch.no_grad():
        scores = net(x)
    assert scores.shape == (3, 3)
    util = module(path, 'util')
    verify.expect(RuntimeError, lambda: util.accuracy(scores, y, (1, 5)), 'out of range')
    print('C03/L10：前三类，3条监督、24条测试，三列输出请求Top-5失败。')


def get_batch(data, rate, size, flag):
    original = np.load
    def read(filename):
        key, sensor = Path(filename).stem.rsplit('_', 1)
        assert sensor in ('inertial', 'skeleton') and ROWS[key]['published_group'] != 'test'
        field = 'imu_path' if sensor == 'inertial' else 'skeleton_path'
        target = DATA/ROWS[key][field]
        if rate == 5:
            assert (verify.SOURCE/'Cosmo'/filename).resolve() == target
        return original(target, allow_pickle=False)
    n = rate//5 if flag == 1 else 20-rate//5
    with patch.object(np, 'load', read), redirect_stdout(io.StringIO()):
        dataset = data.Multimodal_dataset(*data.load_data(27, np.full(27, n), flag, rate))
    loader = torch.utils.data.DataLoader(dataset, batch_size=size, shuffle=True)
    batches = list(loader.batch_sampler)
    assert len(dataset) == 27*n and len(batches[-1]) == 1
    return [loader.collate_fn([dataset[i] for i in part])[:2] for part in (batches[-1], batches[0][:2])]


def bn_failure(name, block, forward):
    touched = []
    def watch(m, args):
        touched.append(tuple(args[0].shape))
    handles = [m.register_forward_pre_hook(watch) for m in block.modules() if isinstance(m, nn.BatchNorm1d)]
    try:
        verify.expect(ValueError, forward, 'more than 1 value')
    finally:
        for h in handles:
            h.remove()
    assert touched == [(1, 1280)]
    print(name, '单条训练态首个BN1d', touched)


@torch.no_grad()
def tail_batches():
    data = module(PRE['Cosmo'], 'data_pre')
    one, two = get_batch(data, 5, 32, 3)
    for name in PRE:
        net, _ = stage_loader(name)
        pre = net.MyUTDModelFeature(1).train()
        assert pre(*two)[0].shape == (2, 128)
        bn_failure(name+'预训练5%', pre, lambda: pre(*one))
        assert pre.eval()(*one)[0].shape == (1, 128)
    one, two = get_batch(data, 15, 16, 1)
    for name, path in SUP.items():
        if name in PRE:
            net, _ = stage_loader(name)
            enc = net.MyUTDModelFeature(1)
            if name == 'Cosmo':
                # 复用C2原属性夹具。执行原train的模式选择语句，不执行训练循环。
                with patch.object(net, 'Attn', return_value=c2.attention_fixture(net, 1)):
                    model = net.LinearClassifierAttn(27, 1)
                fn = next(f for f in verify.tree(path).body if isinstance(f, ast.FunctionDef) and f.name == 'train')
                mode = compile(ast.Module(body=[fn.body[1]], type_ignores=[]), path, 'exec')
                for epoch in range(1, 6):
                    exec(mode, dict(model=enc, classifier=model, epoch=epoch, opt=options(path)))
                    assert model.training == (epoch == 5)
                    if epoch < 5:
                        assert model(*enc.encoder(*one))[0].shape == (1, 27)
            else:
                model = net.LinearClassifierAttn(27)
            def forward(inputs):
                return model(*enc.encoder(*inputs))[0]
        else:
            net = module(path, Path(path).stem.split('_main')[0]+'_model')
            if name in ('IMU', 'Skeleton'):
                model = net.MyUTDmodel(1, 27, 'inertial' if name == 'IMU' else 'skeleton')
                def forward(inputs):
                    return model(inputs[int(name == 'Skeleton')])
            else:
                model = net.MyUTDmodel(1, 27)
                def forward(inputs):
                    result = model(*inputs)
                    return result[0] if isinstance(result, tuple) else result
        assert model.training and forward(two).shape == (2, 27)
        bn_failure(name+'监督15%', model, lambda: forward(one))
        model.eval()
        assert forward(one).shape == (1, 27)


if __name__ == '__main__':
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('需要启用断言，禁用字节码写入')
    verify.guard()
    torch.manual_seed(147)
    torch.set_num_threads(2)
    with patch.object(torch.cuda, 'is_available', return_value=False):
        first_errors()
        hidden_errors()
        for method in PRE:
            checkpoint(method)
        switches()
        tail_batches()
