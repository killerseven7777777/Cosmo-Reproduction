"""修复前补充检查：只读原件，证据编号对应问题台账；不表示已跑过完整训练。"""
import argparse
import ast
import contextlib
import io
import math
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

import verify


SOURCE = verify.SOURCE



def coverage():
    from collections import Counter
    ledger = verify.read_csv(verify.HERE / '问题台账.csv')
    reviewed = verify.read_csv(verify.HERE / '逐条复核.csv')
    assert len(ledger) == len(reviewed) == 60
    assert {r['编号'] for r in reviewed} == {r['编号'] for r in ledger}
    assert all(None not in row and all(row.values()) for row in reviewed)
    print('首轮判定：', dict(Counter(row['本机首轮判定'] for row in reviewed)))


def isolated(path, name, **deps):
    node = next(f for f in verify.tree(path).body if isinstance(f, ast.FunctionDef) and f.name == name)
    scope = dict(np=np, torch=torch, argparse=argparse, os=os, math=math, **deps)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


def innovations():
    from Cosmo import cosmo_design as design, cosmo_model_guide as model
    from CMC import cmc_design
    x, y = torch.eye(3, dtype=torch.float64)[:2], torch.eye(3, dtype=torch.float64)[1:]
    outputs = []
    for seed in [0, 7, 147]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        outputs.append(design.FeatureConstructor(x, y, 9))
    assert all(torch.equal(z, outputs[0]) for z in outputs)
    assert torch.allclose(outputs[0][0, :, 0], torch.arange(1, 10, dtype=x.dtype) / 10)
    assert torch.isnan(design.ConFusionLoss()(design.FeatureConstructor(x, y, 1)))
    assert design.FeatureConstructor(x, y, 11)[0, -1, 1] < 0
    assert cmc_design.FeatureConstructor(x, y, 9).shape[1] == 2
    print('D02/C04/C05: 3 seeds, same 9 weights; P=1 NaN, P=11 negative; CMC P=9 -> 2')
    for n, p in [(2, 3), (3, 9), (5, 2)]:
        features = torch.randn(n, p, 7, dtype=torch.float64, requires_grad=True)
        vectors = F.normalize(features, dim=2).reshape(n*p, 7)
        sim = vectors @ vectors.T / 0.07
        idx = torch.arange(n*p)
        # 逐锚点按论文式(4)计算，不复用发布版的视图排序与掩码。
        ref = sum(torch.logsumexp(sim[i, idx != i], dim=0) -
                  sim[i, (idx != i) & (idx // p == i // p)].mean() for i in range(n*p))
        actual = design.ConFusionLoss()(features)
        assert torch.allclose(actual, ref/(n*p), atol=1e-10, rtol=1e-10)
        g1 = torch.autograd.grad(actual, features)[0]
        g2 = torch.autograd.grad(ref/(n*p), features)[0]
        error = (g1 - g2).abs().max().item()
        assert error < 1e-10
        print(f'D06: N={n} P={p} sum/mean={float(ref.detach()/actual.detach()):.6f} grad max diff={error:.3g}')
    # 仅调用未改写的forward，替身注入可控评分，隔离构造器R05。
    from types import SimpleNamespace
    scores = torch.stack([torch.linspace(-1, 1, 101), torch.linspace(1, -1, 101)], dim=1)
    stub = SimpleNamespace(reduce_d1=lambda v: v, reduce_d2=lambda v: v,
                           weight=lambda v: scores, guide_flag=1)
    z = torch.ones(101, 16, 1)
    fusion, imu, skel = model.Attn.forward(stub, z, z)
    stub.guide_flag = 0
    _, _, raw = model.Attn.forward(stub, z, z)
    assert torch.allclose(skel, 0.56+0.2*raw) and torch.all(skel > imu)
    assert torch.equal(fusion[:, 0, 1], skel) and torch.any(raw < 0.5)
    print('D01/P01: 101 score pairs; guided >0.5:', int((skel > 0.5).sum()), 'unguided <0.5:', int((raw < 0.5).sum()))
    for path in ('Cosmo/cosmo_model_guide.py', 'CMC/cmc_model.py'):
        classes = {c.name: ast.unparse(c) for c in verify.tree(path).body if isinstance(c, ast.ClassDef)}
        assert 'nn.GRU(' in classes['LinearClassifierAttn'] and 'nn.GRU(' not in classes['Encoder']
        assert 'nn.GRU(' not in classes['MyUTDModelFeature']
    print('D05: both GRUs belong to LinearClassifierAttn')


def entrypoints():
    from CMC import util as cmc_util
    from Cosmo import util
    path = 'Cosmo/main_con.py'
    with patch.object(sys, 'argv', ['audit']), patch.object(os, 'makedirs', side_effect=AssertionError):
        verify.expect(AttributeError, isolated(path, 'parse_option'), 'trial')
    verify.expect(NameError, lambda: isolated('Cosmo/main_linear_iterative.py', 'set_model',
                  MyUTDModelFeature=lambda **kw: None, LinearClassifierAttn=lambda **kw: None)(
                  argparse.Namespace(num_class=27, guide_flag=1)), 'guide_flag')
    with patch.dict(sys.modules, {'util': cmc_util}):
        node = next(n for n in verify.tree('CMC/main_con.py').body if isinstance(n, ast.ImportFrom)
                    and any(a.name == 'TwoCropTransform' for a in n.names))
        verify.expect(ImportError, lambda: exec(compile(ast.Module(body=[node], type_ignores=[]),
                      'CMC/main_con.py', 'exec'), {}), 'TwoCropTransform')
    verify.expect(NameError, lambda: isolated('CMC/main_con.py', 'set_model',
                  MyUTDModelFeature=lambda **kw: None)(argparse.Namespace(temp=.07)), 'ConFusionLoss')
    print('R01/R03/R06/R07: isolated parse, name lookup and import failures confirmed')
    files = sorted(SOURCE.glob('*/*main*.py'))
    assert len(files) == 7
    for file in files:
        module = verify.tree(file.relative_to(SOURCE))
        funcs = {f.name: ast.unparse(f) for f in module.body if isinstance(f, ast.FunctionDef)}
        calls = [ast.unparse(n.func) for n in ast.walk(module) if isinstance(n, ast.Call)]
        assert 'warmup_learning_rate' not in calls
        assert 'data.load_data' in funcs['set_loader'] and 'opt.dataset' not in funcs['set_loader']
        if file.name == 'main_con.py':
            assert 'opt.method' not in funcs['train'] and 'opt.method' not in funcs['set_model']
            continue
        assert 'test_dataset' in funcs['set_loader'] and 'val_loader' in funcs['set_loader']
        assert 'if val_acc > best_acc' in funcs['main'] and 'val_F1score' in funcs['main']
        assert funcs['main'].count('mean accuracy:') == 3
        assert 'topk=(1, 5)' in funcs['validate']
        if file.name.startswith('main_linear'):
            assert 'save_model' not in calls and 'torch.save' not in calls
            assert 'opt.method' not in funcs['train']
        else:
            assert 'last.pth' in funcs['main'] and 'trial_id' not in funcs['parse_option']
    verify.expect(RuntimeError, lambda: util.accuracy(torch.eye(3), torch.arange(3), (1, 5)), 'out of range')
    print('T03/T07/T08/T10/T11/T12/E02/E04/C03: 7 entrypoints scanned; top-5 on 3 classes failed')
    buf = io.BytesIO()
    torch.save({'opt': argparse.Namespace(epochs=300)}, buf)
    buf.seek(0)
    try:
        torch.load(buf, map_location='cpu')
    except pickle.UnpicklingError as e:
        assert 'argparse.Namespace' in str(e)
        print('C01: default loader rejected Namespace')
    else:
        print('C01: not reproduced on this version')
    plain = torch.nn.Linear(2, 1)
    with patch.object(torch.cuda, 'is_available', return_value=False):
        wrapped = torch.nn.DataParallel(torch.nn.Linear(2, 1))
    verify.expect(RuntimeError, lambda: plain.load_state_dict(wrapped.state_dict()), 'Missing key')
    verify.expect(RuntimeError, lambda: wrapped.load_state_dict(plain.state_dict()), 'Missing key')
    print('C02: wrapped/plain strict state loading failed both ways (CPU simulation)')


def samples():
    from Cosmo import data_pre as data
    from collections import Counter
    rows = verify.read_csv(verify.HERE.parent / 'splits/utd_records.csv')
    assert len(rows) == 861 and sum(r['published_group'] == 'test' for r in rows) == 215
    with zipfile.ZipFile(SOURCE.parent / 'UTD-data.zip') as archive:
        names = [n for n in archive.namelist() if n.endswith('.npy') and '__MACOSX' not in n]
        assert len(names) == 1722
        assert {n.split('/')[3] for n in names if '/train/' in n} == {'label-27-5-percent'}
        assert all(archive.read(n) == (SOURCE / n).read_bytes() for n in names)
    path = SOURCE / 'UTD-data' / 'split-6-2'
    original = np.load
    lookup = {Path(r[k]).name: path/r[k] for r in rows for k in ('imu_path', 'skeleton_path')}
    assert len(lookup) == 1722
    def redirect(filename):
        return original(lookup[Path(filename).name], allow_pickle=False)
    groups = {}
    with patch.object(np, 'load', redirect), contextlib.redirect_stdout(io.StringIO()):
        for rate in (5, 10, 15, 20, 30, 40):
            seen = set()
            def collect(filename):
                seen.add(Path(filename).stem.rsplit('_', 1)[0])
                return redirect(filename)
            with patch.object(np, 'load', collect):
                _, _, y = data.load_data(27, np.full(27, rate), 1, rate)
            assert len(seen) == len(y) == rate//5 * 27
            assert set(Counter(y).values()) == {rate//5}
            groups[rate] = seen
        verify.expect(UnboundLocalError, lambda: data.load_class_data_single('inertial', 0, 1, 25), 'label_file_name')
    assert len(groups[5] & groups[10]) == 2
    print('T09/C06/P03/P04/L02/L05/X01: 1722 files; redirected label counts', [len(g) for g in groups.values()])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    verify.guard()
    coverage()
    sys.path.insert(0, str(SOURCE))
    torch.set_num_threads(2)
    innovations()
    entrypoints()
    samples()
