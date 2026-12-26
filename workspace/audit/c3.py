"""C3只读审计：从论文PDF量取图15(b)，核对引导范围、权重去向与注意力打分。"""
import ast
import hashlib
import io
import sys

import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

import c2
import verify

PAPER = verify.ROOT / 'paper' / 'Cosmo-mobicom22-final.pdf'
ACTIONS = ('swipe_left', 'arm_cross', 'draw_x', 'boxing', 'tennis_swing',
           'push', 'pickup_throw', 'jog', 'sit2stand', 'stand2sit')


def tick_centers(black, x):
    mask = black[120:1046, x:x+8].sum(1) > 5
    spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return 120 + spans.mean(1) - .5


def figure15():
    assert hashlib.sha256(PAPER.read_bytes()).hexdigest() == (
        '004eac2685e8b8705f1d2a091c1163aba845a97c6fa3c38f352b389cb0290cb3')
    with fitz.open(PAPER) as pdf:
        ref, = [item[0] for item in pdf[10].get_images() if item[2:4] == (3437, 1572)]
        with Image.open(io.BytesIO(pdf.extract_image(ref)['image'])) as image:
            rgb = np.array(image.convert('RGB'))
    black = (rgb < 80).all(2)
    right = tick_centers(black, 3128)
    left = tick_centers(black, 1896)
    assert right.tolist() == [281, 432, 583, 734, 885, 1036]
    assert left.tolist() == [174, 605, 1036]
    print('图15(b)内嵌图对象', ref, '右轴0.8至0.3', right, '左轴100/50/0', left)
    # 数据区内，圆点的最大内切圆半径明显大于虚线的半线宽。排除左图和右图图例。
    blue = (rgb[345:980, 1912:3120] == [31, 119, 180]).all(2)
    y, x = np.where(distance_transform_edt(blue) > 14)
    order = x.argsort()
    x, y = x[order]+1912, y[order]+345
    assert len(x) == 10 and np.all((np.diff(x) >= 113) & (np.diff(x) <= 114))
    weights = .3 + .5 * (right[-1] - y) / (right[-1] - right[0])
    assert abs(weights[ACTIONS.index('push')] - .722) < .001
    for action, col, row, w in zip(ACTIONS, x, y, weights):
        # 左、右柱分别取中心附近19列；排除左上角色块，保留图例下仍可见的浅橙色。
        bars = []
        for offset in (-20, 20):
            r, g, b = rgb[:1035, col+offset-9:col+offset+10].astype(int).transpose(2, 0, 1)
            color = ((g-r > 60) & (g-b > 15)) if offset < 0 else ((r-g > 18) & (g-b > 4))
            start = 500 if col < 2150 else 150
            top = start + np.flatnonzero(color[start:].sum(1) >= 9)[0]
            bars.append(100 * (left[-1] - top) / (left[-1] - left[0]))
        print(f'{action:13} ({col},{row}) IMU≈{bars[0]:.1f}% 骨架≈{bars[1]:.1f}% 骨架权重≈{w:.4f}')
    return weights


def bounds(net, w):
    # 末层Tanh与二分类Softmax给出的闭包界，不要求有限输入恰好取到端点。
    low = 1 / (1 + np.exp(2))
    high = 1 - low
    raw = torch.tensor([[high, low], [low, high]], dtype=torch.float32)
    ends = net.weight_revise(raw)[:, 1].numpy()
    assert np.allclose(ends, .56 + .2*np.array([low, high]))
    err = .002  # 约3个像素；假设性敏感度检查，不是统计置信区间。
    below = [name for name, v in zip(ACTIONS, w) if v+err < ends[0]]
    assert below == ['swipe_left', 'arm_cross', 'tennis_swing', 'sit2stand', 'stand2sit']
    assert (w+err < .56).sum() == 5 and (w+err < .5).sum() == 3
    assert np.max(w)+err < ends[1] and (w-err >= ends[0]).sum() == 5
    span = np.ptp(w)
    assert span - 2*err > .2 > .2*(high-low)
    print('P01：默认界', ends, '低于下界', below)
    print(f'图上跨度≈{span:.6f}，固定先验下λ=0.8的最大跨度≈{.2*(high-low):.6f}')
    print('保留Tanh，按中心读数估算λ必要上限：任意共同先验', 1-span/(high-low),
          '骨架先验0.7', min((w.min()-low)/(.7-low), (high-w.max())/(high-.7)))
    # 反向可达性检查，只构造合法分数，不拟合网络、不改变原修正函数。
    for lam in (0., .5):
        s = (w - lam*.7)/(1-lam)
        assert np.all((s > low) & (s < high))
        delta = torch.from_numpy(np.log(s/(1-s)))
        logits = torch.stack([-delta/2, delta/2], 1)
        assert logits.abs().max() < 1
        back = (1-lam)*logits.softmax(1)[:, 1] + lam*.7
        assert np.allclose(back.numpy(), w, atol=1e-12, rtol=0)
        print(f'仅按式(7)反算，λ={lam}时所需的原始均值范围≈[{s.min():.4f},{s.max():.4f}]')


def code_path():
    files = sorted(verify.SOURCE.glob('*/*.py'))
    assert len(files) == 20
    for path in files:
        source = path.read_text(encoding='utf-8').lower()
        assert not any(token in source for token in ('hopkins', 'silhouette', 'kmeans', 'k_means'))
    nodes = [n for n in ast.walk(verify.tree(c2.COSMO))
             if isinstance(n, ast.Name) and n.id in ('weight1', 'weight2')]
    assert len(nodes) == 4 and all(isinstance(n.ctx, ast.Store) for n in nodes)
    assert {n.lineno for n in nodes} == {201, 258}
    print('D01：20份源码中未检出指定聚类关键字；监督入口两处解包权重，未读取。')


@torch.no_grad()
def forward_checks(net, batch):
    # 同C2，仅隔离R03/R05；不做优化器更新、无预训练权重、无测试集。
    model, classifier, _ = c2.setup(c2.COSMO, net, c2.options(c2.COSMO))
    model.eval()
    classifier.eval()
    attn = classifier.attn
    assert isinstance(attn.weight[-1], torch.nn.Tanh)
    z1, z2 = [z.view(len(z), 16, -1) for z in model.encoder(*batch[:2])]
    assert z1.shape[2] == 472 and z2.shape[2] == 168
    captured = []
    handle = attn.register_forward_hook(lambda m, args, out: captured.append(out))
    try:
        _, imu, guided = classifier(z1, z2)
        attn.guide_flag = 0
        _, _, raw = classifier(z1, z2)
    finally:
        handle.remove()
    fused, a, b = captured[0]
    assert torch.equal(imu, a) and torch.equal(guided, b)
    assert torch.equal(fused[:, :, :472], z1*imu[:, None, None])
    assert torch.equal(fused[:, :, 472:], z2*guided[:, None, None])
    assert torch.allclose(imu+guided, torch.ones_like(imu))
    assert torch.allclose(guided, .56+.2*raw) and torch.all(guided > imu)
    print('式(7)/(9)：16条融合特征和返回值逐项吻合；原始/修正范围',
          [(float(x.min()), float(x.max())) for x in (raw, guided)])
    # 式(5)–(6)若各模态独立打分，则二路log赔率为两个单模态函数之差，混合差分应为0。
    # 直接捕获Softmax前的两分数，以双精度、评估态排除小批统计量的耦合。
    attn.double()
    scores = []
    handle = attn.weight.register_forward_hook(lambda m, args, out: scores.append(out))
    try:
        for i in (0, 1):
            for j in (0, 1):
                attn(z1[i:i+1].double(), z2[j:j+1].double())
    finally:
        handle.remove()
    values = torch.cat(scores)
    gap = (values[:, 1]-values[:, 0]).reshape(2, 2)
    # 对照：分别只取固定另一侧时的两组单模态分数，差分应消去。
    def mixed(a):
        return a[0, 0]-a[0, 1]-a[1, 0]+a[1, 1]
    separate = values[:2, 1][None, :] - values[::2, 0][:, None]
    assert abs(mixed(separate).item()) < 1e-14
    interaction = mixed(gap)
    print('D04：四对输入的分数差', gap.tolist(), '混合差分', interaction.item())
    assert abs(interaction.item()) > 1e-10


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    verify.guard()
    sys.path.insert(0, str(verify.SOURCE))
    from Cosmo import cosmo_model_guide, data_pre
    torch.set_num_threads(1)
    code_path()
    bounds(cosmo_model_guide, figure15())
    forward_checks(cosmo_model_guide, c2.labeled_batch(data_pre))
