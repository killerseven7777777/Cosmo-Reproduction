"""核验发布版归一化常数。仅作来源核查，不生成训练配置或验证集。"""

import ast
import csv
from collections import Counter

import numpy as np

from build_splits import DATA, OUT, SOURCE, check, write_csv


CHANNELS = ('imu_acc', 'imu_gyro', 'skeleton_x', 'skeleton_y', 'skeleton_z')


def published_stats(model):
    source = SOURCE / model / 'data_pre.py'
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    values = {stmt.targets[0].id: ast.literal_eval(stmt.value) for stmt in tree.body
              if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
              and stmt.targets[0].id.startswith(('MEAN_OF_', 'STD_OF_'))}
    return np.array([values[f'{key}_OF_IMU'] + values[f'{key}_OF_SKELETON']
                     for key in ('MEAN', 'STD')]).T


def main():
    with (OUT / 'utd_records.csv').open(encoding='utf-8', newline='') as src:
        rows = list(csv.DictReader(src))
    check(len({r['sample_id'] for r in rows}) == len(rows) == 861, '记录不完整或重复')
    train = np.array([r['subject'] in {'s1', 's2', 's3', 's4', 's5', 's6'} for r in rows])
    check(train.sum() == 646 and all(t == (r['published_group'] != 'test') for t, r in zip(train, rows)),
          '训练侧与发布划分不符')
    remaining = Counter(r['action'] for r in rows if r['published_group'] == 'unlabel')
    check(len(remaining) == 27 and min(remaining.values()) >= 20, '每类预留验证样本的数量不足')
    published = published_stats('Cosmo')
    for model in ('CMC', 'supervised-baselines'):
        check(np.array_equal(published, published_stats(model)), f'{model}发布常数不同')
    imu = np.stack([np.load(DATA / r['imu_path'], allow_pickle=False) for r in rows])
    skeleton = np.stack([np.load(DATA / r['skeleton_path'], allow_pickle=False) for r in rows])
    check(imu.shape == (861, 120, 6) and skeleton.shape == (861, 20, 3, 40), '模态数据形状异常')
    channels = [imu[:, :, :3], imu[:, :, 3:]] + [skeleton[:, :, i, :] for i in range(3)]

    def stats(mask):
        return np.array([(x.mean(), x.std(ddof=0)) for x in (channel[mask] for channel in channels)])

    full, training = stats(slice(None)), stats(train)
    headings = ['channel', 'statistic', 'published', 'all_861', 'train_pool_646',
                'abs_diff_all', 'abs_diff_train_pool']
    result = []
    for i, channel in enumerate(CHANNELS):
        for j, stat in enumerate(('mean', 'std')):
            a, b, c = (float(arr[i, j]) for arr in (published, full, training))
            result.append((channel, stat, a, b, c, abs(a - b), abs(a - c)))
    write_csv('normalization_audit.csv', headings, result)
    for name, values in [('all_861', full), ('train_pool_646', training)]:
        delta = np.abs(values - published)
        print(f'{name}: {np.count_nonzero(delta <= 1e-12)}/10 match (atol=1e-12); max abs diff={delta.max():.16g}')
    print('Unlabeled candidates left per class after sampling 19:', dict(Counter(n - 19 for n in remaining.values())))


if __name__ == '__main__':
    main()
