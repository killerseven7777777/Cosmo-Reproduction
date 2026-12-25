"""核对发布包，生成配对记录索引与28组受试者划分。只读原始数据，不分配新的训练标签。"""

import ast
import csv
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = WORKSPACE.parent / 'Cosmo' / 'sample-code-UTD'
DATA = SOURCE / 'UTD-data' / 'split-6-2'
OUT = WORKSPACE / 'splits'
SUBJECTS = set(range(1, 9))
PUBLISHED_TEST = {7, 8}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index_modality(modality):
    records = {}
    for path in DATA.rglob(f'*_{modality}.npy'):
        name = path.stem.removesuffix('_' + modality)
        match = re.fullmatch(r'a(\d+)_s(\d+)_t(\d+)', name)
        check(match and path.parent.name == modality, f'记录路径异常：{path}')
        key = tuple(map(int, match.groups()))
        check(key not in records, f'重复记录：{name}')
        records[key] = path
    return records


def published_labels(script):
    tree = ast.parse(script.read_text(encoding='utf-8-sig'))
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'label_rate == 5':
            for line in node.body:
                if isinstance(line, ast.Assign) and ast.unparse(line.targets[0]) == 'label_file_name':
                    ids = ast.literal_eval(line.value)
                    check(len(ids) == len(set(ids)) == 27, f'5%名单异常：{script}')
                    return set(ids)
    raise ValueError(f'没有找到5%名单：{script}')


def write_csv(name, header, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as dst:
        writer = csv.writer(dst, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def subjects(ids):
    return ';'.join(f's{i}' for i in sorted(ids))


def main():
    imu = index_modality('inertial')
    skeleton = index_modality('skeleton')
    check(imu.keys() == skeleton.keys(), 'IMU与骨架记录不匹配')
    expected = {(a, s, t) for a in range(1, 28) for s in SUBJECTS for t in range(1, 5)}
    missing = {(8, 1, 4), (23, 6, 4), (27, 8, 4)}
    check(set(imu) == expected - missing, '记录范围与作者发布快照不符')
    records, labels = [], set()
    for key in sorted(imu):
        a, s, t = key
        name = f'a{a}_s{s}_t{t}'
        group = imu[key].parent.parent.name
        check(imu[key].parent.parent == skeleton[key].parent.parent, f'分组不一致：{name}')
        check(group in {'label', 'unlabel', 'test'} and (group == 'test') == (s in PUBLISHED_TEST), name)
        if group == 'label':
            labels.add(name)
        records.append((name, a, f's{s}', t, group, imu[key].relative_to(DATA).as_posix(),
                        skeleton[key].relative_to(DATA).as_posix()))
    for model in ['Cosmo', 'CMC', 'supervised-baselines']:
        check(labels == published_labels(SOURCE / model / 'data_pre.py'), f'{model}的5%名单与磁盘不符')
    check(len({name.split('_')[0] for name in labels}) == 27, '标签未覆盖全部动作')
    folds, coverage = [], Counter()
    for pair in combinations(sorted(SUBJECTS), 2):
        test = set(pair)
        train = SUBJECTS - test
        counts = Counter(a for a, s, _ in imu if s in train)
        check(len(counts) == 27 and min(counts.values()) >= 20, f'{pair}训练侧数量不足')
        test_n = sum(s in test for _, s, _ in imu)
        folds.append((f's{pair[0]}_s{pair[1]}', subjects(train), subjects(test),
                      len(imu) - test_n, test_n, int(test == PUBLISHED_TEST)))
        coverage.update(test)
    check(len(folds) == 28 and set(coverage.values()) == {7}, '受试者覆盖不平衡')
    OUT.mkdir(exist_ok=True)
    write_csv('utd_records.csv', ['sample_id', 'action', 'subject', 'trial', 'published_group',
                                  'imu_path', 'skeleton_path'], records)
    write_csv('leave_two_out.csv', ['split_id', 'train_subjects', 'test_subjects', 'train_pool_n',
                                    'test_n', 'published_split'], folds)
    print(f'{len(records)}对记录；{len(labels)}个原版标签；{len(folds)}组；测试量分布：{dict(Counter(r[4] for r in folds))}')


if __name__ == '__main__':
    main()
