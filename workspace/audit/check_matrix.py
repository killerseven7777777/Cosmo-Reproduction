"""只读核对六轮证据矩阵、交接统计和分包范围；不调用模型或训练代码。"""
from collections import Counter
import csv
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
SUMMARY = HERE / '六轮审计汇总与复核交接.md'


def read(name):
    with (HERE / name).open(encoding='utf-8', newline='') as src:
        rows = list(csv.DictReader(src))
    assert all(None not in r and all(v and v.strip() for v in r.values()) for r in rows), name
    by_id = {r['编号']: r for r in rows}
    assert len(by_id) == len(rows) == 60, name
    return by_id


def expand(text):
    for span in text.split('、'):
        first, _, last = span.partition('至')
        if not last:
            yield first
        else:
            assert first[0] == last[0] and int(first[1:]) < int(last[1:]), span
            for n in range(int(first[1:]), int(last[1:])+1):
                yield f'{first[0]}{n:02}'


def table(text, header):
    body = text.split('|'+header+'|', 1)[1].split('\n\n', 1)[0]
    return [line.strip('|').split('|') for line in body.splitlines()[2:]]


def main():
    ledger, initial, matrix = map(read, ('问题台账.csv', '逐条复核.csv', '六轮证据矩阵.csv'))
    assert ledger.keys() == initial.keys() == matrix.keys()
    for key, row in matrix.items():
        assert row['六轮判定'] == initial[key]['本机首轮判定'], key
        for item in row['复查材料'].split(';'):
            assert (HERE/item).is_file(), (key, item)
        name, section = row['报告定位'].split('#')
        heading = section + '. ' if section.isdigit() else section
        assert any(s.startswith('## '+heading) for s in (HERE/name).read_text(encoding='utf-8').splitlines()), key

    summary = SUMMARY.read_text(encoding='utf-8')
    verdicts = ['确认', '限定成立', '待证', '排除']
    for group, *cells in table(summary, '唯一主处理方向'):
        counts = Counter(r['六轮判定'] for r in matrix.values() if group in ('合计', r['建议处理']))
        assert [*(counts[k] for k in verdicts), sum(counts.values())] == list(map(int, cells)), group
    evidence = Counter(r['主证据'] for r in matrix.values())
    assert evidence == {k: int(n) for k, n, _ in table(summary, '主证据')}
    env = Counter(r['原环境复查'] for r in matrix.values())
    assert env == {k: int(n) for k, n in re.findall(r'\*\*(入口|局部|非必需)(\d+)条', summary)}
    for header in ('方向', '建议分包'):
        seen = []
        for row in table(summary, header):
            if header == '方向':
                group, n = row[0].split('，')
                ids = list(expand(row[1]))
                assert all(matrix[k]['建议处理'] == group for k in ids), group
                n = n.removesuffix('条')
            else:
                n, ids = row[1], list(expand(row[2]))
            assert len(ids) == int(n), row
            seen.extend(ids)
        assert sorted(seen) == sorted(ledger), header
    print('60项与原台账及首轮判定一致；报告章节与本地材料均存在。')
    print('处理方向与独立复核分包各覆盖60项，无重复或遗漏。')
    for key in ('六轮判定', '主证据', '建议处理', '原环境复查'):
        print(key, dict(Counter(r[key] for r in matrix.values())))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('需要启用断言')
    main()
