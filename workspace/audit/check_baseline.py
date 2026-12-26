"""只读核对《论文口径实现基线》Markdown表格与CSV一致性、60条台账全覆盖及六项完成标准。"""
from collections import Counter
import csv
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
LEDGER_CSV = HERE / "问题台账.csv"
BASELINE_CSV = HERE / "论文口径实现基线.csv"
BASELINE_MD = HERE / "论文口径实现基线.md"

EXPECTED_HEADERS = [
    "编号",
    "主题",
    "论文依据",
    "状态",
    "论文口径",
    "主实现",
    "分歧或对照",
    "本地补充假设",
    "验收证据",
]
VALID_STATES = {"论文明确", "论文歧义", "仅代码出现", "工程修复", "材料不足"}
PENDING_IDS = {"R10", "C05", "C07", "C08", "R02"}


def read_csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        header = next(reader)
        rows = list(reader)
    return header, rows


def extract_md_baseline_rows(md_text: str):
    hdr = "|" + "|".join(EXPECTED_HEADERS) + "|"
    lines = md_text.splitlines()
    collected = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == hdr:
            assert i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"), f"Malformed separator at line {i+2}"
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                assert len(cells) == len(EXPECTED_HEADERS), (i + 1, len(cells), cells[:2])
                collected.append(cells)
                i += 1
        else:
            i += 1
    return collected


def main():
    if not __debug__:
        raise RuntimeError("需要启用断言")

    with LEDGER_CSV.open(encoding="utf-8", newline="") as f:
        ledger_ids = [r["编号"] for r in csv.DictReader(f)]
    assert len(ledger_ids) == 60, len(ledger_ids)

    csv_hdr, csv_rows = read_csv_rows(BASELINE_CSV)
    assert csv_hdr == EXPECTED_HEADERS, csv_hdr

    md_text = BASELINE_MD.read_text(encoding="utf-8")
    md_rows = extract_md_baseline_rows(md_text)
    assert csv_rows == md_rows, f"CSV ({len(csv_rows)}) vs MD ({len(md_rows)}) mismatch"

    ids = [r[0] for r in csv_rows]
    assert len(ids) == len(set(ids)), "存在重复编号"
    missing_ledger = sorted(set(ledger_ids) - set(ids))
    assert not missing_ledger, f"遗漏原台账编号: {missing_ledger}"
    assert PENDING_IDS.issubset(ids), f"遗漏待裁决项: {PENDING_IDS - set(ids)}"

    extra_ids = [x for x in ids if x not in set(ledger_ids)]
    assert all(re.fullmatch(r"(C0[78]|B0[1-7])", x) for x in extra_ids), f"非预期新增编号: {extra_ids}"

    for row in csv_rows:
        rec = dict(zip(EXPECTED_HEADERS, row))
        rid = rec["编号"]
        assert all(v and v.strip() for v in rec.values()), f"存在空字段: {rid}"
        assert rec["状态"] in VALID_STATES, (rid, rec["状态"])
        assert rec["主实现"].strip() not in ("按代码", "同代码", "沿用代码"), f"禁止用'按代码'代替论文判断: {rid}"

        # 完成标准1：均有论文依据或明确“未说明”
        basis = rec["论文依据"]
        has_paper_loc = any(tok in basis for tok in ("页", "§", "式(", "图", "表"))
        assert has_paper_loc or "未说明" in basis, f"论文依据既无定位又未写明未说明: {rid}"

        # 完成标准2：论文明确项必有具体页码和章节/公式/图表定位
        if rec["状态"] == "论文明确":
            assert "页" in basis and any(tok in basis for tok in ("§", "式(", "图", "表")), (
                f"论文明确项缺少精确页码或章节/公式/图表定位: {rid} -> {basis}"
            )

        # 完成标准3：论文歧义项至少有两种可区分配对配置
        if rec["状态"] == "论文歧义":
            branch = rec["分歧或对照"]
            assert ("vs" in branch or "配对" in branch) and len(branch) >= 16, (
                f"论文歧义项缺少配对分歧定义: {rid} -> {branch}"
            )

        # 完成标准4：仅代码出现项均未自动进入V1主实现
        if rec["状态"] == "仅代码出现":
            assert ("不进入V1" in rec["主实现"]) or ("不自动进入V1" in rec["主实现"]), (
                f"仅代码出现项未明确排除出V1主实现: {rid} -> {rec['主实现']}"
            )

    # 核对第5、6、7节必备结构与四份签核清单
    required_headings = [
        "## 5. 待裁决事项专项核对与建议结论",
        "## 6. 争议项配对设计与共同控制条件",
        "### 7.1 `V1` 主实现白名单",
        "### 7.2 `V2` 分歧与代码对照清单",
        "### 7.3 `V3` 组件因果消融清单",
        "### 7.4 禁止修改与实验红线清单",
    ]
    for h in required_headings:
        assert h in md_text, f"缺少章节标题: {h}"

    sec5 = md_text.split("## 5. ", 1)[1].split("## 6. ", 1)[0]
    for pid in PENDING_IDS:
        assert f"`{pid}`" in sec5, f"第5节未单独核对待裁决项: {pid}"

    counts = Counter(r[3] for r in csv_rows)
    assert f"A类｜论文明确还原项（共{counts['论文明确']}项" in md_text, "7.1 A类计数与表格状态不一致"
    assert f"B类｜纯工程修复项（共{counts['工程修复']}项" in md_text, "7.1 B类计数与表格状态不一致"
    for st in VALID_STATES:
        assert f"{st} **{counts[st]}** 项" in md_text, f"第4节状态统计不一致: {st}"
    print(f"PASS: 论文口径实现基线MD与CSV逐格一致，共 {len(csv_rows)} 项（60原台账 + 2候选增号 + 7闭环项）。")
    print("状态统计:", dict(counts))
    print("新增编号:", extra_ids)


if __name__ == "__main__":
    main()
