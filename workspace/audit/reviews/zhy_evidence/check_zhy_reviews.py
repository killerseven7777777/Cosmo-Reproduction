"""Automated read-only validator for zhy's Stage 0.5 independent review reports.

Verifies:
1. Exact 60/60 unique coverage of all stable IDs from 六轮证据矩阵.csv (plus 候选甲 & 候选乙).
2. Exact package ownership alignment with 六轮审计汇总与复核交接.md Section 5.
3. Presence of all 11 mandatory Section-5 review fields for every item.
4. Existence of all referenced zhy_evidence/ files on disk.
5. Exact cross-tabulation of zhy verdicts & actions vs 六轮证据矩阵.csv.
"""
from collections import Counter
import csv
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[4]
AUDIT_DIR = ROOT / "workspace" / "audit"
REVIEWS_DIR = AUDIT_DIR / "reviews"

PKG_FILES = {
    "核心组件与因果": REVIEWS_DIR / "zhy_pkg1_core.md",
    "数据与评测": REVIEWS_DIR / "zhy_pkg2_data_eval.md",
    "入口与兼容": REVIEWS_DIR / "zhy_pkg3_entrypoints_compat.md",
    "配置与材料": REVIEWS_DIR / "zhy_pkg4_config_materials.md",
}

REQUIRED_FIELDS = [
    "编号",
    "复核者代号",
    "日期",
    "核对的提交和环境",
    "原始位置",
    "是否隔离及隔离内容",
    "实际观察或反例",
    "独立判定",
    "证据路径",
    "与现有结论的分歧",
    "建议处理",
]


def load_matrix():
    with (AUDIT_DIR / "六轮证据矩阵.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    matrix = {r["编号"]: r for r in rows}
    assert len(matrix) == len(rows) == 60, "Expected 60 unique matrix IDs"
    return matrix


def expected_packages():
    # Reuse the handoff table and the same ID range parser as the matrix check.
    sys.path.insert(0, str(AUDIT_DIR))
    try:
        from check_matrix import SUMMARY, expand, table
    finally:
        sys.path.pop(0)
    expected = {}
    for name, count, spans, _ in table(SUMMARY.read_text(encoding="utf-8"), "建议分包"):
        ids = set(expand(spans))
        assert name not in expected and len(ids) == int(count), (name, spans)
        expected[name] = ids
    assert expected.keys() == PKG_FILES.keys(), expected.keys()
    expected["入口与兼容"].update(("候选甲", "候选乙"))
    return expected


def extract_sections(md_path):
    """Extract ### item sections and their field values."""
    text = md_path.read_text(encoding="utf-8")
    # Match ### headings like "### T01", "### 3.1 `D07`", "### 未编号候选甲..."
    pattern = re.compile(r"^###\s+(?:[\d.]+\s+)?(?:未编号)?`?([A-Z]\d{2}|候选[甲乙])`?.*$", re.M)
    matches = list(pattern.finditer(text))
    sections = {}
    for idx, m in enumerate(matches):
        key = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        # Truncate at next ## heading if any
        body = text[start:end]
        next_h2 = re.search(r"^##\s+", body, re.M)
        if next_h2:
            body = body[: next_h2.start()]
        assert key not in sections, f"Duplicate section {key} in {md_path.name}"
        sections[key] = body
    return sections


def parse_fields(body):
    """Parse bullet or table fields from section body."""
    found = {}
    for field in REQUIRED_FIELDS:
        pat = re.escape(field) + (r"(?:与是否增号)?" if field == "建议处理" else "") + r"(?:（[^）]*）|\([^)]*\))?"
        # Match bullet "- **字段**：value" or "| **字段** | value |" or "| 字段 | value |"
        m_bul = re.search(rf"^\s*[-*]\s*\*\*{pat}\*\*\s*[：:]\s*(.*)$", body, re.M)
        m_tbl = re.search(rf"^\s*\|\s*(?:\*\*)?{pat}(?:\*\*)?\s*\|\s*(.+?)\s*\|$", body, re.M)
        if m_bul:
            val = m_bul.group(1).strip()
            if not val:
                # Multi-line nested bullet list directly under this field
                tail = body[m_bul.end():]
                lines = []
                for ln in tail.splitlines()[1:]:
                    if re.match(r"^\s*[-*]\s*\*\*", ln):
                        break
                    if ln.strip():
                        lines.append(ln.strip())
                val = " ".join(lines)
            found[field] = val
        elif m_tbl:
            found[field] = m_tbl.group(1).strip()
    return found


def normalize_verdict(raw):
    for v in ("确认", "限定成立", "待证", "排除"):
        if v in raw:
            return v
    raise ValueError(f"Unrecognized verdict: {raw}")


def normalize_action(raw):
    for a in ("运行修复", "训练语义修复", "方法重建", "无需修复"):
        if a in raw:
            return a
    raise ValueError(f"Unrecognized action: {raw}")


def main():
    if not __debug__:
        raise RuntimeError("需要启用断言")
    matrix = load_matrix()
    expected = expected_packages()
    all_items = {}
    missing_fields = {}
    evidence_paths = set()

    for pkg_name, path in PKG_FILES.items():
        assert path.is_file(), f"Missing report: {path}"
        txt = path.read_text(encoding="utf-8")
        for ref in re.findall(r"workspace/audit/reviews/zhy_evidence/[A-Za-z0-9_.\-]+", txt):
            evidence_paths.add(ref)
        secs = extract_sections(path)
        wanted = expected[pkg_name]
        assert secs.keys() == wanted, (
            f"{pkg_name} ({path.name}): missing={sorted(wanted - secs.keys())}, "
            f"unexpected={sorted(secs.keys() - wanted)}"
        )
        for key, body in secs.items():
            assert key not in all_items, f"Duplicate item across packages: {key}"
            fields = parse_fields(body)
            declared = fields.get("编号", "").split("（", 1)[0].strip("` ")
            assert declared == key, f"{path.name}: heading {key}, declared ID {declared!r}"
            miss = [f for f in REQUIRED_FIELDS if f not in fields or not fields[f]]
            if miss:
                missing_fields[key] = miss
            all_items[key] = {
                "pkg": pkg_name,
                "file": path.name,
                "verdict": normalize_verdict(fields["独立判定"]) if "独立判定" in fields else None,
                "action": normalize_action(fields["建议处理"]) if "建议处理" in fields else None,
                "raw_verdict": fields.get("独立判定", ""),
                "raw_action": fields.get("建议处理", ""),
                "raw_diff": fields.get("与现有结论的分歧", ""),
            }

    stable_found = {k for k in all_items if re.fullmatch(r"[A-Z]\d{2}", k)}
    cand_found = {k for k in all_items if k.startswith("候选")}

    missing_ids = sorted(set(matrix.keys()) - stable_found)
    extra_ids = sorted(stable_found - set(matrix.keys()))
    assert not missing_ids, f"Missing stable IDs: {missing_ids}"
    assert not extra_ids, f"Extra stable IDs: {extra_ids}"
    assert cand_found == {"候选甲", "候选乙"}, f"Candidates mismatch: {cand_found}"
    assert not missing_fields, f"Missing required fields: {missing_fields}"

    missing_evidence = sorted(p for p in evidence_paths if not (ROOT / p).is_file())
    assert not missing_evidence, f"Referenced evidence files missing: {missing_evidence}"

    # Cross-tabulate against matrix
    verdict_diffs = []
    action_diffs = []
    for k in sorted(matrix.keys()):
        m_v = matrix[k]["六轮判定"]
        m_a = matrix[k]["建议处理"]
        z_v = all_items[k]["verdict"]
        z_a = all_items[k]["action"]
        if z_v != m_v:
            verdict_diffs.append((k, m_v, z_v))
        if z_a != m_a:
            action_diffs.append((k, m_a, z_a))

    z_verdicts = Counter(all_items[k]["verdict"] for k in matrix)
    z_actions = Counter(all_items[k]["action"] for k in matrix)
    z_cross = Counter((all_items[k]["action"], all_items[k]["verdict"]) for k in matrix)
    pkg_counts = Counter(all_items[k]["pkg"] for k in matrix)

    print("PASS: 60/60 stable IDs + 2/2 candidates verified, 0 missing fields, all evidence files exist.")
    print("Package counts (stable 60):", dict(pkg_counts))
    print("zhy verdicts (60):", dict(z_verdicts))
    print("zhy actions (60):", dict(z_actions))
    print("Verdict divergences vs matrix:", verdict_diffs)
    print("Action divergences vs matrix:", action_diffs)
    print("Candidates:", {k: (all_items[k]["verdict"], all_items[k]["action"]) for k in sorted(cand_found)})
    print("Verified evidence files:", len(evidence_paths), sorted(evidence_paths))
    print("Action x Verdict cross-tab:")
    for act in ("运行修复", "训练语义修复", "方法重建", "无需修复"):
        row = {v: z_cross[(act, v)] for v in ("确认", "限定成立", "待证", "排除")}
        print(f"  {act}: {row} total={sum(row.values())}")


if __name__ == "__main__":
    main()
