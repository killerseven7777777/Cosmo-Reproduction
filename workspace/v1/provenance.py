"""Provenance metadata and read-only boundary guards for Cosmo V1."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
from typing import Dict, List


V1_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = V1_ROOT.parent
REPO_ROOT = WORKSPACE_ROOT.parent

V0_COSMO_ROOT = REPO_ROOT / "Cosmo"
V0_SOURCE_ROOT = V0_COSMO_ROOT / "sample-code-UTD"
UTD_DATA_ROOT = V0_SOURCE_ROOT / "UTD-data" / "split-6-2"
SPLITS_ROOT = WORKSPACE_ROOT / "splits"
AUDIT_ROOT = WORKSPACE_ROOT / "audit"
SOURCE_MANIFEST_CSV = AUDIT_ROOT / "source_manifest.csv"
PAPER_PDF = REPO_ROOT / "paper" / "Cosmo-mobicom22-final.pdf"

UPSTREAM_REPO_URL = "https://github.com/xmouyang/Cosmo"
UPSTREAM_COMMIT = "7f6d849743b68d5b326834dea53c6b203b8a55f5"
EARLY_UPSTREAM_COMMIT = "0221e282e2178c6ecf428c194f5f23a2037be90"
INITIAL_LOCK_COMMIT = "76a0d1527a6f7ab6eea6f8df1d9ad53f7ad27615"
BASELINE_SIGNOFF_COMMIT = "16d128c6ff63b532cb4a0484d1c73021926f9f3e"
EXPECTED_PAPER_SHA256 = "004eac2685e8b8705f1d2a091c1163aba845a97c6fa3c38f352b389cb0290cb3"

READONLY_RELATIVE_PATHS = (
    "Cosmo",
    "data",
    "paper",
    "MEMORY.md",
    "workspace/audit/问题台账.csv",
    "workspace/audit/逐条复核.csv",
    "workspace/audit/六轮证据矩阵.csv",
    "workspace/audit/source_manifest.csv",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def assert_inside_workspace(target: Path) -> Path:
    resolved = target.resolve()
    ws = WORKSPACE_ROOT.resolve()
    try:
        resolved.relative_to(ws)
    except ValueError as exc:
        raise PermissionError(
            f"Write path {resolved} violates workspace boundary ({ws})."
        ) from exc
    for ro_rel in READONLY_RELATIVE_PATHS:
        ro_abs = (REPO_ROOT / ro_rel).resolve()
        if resolved == ro_abs or ro_abs in resolved.parents:
            raise PermissionError(
                f"Write path {resolved} targets read-only asset ({ro_abs})."
            )
    return resolved


def verify_readonly_boundaries(check_git: bool = True) -> Dict[str, object]:
    """Verify V0 source files, paper PDF, and read-only git paths remain untouched."""
    if not SOURCE_MANIFEST_CSV.is_file():
        raise FileNotFoundError(f"Missing source manifest: {SOURCE_MANIFEST_CSV}")

    checked_files = 0
    with SOURCE_MANIFEST_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = row["file"]
            fpath = REPO_ROOT / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing locked V0 file: {fpath}")
            raw = fpath.read_bytes()
            actual_sha256 = hashlib.sha256(raw).hexdigest()
            if actual_sha256 != row["working_copy_sha256"]:
                # Allow LF/CRLF normalization check against locked git blob SHA-1
                lf_blob = git_blob_sha1(raw.replace(b"\r\n", b"\n"))
                raw_blob = git_blob_sha1(raw)
                if row["upstream_7f6d849_blob"] not in (lf_blob, raw_blob):
                    raise RuntimeError(
                        f"Read-only V0 file modified: {rel} "
                        f"(sha256={actual_sha256}, expected={row['working_copy_sha256']})"
                    )
            checked_files += 1

    if checked_files != 22:
        raise RuntimeError(f"Expected 22 locked V0 entries, found {checked_files}")

    if not PAPER_PDF.is_file():
        raise FileNotFoundError(f"Missing locked paper PDF: {PAPER_PDF}")
    paper_sha = sha256_file(PAPER_PDF)
    if paper_sha != EXPECTED_PAPER_SHA256:
        raise RuntimeError(
            f"Paper PDF hash mismatch: {paper_sha} != {EXPECTED_PAPER_SHA256}"
        )

    git_violations: List[str] = []
    if check_git and (REPO_ROOT / ".git").exists():
        cmd = ["git", "-c", "core.quotepath=false", "status", "--porcelain", "--"] + list(
            READONLY_RELATIVE_PATHS
        )
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_violations = [
                line.strip() for line in proc.stdout.splitlines() if line.strip()
            ]
            raise RuntimeError(
                f"Read-only boundary violated in git working tree: {git_violations}"
            )

    return {
        "upstream_repo": UPSTREAM_REPO_URL,
        "upstream_commit": UPSTREAM_COMMIT,
        "baseline_signoff_commit": BASELINE_SIGNOFF_COMMIT,
        "checked_v0_files": checked_files,
        "paper_sha256": paper_sha,
        "git_readonly_clean": len(git_violations) == 0,
    }


def get_code_version() -> Dict[str, object]:
    """Return current git commit hash, branch, and workspace dirty status."""
    info: Dict[str, object] = {
        "upstream_commit": UPSTREAM_COMMIT,
        "baseline_signoff_commit": BASELINE_SIGNOFF_COMMIT,
        "git_commit": "unknown",
        "git_branch": "unknown",
        "git_dirty": False,
    }
    if not (REPO_ROOT / ".git").exists():
        return info

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )
    if head.returncode == 0:
        info["git_commit"] = head.stdout.strip()

    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )
    if branch.returncode == 0:
        info["git_branch"] = branch.stdout.strip()

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )
    if status.returncode == 0:
        info["git_dirty"] = bool(status.stdout.strip())
    return info


if __name__ == "__main__":
    summary = verify_readonly_boundaries(check_git=True)
    version = get_code_version()
    print("PASS: V0 read-only boundaries and upstream provenance verified.")
    print("Provenance:", summary)
    print("Version:", version)
