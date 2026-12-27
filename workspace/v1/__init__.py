"""Cosmo V1 paper-aligned controlled implementation package."""
from .provenance import (
    BASELINE_SIGNOFF_COMMIT,
    REPO_ROOT,
    SPLITS_ROOT,
    UPSTREAM_COMMIT,
    UTD_DATA_ROOT,
    V0_SOURCE_ROOT,
    V1_ROOT,
    WORKSPACE_ROOT,
    assert_inside_workspace,
    get_code_version,
    verify_readonly_boundaries,
)

__all__ = [
    "BASELINE_SIGNOFF_COMMIT",
    "REPO_ROOT",
    "SPLITS_ROOT",
    "UPSTREAM_COMMIT",
    "UTD_DATA_ROOT",
    "V0_SOURCE_ROOT",
    "V1_ROOT",
    "WORKSPACE_ROOT",
    "assert_inside_workspace",
    "get_code_version",
    "verify_readonly_boundaries",
]
