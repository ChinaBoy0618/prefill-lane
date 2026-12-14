# Minimal CI test that validates the repo structure itself (no GPU needed).
# Hardware-dependent tests (needle, concurrency) need a live engine — see
# docs/acceptance.md.

import importlib.util
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


def test_patch_data_files_wellformed():
    failures = []
    for f in sorted((REPO / "patches").glob("*_patch_data.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            failures.append(f"{f.name}: load error {e}")
            continue
        anchors = getattr(mod, "ANCHORS", None)
        if anchors is None:
            failures.append(f"{f.name}: no ANCHORS list")
            continue
        for i, (old, new) in enumerate(anchors):
            if not old:
                failures.append(f"{f.name}[{i}]: empty old")
            if old == new:
                failures.append(f"{f.name}[{i}]: old == new")
    assert not failures, "\n".join(failures)


def test_src_files_carry_spdx():
    for p in (REPO / "src").rglob("*.py"):
        head = p.read_text(encoding="utf-8")[:400]
        assert "SPDX-License-Identifier" in head, f"{p} missing SPDX header"


def test_docs_exist():
    for name in ("README.md", "LICENSE", "NOTICE"):
        assert (REPO / name).is_file()
    for name in ("design.md", "bug-ledger.md", "acceptance.md"):
        assert (REPO / "docs" / name).is_file(), f"docs/{name} missing"


def test_patcher_loads():
    spec = importlib.util.spec_from_file_location(
        "apply_patches", REPO / "patches" / "apply_patches.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.apply)
    assert callable(mod.load_anchors)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
