#!/usr/bin/env python3
"""Split tests/ into shards and check that the shards ran the whole suite.

CI keeps the job name "test (3.12)" as the summary. The shard jobs run the
files. Each test file is in one shard. The summary fails when a shard result
is missing, a test failed, or the number run is not the number collected.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Verbose pytest: "2 tests collected" or "collected 2 items".
# Quiet pytest (--collect-only -q, which CI uses): "tests/test_a.py: 2".
_COLLECTED_LINE = re.compile(r"(?m)^(?:(\d+) tests? collected|collected (\d+) items?)\b")
# pytest --collect-only -q prints "tests/test_a.py: 12" and no total line.
_FILE_COUNT = re.compile(r"(?m)^.+\.py:\s+(\d+)\s*$")


def list_test_files(root: Path) -> list[Path]:
    base = root / "tests"
    files = [
        p
        for p in base.rglob("*.py")
        if p.is_file() and (p.name.startswith("test_") or p.name.endswith("_test.py"))
    ]
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    return files


def assign(files: list[Path], root: Path, shards: int) -> list[list[str]]:
    """Put the largest files on the lightest shard. Paths are relative."""
    if shards < 1:
        raise ValueError("shards must be >= 1")
    sized = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        sized.append((path.stat().st_size, rel))
    sized.sort(key=lambda item: (-item[0], item[1]))
    groups: list[list[str]] = [[] for _ in range(shards)]
    loads = [0] * shards
    for size, rel in sized:
        index = min(range(shards), key=lambda i: (loads[i], i))
        groups[index].append(rel)
        loads[index] += size
    for group in groups:
        group.sort()
    return groups


def collected_count(text: str) -> int:
    verbose = [int(a or b) for a, b in _COLLECTED_LINE.findall(text)]
    if verbose:
        return verbose[-1]
    file_counts = [int(n) for n in _FILE_COUNT.findall(text)]
    if file_counts:
        return sum(file_counts)
    # pytest 8 --collect-only -q prints one node id per line and no total.
    nodes = [line for line in text.splitlines() if ".py::" in line]
    if nodes:
        return len(nodes)
    raise ValueError("no pytest collected count")


def junit_totals(path: Path) -> tuple[int, int, int]:
    root = ET.parse(path).getroot()
    nodes = [root] if root.tag == "testsuite" else root.findall("testsuite")
    tests = failures = errors = 0
    for node in nodes:
        tests += int(node.attrib.get("tests", "0"))
        failures += int(node.attrib.get("failures", "0"))
        errors += int(node.attrib.get("errors", "0"))
    return tests, failures, errors


def check_shards(directory: Path, shards: int, collected: int) -> str | None:
    xmls = sorted(directory.glob("*/shard-results.xml"))
    if len(xmls) != shards:
        return f"found {len(xmls)} shard results, want {shards}"
    tests = failures = errors = 0
    for xml in xmls:
        part_tests, part_failures, part_errors = junit_totals(xml)
        tests += part_tests
        failures += part_failures
        errors += part_errors
    if failures or errors:
        return f"failures={failures} errors={errors}"
    if tests == 0 or tests != collected:
        return f"ran {tests} tests, collected {collected}"
    print(f"TESTS ran={tests} collected={collected} failures=0 errors=0")
    return None


# Measured on run 51483918222. They share one file, so file sharding ran them
# in series and that shard took 7m47s. Each one is pinned to another shard.
SLOW_ADMIN = (
    "tests/test_admin_api.py::test_routing_metadata_never_lists_a_normalized_join_key",
    "tests/test_admin_api.py::test_routing_metadata_pages_and_filters_server_side",
    "tests/test_admin_api.py::test_routing_metadata_reports_effective_values_and_their_layers",
)
SLOW_FILE = "tests/test_admin_api.py"


def shard_args(groups: list[list[str]]) -> list[list[str]]:
    """Pytest args for each shard. The slow admin calls are not run with their file."""
    if len(groups) < len(SLOW_ADMIN) + 1 or not any(SLOW_FILE in group for group in groups):
        return [list(group) for group in groups]
    owner = next(i for i, group in enumerate(groups) if SLOW_FILE in group)
    pin_at = [i for i in range(len(groups)) if i != owner][: len(SLOW_ADMIN)]
    args: list[list[str]] = []
    for i, group in enumerate(groups):
        tokens = list(group)
        if i == owner:
            tokens = [f"--deselect={node}" for node in SLOW_ADMIN] + tokens
        for node, shard in zip(SLOW_ADMIN, pin_at, strict=True):
            if shard == i:
                tokens.append(node)
        args.append(tokens)
    return args


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _cmd_paths(args: argparse.Namespace) -> int:
    groups = assign(list_test_files(_repo_root()), _repo_root(), args.shards)
    if args.shard < 0 or args.shard >= args.shards:
        print(f"shard {args.shard} is outside 0..{args.shards - 1}", file=sys.stderr)
        return 2
    paths = shard_args(groups)[args.shard]
    if not paths:
        print(f"shard {args.shard} has no test files", file=sys.stderr)
        return 2
    print("\n".join(paths))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        collected = collected_count(Path(args.collected).read_text(encoding="utf-8"))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    problem = check_shards(Path(args.results), args.shards, collected)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    paths = sub.add_parser("paths", help="print the test files for one shard")
    paths.add_argument("--shards", type=int, required=True)
    paths.add_argument("--shard", type=int, required=True)
    paths.set_defaults(func=_cmd_paths)

    check = sub.add_parser("check", help="fail unless the shard results match collection")
    check.add_argument("--shards", type=int, required=True)
    check.add_argument("--collected", required=True, help="pytest --collect-only output")
    check.add_argument("results", help="directory of */shard-results.xml")
    check.set_defaults(func=_cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
