"""The CI shard split covers every test file once, and the summary rejects a bad run."""

from pathlib import Path

import pytest

from scripts.ci_pytest_shards import (
    SLOW_ADMIN,
    SLOW_FILE,
    assign,
    check_shards,
    collected_count,
    junit_totals,
    list_test_files,
    shard_args,
)

ROOT = Path(__file__).resolve().parents[1]


def test_real_tree_is_a_partition():
    files = list_test_files(ROOT)
    expect = sorted(path.relative_to(ROOT).as_posix() for path in files)
    for n in (3, 6):
        groups = assign(files, ROOT, n)
        got = [path for group in groups for path in group]
        assert sorted(got) == expect
        assert len(got) == len(set(got))
        assert all(groups)


def test_slow_admin_calls_leave_their_file():
    files = list_test_files(ROOT)
    groups = assign(files, ROOT, 6)
    args = shard_args(groups)
    owner = next(i for i, group in enumerate(groups) if SLOW_FILE in group)
    homes = []
    for node in SLOW_ADMIN:
        found = [i for i, tokens in enumerate(args) if node in tokens]
        assert found != [owner]
        assert len(found) == 1
        assert f"--deselect={node}" in args[owner]
        assert node not in args[owner]
        homes.append(found[0])
    assert len(set(homes)) == 3
    assert owner not in homes


def test_pytest_file_patterns_are_both_included(tmp_path: Path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_a.py").write_text("a", encoding="utf-8")
    (tests / "b_test.py").write_text("b", encoding="utf-8")
    (tests / "conftest.py").write_text("c", encoding="utf-8")
    names = sorted(path.name for path in list_test_files(tmp_path))
    assert names == ["b_test.py", "test_a.py"]


def test_largest_file_lands_on_the_first_empty_shard(tmp_path: Path):
    root = tmp_path
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_big.py").write_text("x" * 50, encoding="utf-8")
    (tests / "test_small.py").write_text("x", encoding="utf-8")
    groups = assign(list_test_files(root), root, 2)
    assert groups[0] == ["tests/test_big.py"]
    assert groups[1] == ["tests/test_small.py"]


def test_collected_count_reads_the_last_line():
    text = "tests/test_a.py::test_one\n2 tests collected in 0.01s\n"
    assert collected_count(text) == 2
    assert collected_count("1 test collected in 0.01s\n") == 1
    assert collected_count("collected 4 items in 0.02s\n") == 4
    assert collected_count("tests/test_a.py: 2\ntests/test_b.py: 5\n") == 7
    assert collected_count("tests/test_a.py::test_one\ntests/test_a.py::test_two\n") == 2
    with pytest.raises(ValueError):
        collected_count("no tests collected\n")


def test_collected_count_sums_pytest9_file_lines():
    text = "tests/test_a.py: 2\ntests/test_scraper/test_b.py: 5\n"
    assert collected_count(text) == 7


def _write_junit(directory: Path, shard: int, tests: int, failures: int = 0) -> None:
    folder = directory / f"pytest-shard-{shard}"
    folder.mkdir(parents=True)
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<testsuites><testsuite name="pytest" tests="{tests}" failures="{failures}" '
        'errors="0" skipped="0"></testsuite></testsuites>'
    )
    (folder / "shard-results.xml").write_text(xml, encoding="utf-8")


def test_junit_totals_sum_testsuites(tmp_path: Path):
    _write_junit(tmp_path, 0, 4, failures=1)
    tests, failures, errors = junit_totals(tmp_path / "pytest-shard-0" / "shard-results.xml")
    assert (tests, failures, errors) == (4, 1, 0)


def test_check_shards_accepts_a_complete_green_run(tmp_path: Path):
    _write_junit(tmp_path, 0, 3)
    _write_junit(tmp_path, 1, 5)
    assert check_shards(tmp_path, 2, 8) is None


def test_check_shards_rejects_a_missing_shard_a_failure_and_a_short_count(tmp_path: Path):
    _write_junit(tmp_path, 0, 3)
    assert check_shards(tmp_path, 2, 3) == "found 1 shard results, want 2"
    _write_junit(tmp_path, 1, 2, failures=1)
    assert check_shards(tmp_path, 2, 5) == "failures=1 errors=0"
    (tmp_path / "pytest-shard-1" / "shard-results.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite name="pytest" tests="1" failures="0" errors="0"></testsuite>',
        encoding="utf-8",
    )
    assert check_shards(tmp_path, 2, 5) == "ran 4 tests, collected 5"
    assert check_shards(tmp_path, 2, 0) == "ran 4 tests, collected 0"
    empty = tmp_path / "empty"
    empty.mkdir()
    _write_junit(empty, 0, 0)
    _write_junit(empty, 1, 0)
    assert check_shards(empty, 2, 0) == "ran 0 tests, collected 0"
