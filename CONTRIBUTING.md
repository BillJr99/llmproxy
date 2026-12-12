# Contributing

Work happens on a branch (a lane) and reaches `main` through a pull request.
The README's "Tests, dev tooling, and CI" section explains the test suite
itself. This file explains the checks a lane passes and how it is merged.

## Checks and merge process

### Precheck

Run the precheck script before you hand a lane in. It checks the committed
`HEAD` of the lane, not uncommitted edits, and it warns when the working tree
is dirty. It finds the files the lane changed since it left `main` and runs a
fast subset of CI:

- `ruff check llmproxy scripts tests`
- `bash -n test.sh`
- a byte-compile of `llmproxy/` and `scripts/`
- `pytest` on the changed test files, plus the tests named after each changed
  module (a change to `llmproxy/admin.py` runs `tests/test_admin*.py`)
- the `config.example.json` drift check, when `llmproxy/providers.json`,
  `config.example.json` or `scripts/update_free_models.py` changed

It prints one line: `PRECHECK OK` or `PRECHECK FAIL` with the first error.
A run takes a few minutes, mostly the container start and the dependency
install. Fix every failure before you hand the lane
in. The precheck does not replace the gate.

### Gate

The gate is the full CI workflow, `.github/workflows/ci.yml`. The other two
workflows, `docker-publish.yml` and `update-providers.yml`, publish the image
and refresh provider data; they are not part of the gate. The gate runs on every
push to a pull request. It runs the whole pytest suite with coverage, ruff,
`bash -n test.sh`, and the `config.example.json` drift check. A lane is GREEN
only when every job in that workflow passes on the lane's latest commit.

### Sharding

The suite is small, so the gate runs it as one pytest job. If it grows too
slow, split the test files across matrix jobs. The lane is then GREEN only
when every shard passes on the same commit.

### Review order

1. The cheap review starts at the same time as the gate. It does not wait for
   GREEN.
2. The first full review starts once the cheap review says SHIP.
3. A lane can merge only when the gate is GREEN and every review says SHIP,
   all on the same commit. A new commit needs a new gate run and a review of
   what changed.

### Merge queue

Lanes merge one at a time.

1. Merge the current `main` into the lane.
2. If the merge is clean, and `main` changed none of the lane's files (changes
   to `CHANGES*.md` do not count), run the full gate again. Merge when it is
   GREEN.
3. If the merge has code conflicts, the lane goes back to its author to
   resolve them. It then passes the precheck, the gate and review again.
