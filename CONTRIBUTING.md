# Contributing

Work happens on a branch (a lane) and reaches `main` through a pull request.
The README's "Tests, dev tooling, and CI" section explains the test suite
itself. This file explains the checks a lane passes and how it is merged.

## Checks and merge process

### Precheck

Run the precheck script before you hand a lane in; it is also the lane's quick check. It checks the committed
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
push to a pull request and on the merge train's integration commit. It runs
the whole pytest suite with coverage, ruff, `bash -n test.sh`, and the
`config.example.json` drift check. Pull-request CI is advisory for a lane.
The gate that must pass is the full run on the commit the merge train
lands (see Merge train).

### Sharding

Pytest is split into six shards. Three slow calls in `tests/test_admin_api.py`
run on other shards, and that file deselects them, so they are not run twice.
The job named `test (3.12)` is the summary. The gate is GREEN only when every shard passes on the same commit
and the number of tests run matches `pytest --collect-only`. A run of zero
tests fails that check. Each shard prints its own coverage report, and the
summary prints the combined report.

### Review order

1. Each new commit on a lane gets the precheck as its quick check, and the
   cheap review starts at the same time.
2. The first full review starts once the quick check passes and the cheap
   review says SHIP. After a fix, the review covers only what changed.
3. A lane is ready when its quick check passes and every review says SHIP,
   all on its latest commit. A lane has no full gate of its own: the merge
   train runs it once per batch.
4. A new commit cancels the quick check of the one before and any review
   still waiting to start. A commit that only merges `main` in, and leaves
   the lane's own changes the same, keeps the earlier commit's quick check
   and reviews.

### Merge train

Ready lanes land on `main` together, and the full gate runs once per batch.
Nothing lands without a full GREEN gate on exactly the commit that becomes
`main`.

1. The train takes the merge queue, so `main` cannot move during the run. It
   merges every ready lane onto the current `main` in a temporary integration
   commit. A lane that conflicts with `main` or with an earlier lane (changes
   to `CHANGES*.md` aside) leaves the train and goes back to its author.
2. It runs the full gate on that commit (the CI workflow, `.github/workflows/ci.yml`, on a pushed `train/` branch).
3. On GREEN, a scan of every added line for personal details and keys runs,
   and then `main` moves forward to the gated commit. Nothing is force-pushed
   and no branch is deleted.
4. On RED, the train splits the lanes into halves and gates both halves at
   the same time, and keeps splitting each RED half until it finds the lane
   that fails on its own. That lane goes back to its author for a fix. The
   others land only after a GREEN gate on exactly that set. If the lanes fail
   only together, nothing lands.
