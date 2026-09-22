"""job_commit_retrained_models: commits changed model artifacts, locally only.

Exists because a finished retrain and the commit that ships it used to be two
unlinked manual steps. On 2026-09-07 a retrain updated 25 of 30 active
.joblib files and they sat uncommitted for days - recoverable only because
the disk holding them happened to still exist. A fresh clone (or a Render
redeploy, which has no persistent disk) serves whatever is committed, and an
uncommitted retrain is invisible to it.

These exercise the job against a REAL git repository in a temp directory
(actual subprocess calls to actual `git`), not a mock. The job's whole job is
what it does to a working tree, and a mock only proves a mock was called.
"""

import itertools
import subprocess
from pathlib import Path

import joblib
import pytest

from features.team_features import FEATURE_COLUMNS
from scheduler.jobs import job_commit_retrained_models


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True)


# joblib.dump of an identical dict produces byte-identical output (pickling a
# plain dict is deterministic, no timestamp, no object-id noise) - so calling
# _dump_valid on an already-committed path with the same content is invisible
# to git, unlike a REAL retrain, which always changes the weights. This counter
# guarantees every call actually changes the bytes on disk, the way a real
# retrain would.
_nonce = itertools.count()


def _dump_valid(root: Path, name: str) -> None:
    """A minimal artifact with exactly what the job's validation checks: a
    feature_columns list of the right length. "model" is never loaded by this
    job (it only reads feature_columns), so it does not need to be real."""
    joblib.dump(
        {"feature_columns": list(FEATURE_COLUMNS), "model": "unused-by-this-job",
         "metrics": {"_test_nonce": next(_nonce)}},
        root / "data" / "models" / name,
    )


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "data" / "models").mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    # One artifact already committed, so a later edit to it shows as a
    # modification ("M") - matching every real artifact, which is already
    # tracked before this job ever sees it.
    _dump_valid(root, "draw.joblib")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")
    return root


class TestNothingToCommit:
    def test_a_clean_tree_is_a_no_op(self, repo):
        assert job_commit_retrained_models(repo_root=repo) == "nothing changed"
        assert _git(repo, "status", "--porcelain").stdout == ""


class TestAValidChangeIsCommitted:
    def test_a_modified_artifact_gets_committed(self, repo):
        _dump_valid(repo, "draw.joblib")
        result = job_commit_retrained_models(repo_root=repo)
        assert result.startswith("committed 1 model artifact")
        assert "not pushed" in result
        assert _git(repo, "status", "--porcelain").stdout == ""

    def test_a_brand_new_untracked_artifact_is_also_committed(self, repo):
        # A new market's file is untracked ("??" in porcelain), not modified
        # ("M") - the code that strips the status prefix has to handle both,
        # since both are 2-character codes followed by a space.
        _dump_valid(repo, "brand_new_market.joblib")
        result = job_commit_retrained_models(repo_root=repo)
        assert "committed 1" in result
        assert "brand_new_market.joblib" in _git(repo, "log", "-1", "--format=%B").stdout

    def test_the_commit_message_names_the_file_and_is_attributed(self, repo):
        _dump_valid(repo, "draw.joblib")
        job_commit_retrained_models(repo_root=repo)
        message = _git(repo, "log", "-1", "--format=%B").stdout
        assert "data/models/draw.joblib" in message
        assert "Co-Authored-By" in message

    def test_several_valid_changes_land_in_one_commit(self, repo):
        _dump_valid(repo, "draw.joblib")
        _dump_valid(repo, "over_25.joblib")
        _dump_valid(repo, "home_win.joblib")
        result = job_commit_retrained_models(repo_root=repo)
        assert "committed 3" in result
        assert _git(repo, "log", "--oneline").stdout.count("\n") == 2  # initial + this one


class TestItNeverPushes:
    def test_no_remote_is_ever_contacted(self, repo):
        # No remote configured at all. If this job ever tried to push, the
        # git command would fail on "no configured push destination" and that
        # failure would have to surface somehow. It never attempts it.
        _dump_valid(repo, "draw.joblib")
        result = job_commit_retrained_models(repo_root=repo)
        assert "not pushed" in result
        assert _git(repo, "remote").stdout.strip() == ""


class TestCorruptionBlocksTheWholeCommit:
    """The conservative choice for something that runs unattended: a bad
    artifact must leave the tree exactly as found, not partially shipped."""

    def test_a_broken_pickle_is_never_committed(self, repo):
        (repo / "data" / "models" / "draw.joblib").write_text("not a pickle")
        result = job_commit_retrained_models(repo_root=repo)
        assert "refusing" in result
        # Still sitting there, uncommitted, for a human to find.
        assert "draw.joblib" in _git(repo, "status", "--porcelain").stdout

    def test_a_wrong_feature_count_is_never_committed(self, repo):
        joblib.dump({"feature_columns": ["only", "three"], "model": "x"},
                    repo / "data" / "models" / "draw.joblib")
        result = job_commit_retrained_models(repo_root=repo)
        assert "refusing" in result
        assert "2 cols" in result

    def test_one_bad_artifact_blocks_a_good_one_alongside_it(self, repo):
        """A retrain writes several files close together. A half-shipped
        batch - some markets updated, some not, for no reason visible in the
        history - is a worse state than refusing the whole thing."""
        _dump_valid(repo, "over_25.joblib")
        (repo / "data" / "models" / "draw.joblib").write_text("corrupt")
        result = job_commit_retrained_models(repo_root=repo)
        assert "refusing" in result
        status = _git(repo, "status", "--porcelain").stdout
        assert "over_25.joblib" in status
        assert "draw.joblib" in status


class TestImportErrorDoesNotWedgeItForever:
    def test_an_unverifiable_artifact_still_commits(self, repo, monkeypatch):
        """scikit-learn has been blocked by Smart App Control on this exact
        machine before (see the memory note this project keeps on it). That
        is an environment problem, not evidence an artifact is bad - treating
        it as a validation failure would wedge this job every single day
        until someone fixes an unrelated antivirus setting."""
        _dump_valid(repo, "draw.joblib")

        def _raise_import_error(*_a, **_k):
            raise ImportError("simulated: scikit-learn blocked")

        monkeypatch.setattr(joblib, "load", _raise_import_error)
        result = job_commit_retrained_models(repo_root=repo)
        assert result.startswith("committed 1")
