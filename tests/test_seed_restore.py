"""Restoring the committed seed database on a host with no persistent disk.

Render's free tier has no disk, so every restart begins from a fresh container.
Without this the platform comes up with an empty schema and serves nothing until
hours of ingestion have run - on every restart, forever.

The dangerous direction is the other one. If this ever ran when a database
already existed it would destroy accumulated data, so that is what most of these
assert.
"""

import shutil

import main


def _seed(tmp_path, monkeypatch, rows=3):
    """A stand-in seed file, and a target path that does not exist yet."""
    import sqlite3

    seed = tmp_path / "seed.db"
    conn = sqlite3.connect(seed)
    conn.execute("CREATE TABLE marker (n INTEGER)")
    conn.executemany("INSERT INTO marker VALUES (?)", [(i,) for i in range(rows)])
    conn.commit()
    conn.close()

    target = tmp_path / "live" / "football.db"
    monkeypatch.setattr(main, "SEED_DB", seed)
    monkeypatch.setattr("core.db.DB_PATH", target)
    return seed, target


def test_it_restores_when_there_is_no_database(tmp_path, monkeypatch):
    seed, target = _seed(tmp_path, monkeypatch)
    main._restore_seed_if_empty()
    assert target.exists()
    assert target.stat().st_size == seed.stat().st_size


def test_it_creates_the_parent_directory(tmp_path, monkeypatch):
    """The mount point may be empty on first boot."""
    _, target = _seed(tmp_path, monkeypatch)
    assert not target.parent.exists()
    main._restore_seed_if_empty()
    assert target.exists()


def test_it_never_overwrites_an_existing_database(tmp_path, monkeypatch):
    """The one thing it must never do.

    A host WITH a disk seeds once and accumulates from there; running again
    would throw away every match ingested since.
    """
    seed, target = _seed(tmp_path, monkeypatch)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"accumulated data that must survive")

    main._restore_seed_if_empty()

    assert target.read_bytes() == b"accumulated data that must survive"


def test_it_is_idempotent(tmp_path, monkeypatch):
    _, target = _seed(tmp_path, monkeypatch)
    main._restore_seed_if_empty()
    first = target.stat().st_size
    main._restore_seed_if_empty()
    assert target.stat().st_size == first


def test_a_missing_seed_is_not_an_error(tmp_path, monkeypatch):
    """Nothing to restore is a normal state, not a failure - init_db() then
    creates an empty schema and the scheduler fills it."""
    seed, target = _seed(tmp_path, monkeypatch)
    seed.unlink()
    main._restore_seed_if_empty()
    assert not target.exists()


def test_a_copy_failure_does_not_stop_startup(tmp_path, monkeypatch):
    """Slow is survivable; refusing to boot is not."""
    _seed(tmp_path, monkeypatch)

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copyfile", boom)
    main._restore_seed_if_empty()   # must not raise


def test_the_committed_seed_is_present_and_usable():
    """The real file, so a broken commit is caught here rather than on deploy."""
    import sqlite3

    assert main.SEED_DB.exists(), f"{main.SEED_DB} is missing from the repo"
    conn = sqlite3.connect(main.SEED_DB)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] > 0
        assert conn.execute(
            "SELECT COUNT(*) FROM model_registry WHERE is_active=1").fetchone()[0] > 0
    finally:
        conn.close()
    # GitHub rejects files over 100MB outright.
    assert main.SEED_DB.stat().st_size < 95 * 1024 * 1024
