"""A TLS debugging variable must not be able to kill the platform.

urllib3 reads SSLKEYLOGFILE at import time and assigns it to
SSLContext.keylog_filename, which OPENS the path. When that open fails the
exception escapes through `import requests`, so a process dies before any of its
own code runs - and the traceback points at requests, giving no hint that an
environment variable is responsible.

Observed 2026-09-07. Avast injects the variable into every process it monitors,
pointing at one of its own filter-driver handles and then denying access:

    SSLKEYLOGFILE=\\\\.\\aswMonFltProxy\\3f9c6cbf13fe608f
    PermissionError: [Errno 13] Permission denied

The scheduler crash-looped for hours - start, die in 30 seconds inside
`import ingestion.providers`, wait 300s, repeat - while the website stayed up
because it had started before the variable was injected. That asymmetry is what
made it look like a scheduler bug.

Nothing in this platform reads SSLKEYLOGFILE. Dropping an unusable one costs
nothing; honouring it costs the whole process.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# The real shape of the value Avast injects. A device path, not a file.
AVAST_STYLE_PATH = r"\\.\aswMonFltProxy\3f9c6cbf13fe608f"


def _import_settings_with(value: str | None) -> subprocess.CompletedProcess:
    """Import core.settings in a FRESH interpreter with SSLKEYLOGFILE set.

    A subprocess is not ceremony here: the failure happens at IMPORT time, and
    core.settings is already imported in this one, so an in-process test could
    never reach the code path that matters.
    """
    env = dict(os.environ)
    env.pop("SSLKEYLOGFILE", None)
    if value is not None:
        env["SSLKEYLOGFILE"] = value
    return subprocess.run(
        [sys.executable, "-c",
         "import core.settings, os, requests;"
         "print('OK', repr(os.environ.get('SSLKEYLOGFILE')))"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)


class TestUnwritableKeylogPath:
    def test_the_process_still_starts(self):
        """The regression itself: this exact value crash-looped the scheduler."""
        result = _import_settings_with(AVAST_STYLE_PATH)
        assert result.returncode == 0, (
            f"import died with SSLKEYLOGFILE set:\n{result.stderr[-800:]}")
        assert "OK" in result.stdout

    def test_the_variable_is_dropped_so_urllib3_never_sees_it(self):
        result = _import_settings_with(AVAST_STYLE_PATH)
        assert "None" in result.stdout, result.stdout

    def test_it_says_why(self):
        # A silently-dropped environment variable is its own debugging problem.
        result = _import_settings_with(AVAST_STYLE_PATH)
        assert "SSLKEYLOGFILE" in result.stderr


class TestLegitimateKeylogPathIsLeftAlone:
    def test_a_writable_path_survives(self, tmp_path):
        """Someone genuinely capturing TLS keys must keep working - the guard
        drops what is UNUSABLE, not what is unusual."""
        keylog = tmp_path / "keys.log"
        result = _import_settings_with(str(keylog))
        assert result.returncode == 0, result.stderr[-800:]
        assert "keys.log" in result.stdout

    def test_no_variable_is_not_an_error(self):
        result = _import_settings_with(None)
        assert result.returncode == 0, result.stderr[-800:]
        assert "None" in result.stdout


class TestTheGuardRunsBeforeTruststore:
    def test_ordering_is_pinned_in_the_source(self):
        """inject_into_ssl imports requests, which is where the bad path raises.
        Checking after it would be checking after the crash.
        """
        src = (ROOT / "core" / "settings.py").read_text(encoding="utf-8")
        guard = src.index("_dropped_keylog = _drop_unwritable_sslkeylogfile()")
        # Searched FORWARD from the guard: finding the call that follows it is
        # the assertion. Searching from an earlier offset would also match the
        # mention inside the guard's own docstring.
        inject = src.index("truststore.inject_into_ssl()", guard)
        assert guard < inject, "the guard must run before truststore imports requests"
