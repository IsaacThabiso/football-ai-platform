"""Typed loader for every environment key the platform uses."""

import os
from dataclasses import dataclass, fields
from pathlib import Path

import truststore

def _drop_unwritable_sslkeylogfile() -> str | None:
    """Remove SSLKEYLOGFILE if it names something this process cannot write.

    urllib3 reads that variable at import time and assigns it to
    SSLContext.keylog_filename, which OPENS the path. If the open fails the
    exception escapes through `import requests`, so the process dies before any
    of its own code runs.

    That is not hypothetical here. Avast injects the variable into every process
    it monitors, pointing at one of its own filter-driver handles - a different
    one per process - and then denies access to it:

        SSLKEYLOGFILE=\\\\.\\aswMonFltProxy\\3f9c6cbf13fe608f
        PermissionError: [Errno 13] Permission denied

    The scheduler crash-looped on that for hours: started, died in 30 seconds
    during `import ingestion.providers`, waited 300s, repeated. The website was
    unaffected only because it happened to have started before the variable was
    injected, which made it look like a scheduler bug rather than an
    environmental one.

    Dropping it is safe. SSLKEYLOGFILE exists to dump TLS session keys for
    packet-capture debugging - nothing in this platform reads it, and no
    deployment of it should be writing one. A debugging aid must never be able
    to take down a long-running service, least of all one nobody here set.
    """
    path = os.environ.get("SSLKEYLOGFILE")
    if not path:
        return None
    try:
        # The same operation urllib3 will perform, done where we can catch it.
        with open(path, "a"):
            pass
    except OSError:
        os.environ.pop("SSLKEYLOGFILE", None)
        return path
    return None


_dropped_keylog = _drop_unwritable_sslkeylogfile()

# Windows Python's bundled cert store frequently can't verify chains that go
# through a corporate/local proxy or a custom root CA - this makes `requests`
# use the OS-native (Windows) certificate store instead. Must run before any
# HTTPS request is made anywhere in the app, so it lives here since core.settings
# is imported by virtually every other module.
#
# Runs AFTER the check above, because inject_into_ssl imports requests, which is
# where the unwritable keylog path would otherwise raise.
truststore.inject_into_ssl()

if _dropped_keylog:
    import logging

    logging.getLogger(__name__).warning(
        "ignored SSLKEYLOGFILE=%s - not writable by this process, and urllib3 "
        "would have raised on it during `import requests`", _dropped_keylog)

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _mask(value: str | None) -> str:
    if not value:
        return "<missing>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


@dataclass(frozen=True)
class Settings:
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"
    environment: str = os.getenv("ENVIRONMENT", "development")

    # Structured football data
    football_data_api_token: str = os.getenv("FOOTBALL_DATA_API_TOKEN", "")
    api_football_key: str = os.getenv("API_FOOTBALL_KEY", "")
    bzzoiro_api_key: str = os.getenv("BZZOIRO_API_KEY", "")
    openligadb_key: str = os.getenv("OPENLIGADB_KEY", "")
    thesportsdb_key: str = os.getenv("THESPORTSDB_KEY", "123")
    sportmonks_api_key: str = os.getenv("SPORTMONKS_API_KEY", "")
    sportsdataio_key: str = os.getenv("SPORTSDATAIO_KEY", "")
    sportsapi360_key: str = os.getenv("SPORTSAPI360_KEY", "")
    entity_demo_key: str = os.getenv("ENTITY_DEMO_KEY", "")
    entitysport_key: str = os.getenv("ENTITYSPORT_KEY", "")
    sportscore_io_key: str = os.getenv("SPORTSCORE_IO_KEY", "")

    # Odds
    the_odds_api_key: str = os.getenv("THE_ODDS_API_KEY", "")
    oddsapi_io_key: str = os.getenv("ODDSAPI_IO_KEY", "")

    # Corners (RapidAPI)
    rapidapi_key: str = os.getenv("RAPIDAPI_KEY", "")
    totalcorner_host: str = os.getenv("TOTALCORNER_HOST", "totalcorner.p.rapidapi.com")
    sofascore_host: str = os.getenv("SOFASCORE_HOST", "sofascore.p.rapidapi.com")

    # Web search / context
    exa_ai_search_key: str = os.getenv("EXA_AI_SEARCH_KEY", "")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    firecrawl_api_key: str = os.getenv("FIRECRAWL_API_KEY", "")
    serpapi_key: str = os.getenv("SERPAPI_KEY", "")
    serpstack_api_key: str = os.getenv("SERPSTACK_API_KEY", "")
    sportsrc_api_key: str = os.getenv("SPORTSRC_API_KEY", "")

    # News
    newsapi_key: str = os.getenv("NEWSAPI_KEY", "")
    currentsapi_key: str = os.getenv("CURRENTSAPI_KEY", "")
    gnews_api_key: str = os.getenv("GNEWS_API_KEY", "")

    # LLM narrative/explanation only
    mistral_api_key: str = os.getenv("MISTRAL_API_KEY", "")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    perplexity_api_key: str = os.getenv("PERPLEXITY_API_KEY", "")

    # Untested / low-priority
    sharpapi_key: str = os.getenv("SHARPAPI_KEY", "")
    bigballs_api_key: str = os.getenv("BIGBALLS_API_KEY", "")
    eden_api_key: str = os.getenv("EDEN_API_KEY", "")
    finland_veikkaus_api_key: str = os.getenv("FINLAND_VEIKKAUS_API_KEY", "")
    pandascore_api_key: str = os.getenv("PANDASCORE_API_KEY", "")

    def env_key_for(self, provider_env_key: str) -> str:
        """Look up a raw value by its .env variable name (used by the provider registry)."""
        return os.getenv(provider_env_key, "")

    def masked(self) -> dict:
        """Every setting with secret-looking values masked - safe to print/log."""
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, str) and f.name not in ("environment",):
                out[f.name] = _mask(value)
            else:
                out[f.name] = value
        return out


settings = Settings()
