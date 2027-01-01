"""Importing this package registers every provider adapter with core.orchestrator.
Ingestion pipelines should `import ingestion.providers` once (directly or
transitively) before calling orchestrator.call() so a client exists for every
capability request.
"""

from core.orchestrator import register_client

from ingestion.providers.api_football import ApiFootballAdapter
from ingestion.providers.bzzoiro import BzzoiroAdapter
from ingestion.providers.eden import EdenAdapter
from ingestion.providers.entitysport import EntitySportAdapter
from ingestion.providers.football_data_org import FootballDataOrgAdapter
from ingestion.providers.football_data_uk import FootballDataUKAdapter
from ingestion.providers.llm.gemini import GeminiAdapter
from ingestion.providers.llm.openai_compatible import (
    GroqAdapter,
    MistralAdapter,
    NvidiaAdapter,
    OpenRouterAdapter,
    PerplexityAdapter,
)
from ingestion.providers.news.news_providers import (
    CurrentsApiAdapter,
    GNewsAdapter,
    NewsApiAdapter,
    NewsDataIoAdapter,
)
from ingestion.providers.odds_api_io import OddsApiIoV3Adapter
from ingestion.providers.oddsapi_io import OddsApiIoAdapter
from ingestion.providers.openligadb import OpenLigaDBAdapter
from ingestion.providers.pandascore import PandaScoreAdapter
from ingestion.providers.rapidapi_sofascore import RapidApiSofascoreAdapter
from ingestion.providers.rss import RssAdapter
from ingestion.providers.search.web_search import (
    ExaAdapter,
    FirecrawlAdapter,
    SerpApiAdapter,
    SerpstackAdapter,
    SportSRCAdapter,
    TavilyAdapter,
)
from ingestion.providers.sportmonks import SportmonksAdapter
from ingestion.providers.sportsapi360 import SportsApi360Adapter
from ingestion.providers.sportsdataio import SportsDataIOAdapter
from ingestion.providers.sportscore_io import SportscoreIoAdapter
from ingestion.providers.the_odds_api import TheOddsApiAdapter
from ingestion.providers.thesportsdb import TheSportsDBAdapter
from ingestion.providers.veikkaus import VeikkausAdapter
from ingestion.providers.wikidata import WikidataAdapter
from ingestion.providers.wikipedia import WikipediaAdapter

_ADAPTER_CLASSES = [
    BzzoiroAdapter, ApiFootballAdapter, FootballDataOrgAdapter, FootballDataUKAdapter, OpenLigaDBAdapter,
    TheSportsDBAdapter, TheOddsApiAdapter, OddsApiIoAdapter, OddsApiIoV3Adapter, RapidApiSofascoreAdapter,
    RssAdapter, WikipediaAdapter, WikidataAdapter, SportmonksAdapter, EntitySportAdapter, SportsApi360Adapter,
    SportsDataIOAdapter, SportscoreIoAdapter, VeikkausAdapter, PandaScoreAdapter,
    MistralAdapter, OpenRouterAdapter, GroqAdapter, NvidiaAdapter, GeminiAdapter, PerplexityAdapter, EdenAdapter,
    ExaAdapter, TavilyAdapter, FirecrawlAdapter, SerpApiAdapter, SerpstackAdapter, SportSRCAdapter,
    GNewsAdapter, NewsApiAdapter, CurrentsApiAdapter, NewsDataIoAdapter,
]

for _cls in _ADAPTER_CLASSES:
    register_client(_cls.provider_name, _cls())
