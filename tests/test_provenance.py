"""The /features page must describe the REAL feature set, not a stale copy of it.

A provenance page that drifts is worse than none: it would keep asserting the
models look at something they no longer do, with the authority of being on the
site. These tests bind features/provenance.py to FEATURE_COLUMNS so adding an
input without saying where it comes from fails here rather than showing up
untraced in production.
"""

from features.provenance import SOURCES, build_report, unknown_features, unmapped_features
from features.team_features import FEATURE_COLUMNS


class TestMapping:
    def test_every_model_input_has_a_declared_source(self):
        assert unmapped_features() == [], (
            "these features reach the models but no Source claims them - add them to "
            "features/provenance.py::SOURCES"
        )

    def test_no_source_claims_a_feature_that_is_not_used(self):
        assert unknown_features() == [], (
            "these are listed as model inputs on the /features page but are not in "
            "FEATURE_COLUMNS, so the page overstates what the models see"
        )

    def test_no_feature_is_claimed_by_two_sources(self):
        seen, duplicated = set(), []
        for source in SOURCES:
            for feature in source.features:
                if feature in seen:
                    duplicated.append(feature)
                seen.add(feature)
        assert duplicated == [], f"claimed more than once: {duplicated}"

    def test_the_counts_add_up(self):
        assert sum(len(s.features) for s in SOURCES) == len(FEATURE_COLUMNS)


class TestReport:
    def test_runs_against_a_real_schema(self, db_conn):
        report = build_report(db_conn)
        assert report["n_features"] == len(FEATURE_COLUMNS)
        assert len(report["rows"]) == len(SOURCES)

    def test_every_coverage_query_is_valid_sql(self, db_conn):
        """An empty database still has to answer every query. A broken one would
        surface as an error row rather than a zero - but it should not be broken."""
        for row in build_report(db_conn)["rows"]:
            assert row["error"] is None, f"{row['source'].key}: {row['error']}"

    def test_provider_queries_are_valid_sql(self, db_conn):
        for source in SOURCES:
            if source.provider_sql:
                db_conn.execute(source.provider_sql).fetchall()

    def test_zero_coverage_is_reported_as_zero_not_as_an_error(self, db_conn):
        report = build_report(db_conn)
        for row in report["rows"]:
            assert row["covered"] == 0
        assert report["total_finished"] == 0
