"""Travel agent: distance maths and the on-demand venue fetch."""

import sqlite3

import pytest

from agents.travel_agent import (
    DERBY_DISTANCE_KM,
    MIN_NOTABLE_DISTANCE_KM,
    TravelAgent,
    _stored_venue,
    haversine_km,
)


class TestHaversine:
    def test_known_distance(self):
        # Anfield to the Emirates is roughly 280 km.
        assert haversine_km(53.4308, -2.9608, 51.5549, -0.1084) == pytest.approx(280, abs=15)

    def test_same_point_is_zero(self):
        assert haversine_km(53.4308, -2.9608, 53.4308, -2.9608) == pytest.approx(0.0, abs=1e-6)

    def test_symmetric(self):
        a = haversine_km(53.4308, -2.9608, 51.5549, -0.1084)
        b = haversine_km(51.5549, -0.1084, 53.4308, -2.9608)
        assert a == pytest.approx(b)

    def test_crosses_the_antimeridian_sanely(self):
        # Naive coordinate subtraction gives a nearly-global distance here.
        assert haversine_km(0.0, 179.0, 0.0, -179.0) < 300

    def test_hemispheres(self):
        # Manchester to Buenos Aires, roughly 11,100 km.
        assert haversine_km(53.48, -2.24, -34.60, -58.38) == pytest.approx(11_100, abs=400)


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(
        """
        CREATE TABLE venues (id INTEGER PRIMARY KEY, name TEXT, city TEXT,
            latitude REAL, longitude REAL, capacity INTEGER, surface TEXT);
        CREATE TABLE teams (id INTEGER PRIMARY KEY, name TEXT, venue_id INTEGER);
        """
    )
    return c


class TestStoredVenue:
    def test_returns_a_located_ground(self, conn):
        conn.execute("INSERT INTO venues (id,name,city,latitude,longitude,capacity,surface) "
                     "VALUES (1,'Anfield','Liverpool',53.4308,-2.9608,61276,'grass')")
        conn.execute("INSERT INTO teams (id,name,venue_id) VALUES (1,'Liverpool',1)")
        assert _stored_venue(conn, 1)["name"] == "Anfield"

    def test_a_venue_without_coordinates_is_useless_here(self, conn):
        # Capacity alone cannot produce a distance, and returning the row would
        # make the agent think it had a location.
        conn.execute("INSERT INTO venues (id,name,city,latitude,longitude) VALUES (1,'X','Y',NULL,NULL)")
        conn.execute("INSERT INTO teams (id,name,venue_id) VALUES (1,'T',1)")
        assert _stored_venue(conn, 1) is None

    def test_team_with_no_venue(self, conn):
        conn.execute("INSERT INTO teams (id,name,venue_id) VALUES (1,'T',NULL)")
        assert _stored_venue(conn, 1) is None


class TestAgentContract:
    def setup_method(self):
        self.agent = TravelAgent()

    def test_declares_the_capability_it_fetches_with(self):
        assert "reference_info" in self.agent.requires_capabilities

    def test_needs_both_team_ids(self):
        assert self.agent.should_run({"home_team_id": 1}) is False
        assert self.agent.should_run({"home_team_id": 1, "away_team_id": 2}) is True

    def test_skips_a_fixture_already_covered(self):
        assert self.agent.should_run(
            {"home_team_id": 1, "away_team_id": 2, "fresh_kinds": {"travel_intel"}}) is False

    def test_thresholds_are_ordered_sensibly(self):
        assert DERBY_DISTANCE_KM < MIN_NOTABLE_DISTANCE_KM
