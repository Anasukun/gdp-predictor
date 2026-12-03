"""Integration tests using an isolated temp SQLite DB and synthetic data."""

from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.constants import GDP, INFLATION, UNEMPLOYMENT, DEBT, GDP_PC, POPULATION
from app.database import Base, get_db
from app.ingestion import service as ingestion
from app.models import Country, Forecast, Indicator, MacroData


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    # Seed reference + synthetic macro data for USA and DEU.
    session = TestingSession()
    usa = Country(iso3="USA", name="United States", region="North America", income_level="High income")
    deu = Country(iso3="DEU", name="Germany", region="Europe & Central Asia", income_level="High income")
    session.add_all([usa, deu, Country(iso3="MYS", name="Malaysia")])
    session.flush()
    codes = {
        GDP: "GDP", GDP_PC: "GDPPC", INFLATION: "INFL", UNEMPLOYMENT: "UNEMP",
        DEBT: "DEBT", POPULATION: "POP",
    }
    id_map = {}
    for code, name in codes.items():
        ind = Indicator(code=code, name=name)
        session.add(ind)
        session.flush()
        id_map[code] = ind.id

    import math
    for country in (usa, deu):
        for year in range(2000, 2020):
            gdp = 1.0e12 * math.exp(0.03 * (year - 2000))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[GDP], year=year, value=gdp))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[GDP_PC], year=year, value=gdp / 3.0e8))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[INFLATION], year=year, value=2.5))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[UNEMPLOYMENT], year=year, value=5.0))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[DEBT], year=year, value=60.0))
            session.add(MacroData(country_id=country.id, indicator_id=id_map[POPULATION], year=year, value=3.0e8))
    session.commit()
    session.close()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    main = importlib.import_module("app.api.main")
    main.app.dependency_overrides[get_db] = override_get_db
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["data"]["status"] == "ok"


def test_countries(client):
    r = client.get("/api/v1/countries")
    assert r.status_code == 200
    coverage = {c["iso3"]: c["has_gdp"] for c in r.json()["data"]}
    assert coverage == {"DEU": True, "MYS": False, "USA": True}


def test_forecast_has_fan_chart(client):
    r = client.get("/api/v1/countries/USA/forecast?horizon=5")
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data["forecast"]) == 5
    for p in data["forecast"]:
        assert p["ci_lower"] is not None and p["ci_upper"] is not None
        assert p["ci68_lower"] is not None
        assert p["predicted_gdp"] > 0
    assert data["forecast"][-1]["low_confidence"] is True


def test_explicit_naive_forecast_does_not_replace_arima(client):
    path = "/api/v1/countries/USA/forecast"
    baseline = client.get(path).json()["data"]
    assert baseline["model_name"] == "arima"
    explicit_naive = client.get(path, params={"model": "naive"}).json()["data"]
    assert explicit_naive["model_name"] == "naive"
    assert baseline["forecast"] != explicit_naive["forecast"]
    assert client.get(path).json()["data"] == baseline


def test_gdp_revision_invalidates_existing_forecast(client, monkeypatch):
    path = "/api/v1/countries/USA/forecast"
    baseline = client.get(path).json()["data"]
    last_gdp = baseline["history"][-1]["gdp"]
    monkeypatch.setattr(ingestion, "fetch_indicator", lambda iso, code, start, end: (
        [{"date": "2019", "value": last_gdp * 1.1}] if code == GDP else []
    ))
    db_session = client.app.dependency_overrides[get_db]()
    try:
        db = next(db_session)
        assert db.query(Forecast).count() == 5
        ingestion.ingest_country(db, "USA")
        assert db.query(Forecast).count() == 0
    finally:
        db_session.close()
    revised = client.get(path).json()["data"]
    assert revised["history"][-1]["gdp"] == pytest.approx(last_gdp * 1.1)
    assert revised["forecast"] != baseline["forecast"]


def test_compare(client):
    r = client.get("/api/v1/compare?iso3=USA,DEU")
    assert r.status_code == 200
    assert len(r.json()["data"]) == 2


def test_decision(client):
    r = client.get("/api/v1/decision/USA")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["stance"] in {"expansionary", "neutral", "contractionary"}
    assert d["rationale"]


def test_scenario(client):
    r = client.post("/api/v1/scenario", json={"iso3": "USA", "shocks": {"gov_spend_shock": 2.0}})
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data["scenario_forecast"]) == 5
    # Positive spending shock should lift the scenario above the base path.
    base_last = data["base_forecast"][-1]["predicted_gdp"]
    scen_last = data["scenario_forecast"][-1]["predicted_gdp"]
    assert scen_last > base_last
    history = client.get("/api/v1/countries/USA/history").json()["data"]
    last_actual = history[-1]["gdp"]
    base_first = data["base_forecast"][0]["predicted_gdp"]
    assert data["scenario_forecast"][0]["predicted_gdp"] == pytest.approx(base_first + last_actual * 0.01)

    comparison = client.post("/api/v1/compare-scenarios", json={
        "iso3": "USA", "shocks": {"gov_spend_shock": 2.0},
    }).json()["data"]
    path = [last_actual, *(p["predicted_gdp"] for p in data["scenario_forecast"])]
    avg_growth = sum((b / a - 1) * 100 for a, b in zip(path, path[1:])) / 5
    assert comparison["active"]["avg_growth"] == pytest.approx(avg_growth, abs=1e-6)


def test_unknown_country_404(client):
    r = client.get("/api/v1/countries/ZZZ/forecast")
    assert r.status_code == 404


def test_explain(client):
    r = client.post("/api/v1/explain", json={"iso3": "USA", "shocks": {"gov_spend_shock": 2.0}})
    assert r.status_code == 200
    d = r.json()["data"]
    variables = {x["variable"] for x in d["drivers"]}
    assert {"Historical Momentum", "Oil Price", "Interest Rate", "Gov Spend"} <= variables
    # Contributions must sum exactly to the scenario average growth.
    total = sum(x["pp"] for x in d["drivers"])
    assert abs(total - d["scenario_avg_growth"]) < 1e-4
    # Positive spending must raise the spend contribution above zero.
    spend = next(x["pp"] for x in d["drivers"] if x["variable"] == "Gov Spend")
    assert spend > 0


def test_optimize_hits_target(client):
    # Target above baseline requires an expansionary (rate cut / spend up) mix.
    r = client.post("/api/v1/optimize", json={"iso3": "USA", "target_growth": 6.5})
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["feasible"] is True
    assert abs(d["achieved_growth"] - 6.5) < 1e-2
    # Deterministic: identical request yields identical solution.
    r2 = client.post("/api/v1/optimize", json={"iso3": "USA", "target_growth": 6.5})
    assert r2.json()["data"]["rate_delta"] == d["rate_delta"]
    assert r2.json()["data"]["spend_delta"] == d["spend_delta"]


def test_optimize_respects_bounds(client):
    r = client.post("/api/v1/optimize", json={"iso3": "USA", "target_growth": 50.0})
    assert r.status_code == 200
    d = r.json()["data"]
    assert -5.0 - 1e-6 <= d["rate_delta"] <= 5.0 + 1e-6
    assert -5.0 - 1e-6 <= d["spend_delta"] <= 5.0 + 1e-6
    assert d["feasible"] is False  # unreachable target


def test_compare_scenarios(client):
    r = client.post(
        "/api/v1/compare-scenarios",
        json={"iso3": "USA", "shocks": {"gov_spend_shock": 2.0}, "target_growth": 6.5},
    )
    assert r.status_code == 200
    d = r.json()["data"]
    for key in ("baseline", "active", "optimized"):
        m = d[key]
        for field in ("avg_growth", "cumulative_gdp", "inflation", "risk_score"):
            assert field in m
    assert d["optimize"] is not None
    # Active (spend +2) should beat baseline on cumulative GDP.
    assert d["active"]["cumulative_gdp"] > d["baseline"]["cumulative_gdp"]
