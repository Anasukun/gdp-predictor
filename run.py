"""Run the FastAPI server.

Usage:
    python run.py                # load data on first local run, then serve
    python run.py --ingest       # refresh World Bank data before serving
"""

from __future__ import annotations

import argparse

import uvicorn
from sqlalchemy import select

from app.config import get_settings
from app.constants import GDP
from app.database import Base, SessionLocal, engine
from app.ingestion import ingest_all
from app.models import Indicator, MacroData


def main() -> None:
    parser = argparse.ArgumentParser(description="GDP Predictor server")
    parser.add_argument("--ingest", action="store_true", help="seed + ingest before serving")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # Dev convenience: create tables if they do not exist.
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        has_gdp = select(MacroData.id).join(Indicator).where(Indicator.code == GDP).exists()
        if args.ingest or (get_settings().app_env == "development" and not db.scalar(select(has_gdp))):
            print("Ingesting World Bank data (this may take a moment)...", flush=True)
            results = ingest_all(db)
            print("Ingested rows per country:", results, flush=True)

    uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
