import os
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "t.sqlite3")
os.environ["ALLOWED_ORIGINS"] = "https://frontend.example"
import pytest

FIX = dict(profile="NMC", feed_kg_h=1000, power_kw=1250, target_c=1500, tariff_inr_kwh=8, flux_kg_h=110, carbon_kg_h=15, hybrid=True, route="slag", fault="none")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


@pytest.fixture(scope="session")
def base(client):
    r = client.post("/api/v1/simulate", json=FIX); assert r.status_code == 200
    return r.json()
