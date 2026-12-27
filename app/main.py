"""FastAPI entry point:  python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT"""
from __future__ import annotations
import time
from collections import defaultdict, deque
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from app import settings
from app.api.routes import STORE, r as router
from learning import infer
from twin.version import APP_VERSION, MODEL_REVISION, PRODUCT, STATUS_BANNER

app = FastAPI(title=f"{PRODUCT} API", version=APP_VERSION, description=f"Supervisory digital twin of black-mass smelting. **{STATUS_BANNER}**. Simulation and replay only; no plant writes exist.")
_HITS: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def limits(request: Request, call_next):
    """Payload cap and a simple per-client rate limit for the public demonstration."""
    if request.method == "POST":
        n = request.headers.get("content-length")
        if n and n.isdigit() and int(n) > settings.MAX_BODY:
            return JSONResponse({"detail": "payload too large"}, 413)
    if request.url.path.startswith("/api/"):
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]; q = _HITS[ip]; now = time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= settings.RATE_PER_MIN:
            return JSONResponse({"detail": "rate limit exceeded"}, 429, headers={"Retry-After": "30"})
        q.append(now)
        if len(_HITS) > 5000:
            _HITS.clear()
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"; resp.headers["X-Model-Revision"] = MODEL_REVISION
    return resp


app.add_middleware(GZipMiddleware, minimum_size=1200)
app.add_middleware(CORSMiddleware, allow_origins=settings.ALLOWED_ORIGINS, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key", "Last-Event-ID"])
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    """422 without echoing the offending input, which may be NaN or oversized."""
    return JSONResponse({"detail": [dict(loc=[str(x) for x in e["loc"]], msg=e["msg"], type=e["type"]) for e in exc.errors()]}, 422)


@app.get("/")
def root():
    return dict(service=PRODUCT, status=STATUS_BANNER, docs="/docs", health="/healthz")


@app.get("/healthz")
def healthz():
    return dict(status="ok")


@app.get("/readyz")
def readyz():
    checks = {}
    try:
        STORE.db.execute("SELECT 1"); checks["store"] = "ok"
    except Exception:
        checks["store"] = "failed"
    try:
        infer.card(); checks["ml_artifact"] = "ok"
    except Exception:
        checks["ml_artifact"] = "unavailable, physics-only fallback"
    ok = checks["store"] == "ok"
    return JSONResponse(dict(status="ready" if ok else "not ready", checks=checks, version=APP_VERSION), 200 if ok else 503)
