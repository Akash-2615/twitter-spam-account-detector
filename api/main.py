"""FastAPI application — REST API for the React dashboard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.config import CONFIDENCE_THRESHOLD, FEATURE_GUIDE, RESULT
from api.monitor import monitor_service
from api.services import (
    load_artifact,
    load_comparison,
    load_correlation,
    load_dataset_preview,
    load_feature_summary,
    load_shap_table,
    overview_payload,
    predict_all_models,
    row_from_inputs,
)
from api.twitter_client import (
    TwitterAPIError,
    close_http_client,
    fetch_user_by_username,
    process_profile_for_model,
    profile_card,
    twitter_configured,
    twitter_user_to_raw_profile,
)
from src.data_prep import FEATURE_COLUMNS

app = FastAPI(
    title="Spam Account Detector API",
    version="2.0.0",
    description="Classify Twitter/X profiles as Genuine or Spam with live API lookups.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ManualPredictRequest(BaseModel):
    statuses_count: int = 0
    followers_count: int = 0
    friends_count: int = 0
    favourites_count: int = 0
    listed_count: int = 0
    default_profile: int = 0
    default_profile_image: int = 0
    geo_enabled: int = 0
    profile_use_background_image: int = 0
    profile_background_tile: int = 0
    protected: int = 0
    verified: int = 0
    name: str = ""
    screen_name: str = ""
    description: str = ""
    location: str = ""
    url: str | None = None


class HandleRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=50)


@app.on_event("startup")
async def on_startup() -> None:
    monitor_service.start_background()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await monitor_service.stop_background()
    await close_http_client()


@app.get("/", response_class=HTMLResponse)
def root() -> str:
    """Browser landing page — the React UI runs on :5173, not this API port."""
    ui = "http://127.0.0.1:5173"
    docs = "/docs"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Spam Account Detector API</title>
  <style>
    body {{
      margin: 0; min-height: 100vh; display: grid; place-items: center;
      font-family: "IBM Plex Sans", system-ui, sans-serif;
      background: linear-gradient(165deg, #dfe8e3, #eef2ef 45%, #f5f7f4);
      color: #0f1c1a;
    }}
    .card {{
      width: min(560px, 92vw); background: #fff; border: 1px solid rgba(15,28,26,.12);
      border-radius: 16px; padding: 1.5rem 1.6rem; box-shadow: 0 18px 50px rgba(15,28,26,.08);
    }}
    h1 {{ font-family: Georgia, serif; margin: 0 0 .4rem; font-size: 1.6rem; }}
    p {{ color: #5f6f6a; line-height: 1.55; margin: 0 0 1rem; }}
    a.btn {{
      display: inline-block; margin: 0 .5rem .5rem 0; padding: .7rem 1rem; border-radius: 10px;
      background: #0f6b5c; color: #fff; text-decoration: none; font-weight: 600;
    }}
    a.ghost {{ background: transparent; color: #0f1c1a; border: 1px solid rgba(15,28,26,.15); }}
    code {{ background: #eef2ef; padding: .1rem .35rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>API is running</h1>
    <p>
      This is the FastAPI backend on port <b>8000</b>. The interactive React dashboard
      is on port <b>5173</b>.
    </p>
    <p>
      Start the UI with <code>cd frontend && npm run dev</code>, then open the dashboard.
    </p>
    <a class="btn" href="{ui}">Open React dashboard</a>
    <a class="btn ghost" href="{docs}">API docs</a>
    <a class="btn ghost" href="/api/health">Health check</a>
  </div>
</body>
</html>"""


@app.get("/api/health")
def health() -> dict[str, Any]:
    artifact = load_artifact()
    return {
        "ok": True,
        "models_ready": artifact is not None,
        "twitter_configured": twitter_configured(),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    return overview_payload()


@app.get("/api/features/summary")
def features_summary() -> dict[str, Any]:
    summary = load_feature_summary()
    corr = load_correlation()
    preview = load_dataset_preview()
    return {
        "feature_columns": FEATURE_COLUMNS,
        "feature_guide": FEATURE_GUIDE,
        "summary": summary.to_dict(orient="records") if summary is not None else [],
        "correlation": corr.reset_index().to_dict(orient="records") if corr is not None else [],
        "class_balance": (
            preview["account_type"].value_counts().to_dict() if preview is not None else {}
        ),
        "sample": (
            preview.sample(min(40, len(preview)), random_state=3).to_dict(orient="records")
            if preview is not None
            else []
        ),
    }


@app.get("/api/models/comparison")
def models_comparison() -> dict[str, Any]:
    artifact = load_artifact()
    comparison = load_comparison()
    return {
        "models_ready": artifact is not None,
        "best_model": artifact["best_model_name"] if artifact else None,
        "model_names": list((artifact.get("all_models") or {}).keys()) if artifact else [],
        "comparison": comparison.to_dict(orient="records") if comparison is not None else [],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


@app.get("/api/importance")
def importance() -> dict[str, Any]:
    shap = load_shap_table()
    return {
        "shap": shap.to_dict(orient="records") if shap is not None else [],
        "images": {
            "feature_importance": "/api/assets/feature_importance.png",
            "shap_bar": "/api/assets/shap_bar.png",
            "shap_summary": "/api/assets/shap_summary.png",
        },
        "feature_guide": FEATURE_GUIDE,
    }


@app.get("/api/assets/{name}")
def asset(name: str) -> FileResponse:
    mapping = {
        "feature_importance.png": RESULT / "feature_importance.png",
        "shap_bar.png": RESULT / "shap" / "shap_bar.png",
        "shap_summary.png": RESULT / "shap" / "shap_summary.png",
    }
    path = mapping.get(name)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(path)


@app.post("/api/predict/manual")
def predict_manual(body: ManualPredictRequest) -> dict[str, Any]:
    artifact = load_artifact()
    if artifact is None:
        raise HTTPException(status_code=503, detail="Models not found. Run train_pipeline.py.")
    X_row = row_from_inputs(body.model_dump())
    result = predict_all_models(artifact, X_row)
    return {"ok": True, "source": "manual", "result": result}


@app.get("/api/samples")
def samples(limit: int = 30) -> dict[str, Any]:
    preview = load_dataset_preview()
    if preview is None:
        return {"rows": []}
    rows = preview.sample(min(limit, len(preview)), random_state=11).to_dict(orient="records")
    return {"rows": rows}


@app.post("/api/twitter/lookup")
async def twitter_lookup(body: HandleRequest) -> dict[str, Any]:
    """Fetch live Twitter profile, engineer features, classify Genuine vs Spam."""
    if not twitter_configured():
        raise HTTPException(
            status_code=503,
            detail="TWITTER_BEARER_TOKEN missing. Add it to .env and restart the API.",
        )
    artifact = load_artifact()
    if artifact is None:
        raise HTTPException(status_code=503, detail="Models not found. Run train_pipeline.py.")

    try:
        user = await fetch_user_by_username(body.username)
        raw = twitter_user_to_raw_profile(user)
        X_row, features = process_profile_for_model(raw)
        result = predict_all_models(artifact, X_row)
        return {
            "ok": True,
            "source": "twitter_api",
            "raw_profile": raw,
            "features": features,
            "profile": profile_card(raw, features),
            "result": result,
        }
    except TwitterAPIError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=str(exc)) from exc


@app.get("/api/monitor")
def monitor_status() -> dict[str, Any]:
    return monitor_service.snapshot()


@app.post("/api/monitor/add")
async def monitor_add(body: HandleRequest) -> dict[str, Any]:
    if not twitter_configured():
        raise HTTPException(
            status_code=503,
            detail="TWITTER_BEARER_TOKEN missing. Add it to .env and restart the API.",
        )
    try:
        entry = await monitor_service.add(body.username)
        return {"ok": True, "account": entry, "monitor": monitor_service.snapshot()}
    except TwitterAPIError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=str(exc)) from exc


@app.delete("/api/monitor/{username}")
async def monitor_remove(username: str) -> dict[str, Any]:
    await monitor_service.remove(username)
    return {"ok": True, "monitor": monitor_service.snapshot()}


@app.post("/api/monitor/refresh")
async def monitor_refresh() -> dict[str, Any]:
    if not twitter_configured():
        raise HTTPException(
            status_code=503,
            detail="TWITTER_BEARER_TOKEN missing. Add it to .env and restart the API.",
        )
    snap = await monitor_service.refresh_all()
    return {"ok": True, "monitor": snap}
