# Twitter Spam Account Detector

**Repository name:** `twitter-spam-account-detector`

Classify Twitter / X profiles as **Genuine** or **Spam** using profile metadata and engineered features (not tweet text). Includes offline training, a React live dashboard with Twitter API lookups, and a legacy Streamlit UI.

Dataset source: LeadingIndiaAI — Detecting Fake Profiles on Social Media.

---

## Features

- **22 engineered profile features** (counts, flags, text presence, ratios)
- **8 classifiers** compared (LightGBM is typically best by F1)
- **70% confidence gate** for reliable vs uncertain calls
- **SHAP** explainability for feature influence
- **React + FastAPI** dashboard with:
  - Feature analysis & model comparison
  - Manual / sample prediction
  - Live `@handle` lookup via Twitter API v2
  - Real-time watchlist monitor (batched refresh)
- **Streamlit** app retained for the original workflow (`app.py`)

---

## Quick start

### 1. Python setup

```bash
cd twitter-spam-account-detector
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train models (if needed)

```bash
python3 train_pipeline.py
```

Produces `models/*.joblib` and charts under `result/`.

### 3. Configure Twitter API (for live lookup / monitor)

```bash
cp .env.example .env
# Edit .env and set TWITTER_BEARER_TOKEN from https://developer.x.com/
```

Optional tuning in `.env`:

| Variable | Default | Meaning |
|----------|---------|---------|
| `MONITOR_POLL_SECONDS` | `15` | Watchlist refresh interval |
| `MONITOR_MAX_ACCOUNTS` | `25` | Max handles on the watchlist |
| `TWITTER_HTTP_TIMEOUT` | `10` | HTTP timeout (seconds) |

> Live calls need a valid bearer token **and** available X API credits. A `402 credits depleted` response means the project plan needs credits, not a code bug.

### 4. Run the React dashboard (recommended)

```bash
./run_dashboard.sh
```

Or manually:

```bash
# Terminal 1 — API
python3 -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — UI
cd frontend && npm install && npm run dev
```

- Dashboard: http://127.0.0.1:5173  
- API docs: http://127.0.0.1:8000/docs  

### 5. Optional: Streamlit UI

```bash
streamlit run app.py
```

---

## Project structure

```
twitter-spam-account-detector/
├── api/                      # FastAPI backend (Twitter + predict + monitor)
├── frontend/                 # React + Vite dashboard
├── src/                      # data_prep, EDA, train_models
├── data/
│   ├── users.csv             # Genuine profiles
│   └── fusers.csv            # Spam / fake profiles
├── models/                   # Trained .joblib artifacts
├── result/                   # EDA, metrics, SHAP plots
├── train_pipeline.py         # One-shot train + EDA + SHAP
├── app.py                    # Legacy Streamlit UI
├── run_dashboard.sh          # Start API + React together
├── requirements.txt
├── .env.example
└── PROJECT_NOTES_A_TO_Z.txt  # Extended design notes
```

---

## Dataset

| Set | File | Approx. size |
|-----|------|--------------|
| Genuine | `data/users.csv` | ~3,474 |
| Spam | `data/fusers.csv` | ~3,351 |
| **Total** | combined | **~6,825** |

Labels: `0 = Genuine`, `1 = Spam`.

---

## Feature engineering

Built in `src/data_prep.py` → `engineer_features()`:

1. **Activity counts** — statuses, followers, friends, favourites, listed  
2. **Profile flags** — default profile/avatar, geo, verified, protected, …  
3. **Presence / lengths** — has_url, has_description, has_location, name lengths  
4. **Ratios** — e.g. `followers_friends_ratio`, `friends_followers_ratio`

Live Twitter profiles are mapped from API v2 `public_metrics` + profile fields into the same raw columns, then engineered with the **same** function before classification.

---

## Models & metrics

Eight models are trained with a stratified 80/20 split. Ranking uses **F1**. Typical best model: **LightGBM** (~99% accuracy / F1 on the held-out test set — see `result/classifier_comparison.csv`).

Decision rule:

- Spam if `P(Spam) ≥ 0.5`
- Confidence = `max(P(Genuine), P(Spam))`
- Mark **uncertain** if confidence &lt; 0.70

---

## Live Twitter pipeline

```
@username
  → Twitter API v2 user lookup (or batch /users/by for watchlist)
  → map to raw profile fields
  → engineer_features()
  → best classifier.predict_proba
  → Genuine / Spam + confidence
```

Monitor mode batches handles in one API call and uses a fast best-model path (no SHAP) for speed.

---

## API endpoints (summary)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | Models + Twitter token status |
| GET | `/api/overview` | Dashboard home payload |
| POST | `/api/predict/manual` | Classify manual profile fields |
| POST | `/api/twitter/lookup` | Live fetch + classify one handle |
| GET/POST/DELETE | `/api/monitor*` | Watchlist status / add / remove / refresh |

---

## Design choices

- Profile metadata only — fast, no tweet NLP  
- Ratio features catch follow-spam behaviour  
- Multiple model families for fair comparison  
- Confidence gate reduces overconfident UI mistakes  
- React dashboard for interactive monitoring; Streamlit kept for offline demos  

---

## Security

- Never commit `.env` (already gitignored)
- Do not share your bearer token
- Rotate the token if it was pasted into chat or screenshots

---

## License / academic use

Built for coursework / research-style evaluation on the public LeadingIndiaAI-style fake-profile dataset. Respect X / Twitter API terms when using live lookups.
