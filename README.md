# Spam Account Detector

A machine-learning project that classifies Twitter/X profiles as **Genuine** or **Spam** using profile metadata and engineered account features. It does not analyse tweet text.

The project includes a trained-model pipeline, exploratory analysis, a FastAPI backend, and a React dashboard. A Streamlit interface is also available in `app.py`.

## Features

- Classifies accounts using 22 activity, profile, text-presence, and ratio features.
- Compares eight classifiers, including Logistic Regression, Random Forest, XGBoost, and LightGBM.
- Provides EDA, model-comparison, feature-importance, and SHAP explainability outputs.
- Supports manual profile entry and optional live Twitter/X profile lookups.
- Includes a monitor/watchlist service in the API dashboard.

## Project structure

```text
data/       Genuine (`users.csv`) and spam (`fusers.csv`) account datasets
src/        Data preparation, EDA, and model-training modules
models/     Saved fitted model artifacts
result/     EDA, comparison, and explainability outputs
api/        FastAPI backend and Twitter/X integration
frontend/   React + Vite dashboard
```

## Run the dashboard

### Prerequisites

- Python 3.10+
- Node.js 18+

Install the Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Start the FastAPI backend and React dashboard together:

```bash
./run_dashboard.sh
```

Then open:

- Dashboard: `http://127.0.0.1:5173`
- API documentation: `http://127.0.0.1:8000/docs`

On first run, the script creates `.env` from `.env.example` and installs frontend dependencies. Live Twitter/X lookups require a valid `TWITTER_BEARER_TOKEN` in `.env`; manual predictions work without it.

## Train the models

The repository already includes trained artifacts. To regenerate EDA, train the models, and refresh saved results:

```bash
python3 train_pipeline.py
```

## Streamlit interface

To use the standalone Streamlit UI instead:

```bash
streamlit run app.py
```

## Data and labels

- `data/users.csv` — genuine accounts, label `0`
- `data/fusers.csv` — spam/fake accounts, label `1`

Features include activity counts, account settings, profile completeness, and ratios such as followers-to-friends. See `PROJECT_NOTES_A_TO_Z.txt` for the full methodology and feature definitions.
