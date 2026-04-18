# Project Documentation — Crypto Time Series Analysis & Decision Support Dashboard

This document describes the repository structure, setup, usage, internals, development workflow, and troubleshooting tips.

---

## 1. Project summary

A Streamlit-based dashboard that analyzes cryptocurrency markets (BTC, ETH) using historical price data and news sentiment. It bundles EDA, volatility analysis, forecasting (ARIMA/Prophet), and NLP-based sentiment analysis to produce charts and executive insights.

Goals:
- Provide analysts with 30 standard charts across EDA, volatility, forecasting, and insights.
- Combine price-based indicators with NLP sentiment to improve situational awareness.
- Be easy to run locally and extensible for new data sources and models.

---

## 2. Quick start (local development)

Prerequisites:
- Python 3.10+ (project has been tested with 3.11+)
- pip
- (Optional) Homebrew on macOS for installing Python

1. Create and activate a virtual environment (macOS / zsh):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Upgrade pip and install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Download NLTK VADER lexicon (one-time):

```bash
python -m nltk.downloader vader_lexicon
```

4. Run the app locally:

```bash
streamlit run app.py
```

Notes:
- There's an optional script `scripts/setup_venv_mac.sh` (if present) to automate steps 1–3 on macOS.
- On Windows, use `python -m venv venv` and `venv\Scripts\activate` to activate the venv.

---

## 3. Repository layout (detailed)

Root files:
- `app.py` — Streamlit entrypoint; wires authentication and analytics modules into the UI.
- `requirements.txt` — Python dependencies.
- `README.md` — Short project summary and pointer to this document.

Top-level folders:
- `auth/` — Authentication and SQLite session handling
  - `auth.py` — Login, signup, session checks
  - `database.py` — Utilities for creating and interacting with the SQLite user DB

- `data/` — Data ingest and preprocessing
  - `data_fetcher.py` — Downloads or reads price CSVs (yfinance usage, caching)
  - `data_preprocessing.py` — Cleaning, resampling, feature engineering (returns, log returns)
  - `newsfetcher.py` — Fetches news via RSS / Google News, constructs DataFrame of headlines
  - `cached_data/` — Example cached CSVs used for development (`BTC-USD.csv`, `ETH-USD.csv`, `crypto_prices.csv`)

- `analytics/` — Analytics modules used by the dashboard
  - `eda.py` — Exploratory visualizations (price, volume, returns distribution, correlation)
  - `volatility.py` — Rolling volatility, Bollinger Bands, risk metrics
  - `forecasting.py` — Forecasting models (ARIMA, Prophet wrappers) and plots
  - `sentiment_analysis.py` — News sentiment scoring (VADER) and sentiment visualizations
  - `insights.py` — Executive summary generation and KPI tiles

- `util/` — Utilities and shared helpers
  - `charts.py` — Shared plotting helpers (Matplotlib/Plotly integration)
  - `config.py` — Central config for tickers, API keys (if any), default params
  - `helpers.py` — Misc helpers used across modules

- `assets/` — Static assets
  - `styles.css` — UI styling used by Streamlit

---

## 4. Detailed module responsibilities

- `app.py`:
  - Routes the Streamlit UI.
  - Ensures user is authenticated via `auth.auth` before showing analytics.
  - Imports and calls render functions from `analytics/*` modules.

- `auth/auth.py`:
  - Exposes login/signup functions.
  - Uses `auth.database` to persist users (SQLite).

- `data/data_fetcher.py`:
  - Wraps `yfinance` and local cache reads to supply time series priced data.
  - Respects cached files in `data/cached_data` to speed development.

- `data/preprocessing.py`:
  - Computes returns, rolling metrics, fills missing values, and ensures consistent index (DatetimeIndex).

- `data/newsfetcher.py`:
  - Pulls news via RSS feeds (Google News) and returns a DataFrame with columns like `headline`, `source`, `published`.

- `analytics/sentiment_analysis.py`:
  - Uses VADER (`vaderSentiment`) for quick polarity scoring of headlines.
  - Contains fallback behavior to use `nltk.sentiment.vader` if `vaderSentiment` is unavailable.
  - Produces sentiment distribution plots and insights.

- `analytics/forecasting.py`:
  - Trains ARIMA and Prophet models on historical price series.
  - Outputs forecast plots, confidence intervals, and error metrics.

---

## 5. Data sources

- Historical price data: `yfinance` (default). Cached CSVs in `data/cached_data/` used for development.
- News: Google News RSS (via `feedparser` and custom parsing in `data/newsfetcher.py`).

Privacy & credentials:
- This project currently does not include external API keys. If you add a provider that requires credentials, store them in environment variables and document them in `util/config.py` or use a `.env` pattern (do NOT commit secrets).

---

## 6. Tests & validation (suggested additions)

There are currently no unit tests in this repository. Recommended quick-start tests:
- Small unit tests for `data_preprocessing` (returns calculation, NaN handling)
- Tests for `sentiment_analysis` that mock headline inputs and validate polarity ranges
- Integration smoke test: import `app.py` and instantiate Streamlit components in a headless way (or run a smoke-check script that imports modules and runs key functions)

Consider adding `pytest` and a `tests/` directory.

---

## 7. Development workflow & conventions

- Python formatting: Use `black` and `isort` for consistent imports.
- Type hints: Add `mypy` checks if you wish to adopt stricter typing.
- Branching: Use feature branches, open PRs, and include a short description of changes.

---

## 8. Deployment

This project is primarily desktop/local. To deploy to a cloud host (Streamlit Cloud / Heroku / Docker):
- Create a `Procfile` (Heroku) or Dockerfile and pin Python version.
- Ensure `requirements.txt` is up-to-date.
- For Streamlit Cloud, `streamlit.toml` or `config.toml` may be used; secrets can be injected via the host's secret manager.

---

## 9. Troubleshooting

Common issues and fixes:

- ModuleNotFoundError for `vaderSentiment`:
  - Install with `pip install vaderSentiment` or ensure `requirements.txt` is installed in your venv.
  - The project also attempts to fall back to `nltk`'s VADER and downloads `vader_lexicon` automatically if missing.

- NLTK missing lexicon errors:
  - Run `python -m nltk.downloader vader_lexicon`

- Streamlit crashes on import:
  - Check dependency versions in `requirements.txt` and run `pip install -r requirements.txt` in a fresh venv.

---

## 10. Contributing

If you'd like to contribute:
- Fork the repo, create a feature branch, add tests for new functionality, and open a PR describing your changes.
- Keep changes small and focused; add doc updates when adding or changing functionality.

---

## 11. Next improvements (suggested roadmap)

- Add unit tests and CI (GitHub Actions).
- Add more data sources (CoinGecko API, exchange APIs) and optional API key patterns.
- Add end-to-end integration tests for forecasts and sentiment pipelines.
- Add notebook examples demonstrating model training and evaluation.
- Add a lightweight container/Docker setup for reproducible deployment.

---

## 12. License

See `LICENSE` at the repo root for license terms.


---

If you'd like, I can also:
- Break this doc into multiple pages (e.g., `docs/setup.md`, `docs/architecture.md`, `docs/development.md`).
- Add a small `CONTRIBUTING.md` and a `docs/` sidebar for easier navigation.
- Add unit tests and CI config.

Tell me which follow-ups you prefer and I will implement them next.