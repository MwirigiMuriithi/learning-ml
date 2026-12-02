# Phase 9 & 10 Blueprint
## Kenya Food Price Intelligence Platform (working name: **Bei**, Swahili for "price")

*An end-to-end capstone that turns real Kenyan market-price data into a deployed, monitored forecasting service.*

Last updated: 18 November 2026. Data-source facts were checked online on that date; anything marked **VERIFY** must be confirmed on Day 1 of the project (see Section 4.8).

---

## Table of contents

1. Executive summary
2. Choosing the project (your options, honestly compared)
3. The recommended project in detail
4. Data sources (what, where, how, caveats)
5. Architecture
6. Repository layout
7. Step-by-step build plan (Stages 0 to 9)
8. Modelling specification
9. Serving, packaging and deployment specification
10. MLOps: tracking, registry, monitoring, retraining, CI/CD
11. Dashboard specification
12. Testing strategy
13. Documentation and portfolio deliverables
14. Timeline
15. Risks and mitigations
16. Stretch goals
17. Appendix A: Phase 9/10 requirement traceability
18. Appendix B: Source links
19. Appendix C: Definition-of-done checklist

---

## 1. Executive summary

**What you build.** A service that answers: *"What will the price of commodity X be in market Y over the next 1 to 8 weeks, how uncertain is that, and is the model still trustworthy?"* It covers staples (maize, beans, Irish potatoes) and volatile perishables (tomatoes, kale, onions) across several Kenyan markets, using weekly price data from the national market information system plus rainfall, weather, fuel and exchange-rate covariates.

**Why this is stronger than the base Phase 10 brief.** The brief lists the right model families but leaves out the parts that separate a portfolio project from a coursework exercise:

| Gap in the base brief | What this blueprint adds |
|---|---|
| No named data source | Four price sources plus five covariate sources, with access notes and caveats |
| "Chronological validation" mentioned, not specified | Rolling-origin backtesting with leakage rules, a locked final test set and significance testing |
| "Confidence information" mentioned, not specified | Quantile and conformal prediction intervals, with coverage and pinball-loss evaluation |
| No external yardstick | A public benchmark: the agriBORA maize forecasting challenge dataset (Zindi), so you can state how you compare with a real competition task |
| Phase 9 treated as separate from Phase 10 | A "walking skeleton" strategy: you deploy a tiny version in Phase 9, then grow it into the capstone |
| Monitoring is a concept | Working drift detection (PSI and KS), rolling performance tracking and a retraining gate |
| Model is the product | The product is a service: API, dashboard, alerts, model card, CI/CD |

**Core engineering ideas.**
1. **Walking skeleton first.** Week 18 ends with a deployed Docker container that serves a forecast for one series (white maize, Nairobi). Everything afterwards is growth, not a rewrite.
2. **Leakage-safe by construction.** Every feature is computed only from data available at the forecast origin. Tests enforce it.
3. **Baselines are the bar.** A model ships only if it beats naive and seasonal-naive baselines on rolling-origin backtests, not on a single split.
4. **Uncertainty is a first-class output.** Every forecast returns an 80% and a 95% interval.
5. **Monitoring closes the loop.** Actual prices arrive weekly, so forecast errors become measurable within 1 to 8 weeks. That makes performance monitoring real rather than theoretical.

---

## 2. Choosing the project

You asked for new or better ideas, with real data. I compared your agricultural price brief against alternatives, plus the four ideas from the earlier brainstorm (fraud/AML, energy dispatch, ICU early warning, e-commerce pricing). The deciding criterion is the one you set: **real data and a real-world problem**.

### 2.1 Comparison matrix

| # | Project | Real, open data? | Fits Phase 9/10 (API, drift, retraining)? | Local relevance | Main risk | Verdict |
|---|---|---|---|---|---|---|
| **A** | **Kenya Food Price Intelligence** (upgraded version of your brief) | **Yes.** National price system, WFP/HDX, World Bank estimates, a ready benchmark dataset | **Excellent.** Weekly ground truth arrives, so drift and performance monitoring are measurable | Very high | Scraping/format changes at the source | **Recommended** |
| B | County food-insecurity early warning (rainfall and price features to predict IPC phase) | Yes: FEWS NET classification shapefiles, CHIRPS rainfall | Medium. Labels are published only a few times a year, so retraining and monitoring are slow | High | Very few labels per county; mostly a geospatial classification exercise | Use as a **stretch module** of A, not a separate capstone |
| C | Financial inclusion / digital-finance segmentation (FinAccess survey) | Partly. Report and dashboard are public; microdata access via the national data archive may need registration or a request (**VERIFY**) | Weak. It is a cross-sectional survey, so there is no live stream and little drift story | High | Data access delay; survey weights complicate modelling | Good for a *second* portfolio piece |
| D | Nairobi air-quality (PM2.5) forecasting | Yes: community and embassy monitors via the WAQI platform (free API token) and OpenAQ | Good: real-time stream | High | The platform states that its data is unvalidated; station history may be short or gappy (**VERIFY**) | Good alternative if you want sensors and streaming |
| E | Mobile-money fraud / AML engine | **No.** No public real transaction data, so you would be generating synthetic data | Strong engineering story | High | Fails your "real data" test | Skip (or do as a clearly labelled synthetic side project) |
| F | ICU deterioration early warning | Real clinical datasets exist but, as far as I know, need credentialed access and ethics training before download | Strong | Lower for Kenya | Access delay; high-stakes domain | Skip for a time-boxed capstone |
| G | Renewable-grid dispatch optimizer | Weather data is open (NASA POWER) but real Kenyan mini-grid load data is not public as far as I found | Strong | High | Demand side would be synthetic | Skip |
| H | E-commerce dynamic pricing / elasticity | No open Kenyan marketplace data | Strong | Medium | Synthetic data again | Skip |

### 2.2 Why A wins

1. **The data is real, public and Kenyan.** The Kenya Agricultural Market Information System (KAMIS) captures wholesale, retail and farm-gate prices and supply volumes for more than 150 products, with five markets in each of the 47 counties (per its own "about" page). Historic series from WFP, and modelled series from the World Bank, give you cross-checks.
2. **It has a built-in benchmark.** The agriBORA Commodity Price Forecasting Challenge on Zindi (now completed) published KAMIS maize prices for 2021 to mid-2025 and weekly business-to-business white-maize transaction prices (October 2023 to October 2025), with the task of forecasting weekly average maize prices for Kiambu, Kirinyaga, Mombasa, Nairobi and Uasin Gishu, two consecutive weeks ahead. You can replicate that task as one of your evaluation suites.
3. **It naturally exercises every Phase 9 topic.** Persistence, APIs, pipelines, Docker, experiment tracking, registry, drift and retraining all have a concrete purpose here.
4. **The ground truth arrives on a schedule**, which is rare and valuable. In most capstones, "monitoring" is simulated. Here you can genuinely compute rolling forecast error.
5. **It is a crowded space, so differentiation matters.** At least one public project already runs XGBoost, LSTM and SARIMA on monthly-aggregated KAMIS data. Your differentiators are: weekly resolution, source-region weather covariates, probabilistic forecasts, a rigorous backtest against baselines and the Zindi benchmark, and a real MLOps loop.

### 2.3 What to do with the other ideas

- **Fold B into A** as the "spike early-warning" module (Section 16).
- **Keep C and D in a backlog** for a second portfolio project after the capstone.
- **If you still want a fraud or energy project**, label the data clearly as synthetic and treat it as an engineering exercise, not a data-science capstone.

---

## 3. The recommended project in detail

### 3.1 Problem statement

Smallholder farmers, aggregators, traders, county planners and consumers make decisions (when to harvest, where to sell, how much to stock) with little forward-looking price information. KAMIS publishes current prices but not forecasts. Bei produces calibrated short-term forecasts and tells users how much to trust them.

### 3.2 Users and what they get

| User | Question | Output |
|---|---|---|
| Farmer / cooperative | "Should I sell this week or hold for two weeks?" | 1 to 8 week forecast with a range, and a spike/drop risk flag |
| Aggregator / trader | "Which market will pay more next month?" | Side-by-side market forecasts and the wholesale-to-retail spread |
| County planner / NGO | "Where might prices spike?" | Early-warning list ranked by predicted rise |
| You (the engineer) | "Is the model still good?" | Drift and performance dashboard, retrain recommendation |

### 3.3 Scope tiers (cut from the bottom if time runs short)

**Tier 1: must ship (the base brief, done properly)**
- 3 commodities (white dry maize, Rosecoco beans, Irish potatoes) across 5 markets, wholesale and retail.
- Baselines, ARIMA/SARIMA, linear regression, random forest, XGBoost, LSTM, evaluated by rolling-origin backtest.
- Prediction intervals.
- FastAPI service, Docker, tests, documentation, GitHub repository.
- Simple dashboard.

**Tier 2: should ship (what makes it stand out)**
- Add perishables: tomatoes, kale, onions. Expand to 8 to 10 markets.
- Source-region rainfall and temperature covariates, fuel price and exchange-rate covariates.
- MLflow tracking and registry, drift detection, rolling performance monitor, retraining gate.
- GitHub Actions CI/CD.
- Zindi benchmark replication.

**Tier 3: stretch**
- Spike early-warning classifier.
- Wholesale-to-retail margin monitor.
- SMS or WhatsApp alert prototype.
- Swahili interface.
- Hierarchical forecast reconciliation across counties.

---

## 4. Data sources

### 4.1 Price sources (the target variable)

| ID | Source | What it contains | Coverage | Access | Role |
|---|---|---|---|---|---|
| P1 | **KAMIS** (Kenya Agricultural Market Information System, Ministry of Agriculture / KALRO), `kamis.kilimo.go.ke` | Market-level observations: commodity, classification, grade, market, county, wholesale price, retail price, supply volume, date. Farm-gate prices for some products | 150+ products; five markets per county in 47 counties; history varies by series (**VERIFY**) | Public web tables only (paged HTML). **Audit on 18 Nov 2026: automated access to the site was refused by the site's robots policy**, and I found no confirmed bulk export. A vendor page claims a download endpoint exists (unverified). Treat KAMIS as *data you request or export by hand*, not data you scrape; see Section 4.9 | **Primary if you can obtain it; otherwise optional** |
| P2 | **Zindi agriBORA challenge data** | `kamis_maize_prices.csv` (cleaned) and `kamis_maize_prices_raw.csv`, 2021 to mid-2025; `agriBORA_maize_prices.csv` (weekly white-maize B2B transaction prices, Oct 2023 to Oct 2025); small files with the final weeks of 2025 | Maize only; five target counties | Free Zindi account, accept competition terms. Check whether redistribution is allowed before putting any of it in a public repository (**VERIFY**) | **Walking-skeleton data and external benchmark** |
| P3 | **WFP Kenya food prices** on the Humanitarian Data Exchange | Monthly market prices (maize, beans, rice, sugar and more) compiled from government, FAO and WFP sources | January 2006 to August 2024 per the dataset page (CSV about 1.9 MB, licence CC BY-IGO). The page says it updates monthly but the listed range ends Aug 2024, so confirm the end date after download | Open download on HDX, no login | **Long history; cross-check; pre-2021 context** |
| P4 | **World Bank Real Time Food Prices (Kenya)** | Monthly market-by-commodity price estimates, partly machine-learning-imputed where observations are missing | Kenya, 229 markets, 2007 to April 2026 (version 2026-04-20), 53,360 rows in the market file | World Bank Microdata Library; may require a free login (**VERIFY**) | **Cross-check only.** Do **not** treat as ground truth because some values are modelled |
| P5 | **Fair Food Price Monitor (Kenya) monthly reports** | Monthly PDF reports on wholesale and retail prices (KES/kg) by region from a daily market survey; commentary on margins, transport costs and seasonality | Reports from 2021 to 2026 | Public PDFs on the food-security portal | **Qualitative validation and margin context.** Use to sanity-check your numbers, not as a feed |
| P6 | **Kenya Open Data legacy dataset** (2015 Q1/Q2 wholesale and retail prices by town) | Town, commodity, grade, price, quantity | Two quarters of 2015 | Open data portal | Optional: teaching example for messy-data cleaning |

**Recommended use:**
- **Phase 9 walking skeleton:** P2 (one CSV, one commodity, clean).
- **Capstone core:** P1 (KAMIS) for the multi-commodity, multi-market panel.
- **Validation and context:** P3, P4, P5.

### 4.2 Weather and climate covariates (the "why prices move" features)

| ID | Source | Variables | Resolution | Access |
|---|---|---|---|---|
| W1 | **CHIRPS** (Climate Hazards Center, UC Santa Barbara) | Rainfall (mm) | 0.05 degree (about 5 km); daily, pentad, dekad and monthly; 1981 to near-present | Public domain. Download from the CHC data server, or use Google Earth Engine (dataset id `UCSB-CHC/CHIRPS/V3/DAILY_RNL`) or Digital Earth Africa. Version 3 is current; check which version you use and cite it |
| W2 | **NASA POWER** | Temperature (`T2M`, `T2M_MAX`, `T2M_MIN`), shortwave radiation (`ALLSKY_SFC_SW_DWN`), corrected precipitation (`PRECTOTCORR`), humidity (`RH2M`), wind | Daily point data, 1981 onwards (per its documentation) | Free REST API, no authentication, endpoints under `/api/temporal/daily/point`. NASA asks for an acknowledgement line in publications (see their FAQ) |
| W3 | **Vegetation index (NDVI)** | Greenness anomaly as a proxy for crop condition | 250 m to 500 m, 8 to 16 day composites | Typically via MODIS products on Google Earth Engine or Digital Earth Africa (**VERIFY** the exact product id you choose) |

**Design rule (this is where most students go wrong):** price in *Nairobi* depends on rainfall in the *supply regions* (for example the maize belt in the Rift Valley, or potato and vegetable areas in the central highlands), not on rainfall in Nairobi itself. Create a config file that maps each commodity-market pair to its **source counties**, then aggregate CHIRPS over those counties with a **4 to 16 week lag**.

### 4.3 Macro and cost covariates

| ID | Source | Variables | Frequency | Notes |
|---|---|---|---|---|
| M1 | **EPRA** (Energy and Petroleum Regulatory Authority) | Maximum pump prices for petrol, diesel and kerosene by town | Monthly review; prices apply from the 15th to the 14th of the next month | Published in press-release PDFs with an annex table by town and a table of the USD/KES rate used. Parse the PDFs or key them in by hand. Use Nairobi and Mombasa. Forward-fill within each validity window |
| M2 | **Central Bank of Kenya** | USD/KES exchange rate, Central Bank Rate, lending and deposit rates | Daily/weekly/monthly | Public website; resample to weekly |
| M3 | **KNBS** (Kenya National Bureau of Statistics) | CPI and food inflation | Monthly | Use as context and as a slow macro feature; publication lags mean you must lag it correctly |

### 4.4 Calendar features (free, no download)

- ISO week of year (as sine and cosine terms, so December and January are neighbours).
- Long-rains (roughly March to May) and short-rains (roughly October to December) season flags. Define them in config and cite a source in your documentation.
- School-opening weeks (a documented demand driver for staples in the January reports).
- Ramadan/Eid and Christmas/New Year weeks.
- Public holidays.

### 4.5 Optional context data for stretch work

| Source | Use |
|---|---|
| **FEWS NET** Kenya acute food insecurity classification (shapefiles and GeoJSON, published every few months) | Labels or context for the county early-warning module |
| **FinAccess** household survey (28,275 households, all 47 counties, 2024 edition) and the Kenya National Data Archive | Second portfolio project (project C) |
| **WAQI / OpenAQ** air-quality APIs | Second portfolio project (project D) |

### 4.6 Known data-quality traps (design for these from Day 1)

1. **Missing grade or classification.** KAMIS rows sometimes show no grade, so wholesale and retail may not refer to the same grade. Record this as a flag; never silently mix grades.
2. **Units.** Prices may be quoted per kg, per 90 kg bag, per crate or per bunch. Normalise everything to KES/kg with a documented conversion table, and keep the original unit column.
3. **Several varieties per commodity.** Beans alone have many varieties (Rosecoco, Mwitemania, Nyayo, Njahi and others). Choose one variety per series and document the choice.
4. **Irregular reporting.** Some market-weeks are missing; some rows are duplicated; some prices are obvious typos (a factor-of-ten error).
5. **Market naming drift.** The same market can appear under slightly different names. Build a canonical market table.
6. **Survivorship.** Markets that stop reporting vanish from recent data. Keep a record of first and last report dates.
7. **Revisions.** Modelled sources (P4, NASA POWER) can be revised. Store the download date and version with every raw file.

### 4.7 Series selection rule

Do not pick series by hand. Use a rule you can defend:

> Keep a (market, commodity, price type) series if it has at least **80% weekly completeness** over a window of at least **3 years**, no gap longer than **6 consecutive weeks** in the last **12 months**, and a defined unit conversion.

Then report how many candidate series passed. This also becomes a "coverage" slide in your final presentation.

### 4.8 Day-1 verification checklist (do this before writing any modelling code)

- [ ] Run `python scripts/data_gate.py` and read `data/data_gate_report.md` first (Section 4.9).
- [ ] Open KAMIS in a browser. Note whether a CSV or Excel export exists and whether it needs a login. **Do not scrape it** unless the site's robots policy and terms allow it or the owner gives written permission; otherwise request a historical export.
- [ ] Download the Zindi files and record file sizes, date ranges and column names. Read the competition rules regarding data reuse.
- [ ] Download the WFP Kenya file from HDX and record its latest date.
- [ ] Request or log in for the World Bank Kenya file if needed.
- [ ] Test one NASA POWER call and one CHIRPS download for a single county centroid.
- [ ] Record all of this in `docs/data_inventory.md` with date, URL, licence note and file hash.

*If KAMIS cannot be obtained (this is now the likely case without an owner export), Plan B is: Zindi maize files (P2) plus WFP (P3) plus World Bank (P4) for the multi-commodity panel. You lose weekly resolution for non-maize commodities, but the project remains real-data and defensible. State this honestly in the report.*

### 4.9 Availability audit (18 November 2026) and the data gate

I checked each source from the public web. My environment could not download files from these sites, so **nothing below has been downloaded and parsed by me yet**. "Confirmed" means the page, file listing or sample rows were visible.

| Source | What I confirmed | What I could not confirm | Status |
|---|---|---|---|
| **KAMIS** | Data is live and recent (listings dated into October 2026). Columns: commodity, classification, grade, sex, market, wholesale, retail, supply volume, county, date. Prices are text such as `48.89/Kg`, missing values are `-`, livestock use `/Head`. Duplicate-looking rows exist | Bulk export; permission to scrape (automated fetch was refused by robots policy); how far back the history goes | **Access unresolved** |
| **WFP Kenya prices (HDX)** | CSV, about 1.9 MB, Jan 2006 to Aug 2024, public, CC BY-IGO, monthly market-level prices from government and WFP sources | Exact column list and per-commodity completeness (the gate script checks this) | **Available** |
| **HDX Kenya rainfall (CHIRPS) and NDVI, subnational** | Listed on HDX (posted April 2026): county-level rainfall indicators from the Climate Hazards Center with WFP, and NDVI indicators from NASA with WFP | File structure | **Available, saves you the raster work** |
| **NASA POWER** | Public API with documented endpoints, no authentication | A live call from my side | **Available (test with the gate)** |
| **World Bank Real Time Food Prices** | Kenya file `KEN_RTFP_mkt_...csv`, 229 markets, 2007 to Apr 2026, 53,360 rows; partly modelled | Whether a free login is required | **Probably available** |
| **Zindi agriBORA files** | Files are listed (KAMIS maize 2021 to mid-2025, agriBORA weekly white maize Oct 2023 to Oct 2025) | Download needs a Zindi account and acceptance of rules; reuse terms | **Available with signup** |

**What this means for the project**

1. **A monthly, multi-commodity project is feasible today** from WFP (history), the World Bank file (recent months, cross-check) and the HDX rainfall and NDVI files, with no scraping.
2. **Weekly resolution depends on two things you can obtain legitimately:** the Zindi maize files (maize only, weekly, to mid-2025) and/or an export from KAMIS's owner. Email the Kenya Agricultural and Livestock Research Organization (KALRO) / the Ministry's KAMIS team to ask for a historical export for research use and state your purpose. Time-box this to one week and build on the monthly data meanwhile.
3. **Do not design the capstone around scraping KAMIS.** If a policy or terms change allows it later, treat it as a bonus.
4. **Modelling consequence:** with monthly data, use horizons of 1, 2, 3 and 6 months; seasonal period 12; 24 to 36 months minimum training window; lags 1, 2, 3, 6, 12. The method in Sections 8 to 10 is unchanged. Weekly maize becomes the "high-resolution case study" and the Zindi benchmark replication.

**The data gate.** Run `python scripts/data_gate.py` (included with this blueprint). It downloads the WFP file, profiles how many monthly series are long and complete enough to model, tests NASA POWER, searches HDX for the rainfall and NDVI files, reads (but never scrapes) KAMIS's robots.txt, looks for your manually downloaded Zindi files, and writes `data/data_gate_report.md` with a GO / CONDITIONAL GO / NO-GO verdict.

**Go / no-go rule (decide before running it):**
- **GO:** WFP file profiles with at least 20 qualifying monthly series (60+ months, 80%+ complete) **and** NASA POWER responds **and** you have Zindi files or KAMIS permission.
- **CONDITIONAL GO:** the first two pass; weekly data still pending. Build the monthly project.
- **NO-GO:** WFP fails or yields fewer than 20 qualifying series. Switch to the fallback (Nairobi PM2.5 forecasting from air-quality sensors, or a rainfall-and-price food-insecurity early-warning project using the FEWS NET and HDX data), and re-run a gate for that source first.


---

## 5. Architecture

```
                         ┌───────────────────────────────────────────────┐
  DATA SOURCES           │                 BATCH PIPELINES               │
  KAMIS / Zindi / WFP ──►│  ingest ─► raw/ ─► clean ─► panel (parquet)   │
  CHIRPS / NASA POWER ──►│                      │                        │
  EPRA / CBK / KNBS  ───►│                      ▼                        │
                         │   features ─► train/backtest ─► MLflow        │
                         │                      │         (runs+registry)│
                         └──────────────────────┼────────────────────────┘
                                                ▼
                                   models/<version>/  (joblib + metadata)
                                                │
         ┌──────────────────────────────────────┼────────────────────────┐
         │                 SERVING              ▼                        │
         │   FastAPI  ◄── loads champion ── Model registry (alias)       │
         │   /v1/forecast  /v1/predict  /v1/history  /v1/observations    │
         │        │                │                                     │
         │        ▼                ▼                                     │
         │  Feature store     Prediction log ──► Monitoring jobs         │
         │  (SQLite/Postgres)  (every request)   • data drift (PSI, KS)  │
         │                                       • rolling error vs      │
         └───────────────────────────────────────  actuals (MAE, rMAE)  ─┘
                      │                           • retrain gate
                      ▼
              React/TS (or Streamlit) dashboard  ◄── API
```

**Two modes of prediction (so you satisfy the Phase 9 assignment literally and also build something realistic):**

1. **Stateless:** `POST /v1/predict` accepts the last N weeks of prices in the request body and returns a forecast. This is the "accept input data, return predictions" assignment.
2. **Stateful:** `POST /v1/forecast` accepts only a series key (commodity, market, price type) and an optional `as_of` date; the service looks up history and covariates from its own store. This is how real clients would use it.

---

## 6. Repository layout

```
bei-price-intelligence/
├── README.md                    # What, why, quickstart, architecture, results summary
├── pyproject.toml               # Package metadata, ruff/pytest config
├── requirements.in              # Direct dependencies
├── requirements.lock            # Fully pinned (pip-compile or uv pip compile)
├── Makefile                     # make data | features | train | test | api | docker | monitor
├── Dockerfile                   # Multi-stage, non-root
├── docker-compose.yml           # api, mlflow, postgres (optional), dashboard
├── .env.example                 # Documented environment variables (never commit .env)
├── .dockerignore  .gitignore  .pre-commit-config.yaml
│
├── configs/
│   ├── series.yaml              # Commodities, markets, price types, units, source counties
│   ├── features.yaml            # Lags, windows, covariate lags, calendar definitions
│   ├── models.yaml              # Hyperparameter grids and seeds
│   └── monitoring.yaml          # PSI/KS thresholds, retrain gate rules
│
├── data/                        # NOT committed (use download scripts + manifest)
│   ├── raw/                     # Immutable downloads, one folder per source and date
│   ├── interim/                 # Cleaned per-source tables
│   ├── processed/               # Final weekly panel, feature tables (parquet)
│   └── manifest.json            # Source URL, download date, sha256, row counts
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_baselines_and_stats.ipynb
│   ├── 04_ml_models.ipynb
│   ├── 05_lstm.ipynb
│   ├── 06_evaluation_and_selection.ipynb
│   └── 07_zindi_benchmark.ipynb
│
├── src/bei/
│   ├── __init__.py
│   ├── config.py                # Pydantic settings (env + yaml)
│   ├── data/
│   │   ├── ingest_kamis.py      # Fetch + cache raw
│   │   ├── ingest_zindi.py      # Load the competition CSVs from a local path
│   │   ├── ingest_covariates.py # CHIRPS, NASA POWER, EPRA, CBK
│   │   ├── clean.py             # Standardise columns, units, markets, outliers
│   │   └── panel.py             # Weekly panel with complete index
│   ├── features/
│   │   ├── build.py             # Leakage-safe feature builder
│   │   └── calendar.py          # Seasons, holidays, school terms
│   ├── models/
│   │   ├── baselines.py         # Naive, seasonal naive, moving average
│   │   ├── statistical.py       # ETS, ARIMA, SARIMA wrappers
│   │   ├── ml.py                # Ridge, RF, XGBoost/LightGBM (global, direct multi-horizon)
│   │   ├── lstm.py              # PyTorch global LSTM
│   │   ├── intervals.py         # Quantile heads + conformal calibration
│   │   └── ensemble.py          # Forecast combination
│   ├── evaluation/
│   │   ├── folds.py             # Rolling-origin splitter
│   │   ├── metrics.py           # MAE, WAPE, rMAE, pinball, coverage
│   │   └── tests_stat.py        # Diebold-Mariano
│   ├── training/
│   │   ├── train.py             # CLI: train + log to MLflow + write artifact
│   │   └── promote.py           # Champion/challenger gate
│   ├── serving/
│   │   ├── api/
│   │   │   ├── main.py          # App factory, lifespan, middleware
│   │   │   ├── schemas.py       # Pydantic v2 models
│   │   │   └── routes/{health,meta,forecast,predict,history,observations,monitoring}.py
│   │   ├── registry.py          # Loads and validates artifacts
│   │   ├── store.py             # Feature/history store (SQLite then Postgres)
│   │   └── predictor.py         # Inference pipeline
│   └── monitoring/
│       ├── drift.py             # PSI, KS
│       ├── performance.py       # Rolling error vs actuals
│       └── report.py            # JSON/HTML monitoring report
│
├── models/                      # Artifacts (or pull from MLflow/S3 at build time)
│   └── bei-global-gbm/
│       └── 2026.12.0/
│           ├── model.joblib
│           ├── metadata.json    # Version, git SHA, data hash, metrics, feature schema
│           └── residuals.parquet# For conformal intervals
│
├── dashboard/                   # React + TypeScript (Vite) or app/dashboard.py (Streamlit)
├── tests/{unit,integration,api,data}/
├── docs/
│   ├── data_inventory.md  data_card.md  model_card.md  evaluation_report.md
│   ├── architecture.md  api.md  runbook.md  decisions/ (ADR-001-*.md …)
│   └── limitations_and_ethics.md
└── .github/workflows/{ci.yml,retrain.yml}
```

---

## 7. Step-by-step build plan

Every stage has: **Goal**, **Tasks**, **Outputs**, **Definition of done (DoD)**. Do not move on until the DoD is met.

### Stage 0. Project setup (half a day)

**Goal:** a reproducible, version-controlled project skeleton.

**Tasks**
1. Create the GitHub repository (`bei-price-intelligence`). Add a README with a one-paragraph description and a "status" line you update weekly.
2. Create the folder layout from Section 6. Add `.gitignore` (data, models large files, `.env`, notebooks checkpoints).
3. Create a virtual environment with Python 3.11 or 3.12. Pin dependencies: `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `xgboost` or `lightgbm`, `torch`, `mlflow`, `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `joblib`, `httpx`, `pytest`, `ruff`, `pyarrow`, `pyyaml`. Optional: `statsforecast`, `evidently`, `pre-commit`.
4. Produce `requirements.lock` (with `pip-compile` or `uv pip compile`) so builds are identical on your laptop, in CI and in Docker.
5. Add `pre-commit` hooks (ruff, trailing whitespace, large-file check). Add a `Makefile` with placeholders.
6. Write `docs/decisions/ADR-001-project-scope.md` (what is in and out; one page).

**Outputs:** repo skeleton, lockfile, first commit, ADR-001.

**DoD:** `make test` runs (even with zero tests) on a clean clone; CI is green.

---

### Stage 1. Walking skeleton: Phase 9 on one series (Weeks 18 and 19)

**Goal:** deploy *something real* end to end before the capstone grows. This stage *is* the Phase 9 practical assignment.

**Scope:** white maize, Nairobi, wholesale, 1-week and 4-week horizons, using the Zindi KAMIS maize CSV.

**Tasks (Week 18)**
1. Load `kamis_maize_prices.csv`; inspect columns; filter to white maize in Nairobi; aggregate to a weekly mean in KES/kg.
2. Build a tiny feature set (lags 0, 1, 2, 4; rolling mean 4; week-of-year sine/cosine).
3. Train two models: **seasonal-naive/naive baseline** and **Ridge regression** on the log-return target. Evaluate on the **last 26 weeks, chronologically**.
4. **Persist** the model with `joblib` plus a `metadata.json` (model name, version `0.1.0`, training date, git SHA, feature list, metrics, library versions).
5. Build FastAPI with `GET /health/live` and `POST /v1/predict` (Pydantic request: list of the last N weekly prices; response: forecast, model version).
6. Write 5 tests: valid request, too-short history, negative price (422), unknown horizon (422), health check.
7. Write the **Dockerfile** (multi-stage, non-root, health check) and run `docker run -p 8000:8000 bei:0.1.0`. Call it with `curl`.

**Tasks (Week 19)**
1. Wrap preprocessing and model in **one scikit-learn `Pipeline`** so training and inference share the same code path.
2. Add **MLflow** locally: log parameters, metrics and the artifact for every run; register the model; use an alias (for example `champion`).
3. Add a **drift check** (PSI on the recent 12 weeks vs the training window) and a `GET /v1/monitoring/drift` endpoint.
4. Add GitHub Actions: lint, test, build Docker image.
5. Write a one-page "what I learned and what broke" note. This becomes raw material for the final write-up.

**Outputs:** deployable container, 5 or more passing tests, MLflow run history, CI badge.

**DoD:** a stranger can clone the repo, run `docker compose up`, call `/v1/predict` and get a forecast in under 5 minutes using only the README.

---

### Stage 2. Data acquisition (about 1 week)

**Goal:** an immutable, documented raw data lake for every source.

**Tasks**
1. Complete the **Day-1 verification checklist** (Section 4.8) and write `docs/data_inventory.md`.
2. **KAMIS ingestion** (`ingest_kamis.py`):
   - Request commodity-market-date-range slices; save each raw response to `data/raw/kamis/<download_date>/...`.
   - Make the script **idempotent and resumable** (skip slices already downloaded).
   - Log failures; never overwrite raw files.
3. **Zindi, WFP, World Bank files:** copy to `data/raw/<source>/<download_date>/` and record them in `data/manifest.json` (URL, download date, SHA-256, rows, date range).
4. **Covariates:**
   - CHIRPS: choose source counties per commodity (config), extract county-mean rainfall for each pentad or dekad.
   - NASA POWER: one request per representative point per source region for the agroclimatology variables.
   - EPRA: build a small table `effective_from, effective_to, petrol_nairobi, diesel_nairobi, usd_kes_used` from the monthly press releases.
   - CBK: USD/KES weekly mean.
5. Write a **data card draft** (`docs/data_card.md`): source, owner, licence, collection method, known limitations.

**Outputs:** `data/raw/*`, `manifest.json`, `data_inventory.md`, draft data card.

**DoD:** deleting `data/interim` and `data/processed` and re-running `make data` reproduces everything from raw.

---

### Stage 3. Cleaning and panel construction (about 1 week)

**Goal:** one tidy weekly panel: `week, market, commodity, price_type, price_kes_kg, volume_kg, is_imputed, quality_flag`.

**Tasks**
1. **Standardise** column names and types (typical raw columns include commodity, classification, grade, market, county, wholesale, retail, supply volume, date; confirm against your files).
2. **Normalise units** to KES/kg using a documented conversion table in `configs/series.yaml`. Keep the original unit.
3. **Canonicalise markets and commodities** (single naming table; list every alias).
4. **Resolve duplicates:** same series and date with multiple rows becomes the median, with a count column.
5. **Outlier handling:**
   - Flag (do not silently delete) values where `|log(price) − rolling_median_8|` exceeds a robust threshold (for example 5 times the rolling MAD).
   - Mark clear unit/typo errors (factor-of-10 jumps that revert next week) as `quality_flag = "suspect"` and set price to missing.
6. **Weekly aggregation:** week starts on Monday; weekly mean of daily or irregular observations; keep `n_obs`.
7. **Complete the index:** every series gets every week; missing values stay `NaN` (do not forward-fill indefinitely). Allow forward-fill for at most 2 weeks and mark `is_imputed = True`.
8. **Apply the series selection rule** (Section 4.7). Save a table of kept and dropped series with reasons.
9. **Data tests** (pandera or plain pytest): no negative prices, no duplicate keys, week is Monday, units are KES/kg, price within plausible bounds per commodity.

**Outputs:** `data/processed/panel.parquet`, series inclusion table, data tests.

**DoD:** data tests pass; a summary notebook shows weekly completeness per series and the number of retained series.

---

### Stage 4. Exploratory data analysis (about 4 days)

**Goal:** understand structure well enough to justify every modelling choice.

**Analyses to include (each as a figure plus one sentence of interpretation):**
1. Coverage heatmap: series by week, coloured by presence.
2. Price time series per commodity, all markets overlaid; mark known stress periods (for example the 2022 food-price spike that pushed national food inflation to a six-year high).
3. **Seasonality:** average log-price deviation by week of year; STL decomposition (period 52) for 3 to 4 representative series.
4. **Stationarity:** ADF and KPSS tests on log prices and on log-returns; justify differencing.
5. **Autocorrelation:** ACF and PACF at lags up to 60 weeks.
6. **Volatility:** rolling standard deviation of weekly log-returns by commodity (staples vs perishables).
7. **Cross-market relationships:** correlation of weekly returns between markets, lead-lag analysis (does Nairobi lead Kisumu?).
8. **Wholesale-to-retail spread:** distribution and seasonality; fraction of weeks with negative or implausible spread.
9. **Covariate relationships:** cross-correlation of price returns against lagged rainfall anomaly (0 to 20 weeks); fuel and exchange rate versus staple prices.
10. **Missingness patterns:** are gaps random or clustered (public holidays, market closures, system outages)?

**Outputs:** `02_eda.ipynb`, a one-page "EDA findings" section for the report listing 8 to 10 concrete findings that drive features (for example "staples show annual seasonality and persistence; perishables show higher volatility and short memory").

**DoD:** every feature family in Stage 5 is justified by at least one EDA finding.

---

### Stage 5. Feature engineering (about 4 days)

**Goal:** a leakage-safe feature table for each forecast horizon. Full specification and code are in Section 8.

**Tasks**
1. Implement `features/build.py` exactly per Section 8.2 (origin-based features, log-return target).
2. Add covariate features with **explicit availability lags** (weather is known with a short delay; CPI is published with a lag).
3. Add calendar features from `calendar.py`.
4. Write **leakage tests**: (a) perturbing future prices must not change any feature at the origin; (b) the maximum `target_week` in any training fold must not exceed the fold cutoff.
5. Document every feature in `docs/feature_dictionary.md` (name, definition, availability lag, rationale, EDA reference).

**Outputs:** `data/processed/features_h{1,2,4,8}.parquet`, feature dictionary, leakage tests.

**DoD:** leakage tests pass and fail when you deliberately introduce a leak (prove the test works).

---

### Stage 6. Baselines and statistical models (about 4 days)

**Goal:** establish the bar every other model must clear.

**Models (see Section 8.3):** naive, seasonal naive (52 weeks), moving average (4 and 8 weeks), ETS, ARIMA, SARIMA.

**Tasks**
1. Implement each as a function `fit_predict(train_series, horizon) -> forecast`.
2. Run the **rolling-origin backtest** (Section 8.4) over all retained series.
3. For ARIMA/SARIMA, choose orders by AIC on the training window only (inside each fold), or use `statsforecast` for fast automatic selection. Document runtime.
4. Save fold-level predictions to `reports/backtests/<model>.parquet` (never keep only summary numbers).

**Outputs:** backtest predictions and metrics for baselines and statistical models.

**DoD:** a table of rMAE, WAPE and coverage by commodity and horizon; you can say which baseline is hardest to beat for each commodity.

---

### Stage 7. Machine learning and deep learning models (about 1.5 weeks)

**Goal:** train global models that borrow strength across series.

**Models (Section 8.5):** Linear/Ridge regression, Random Forest, XGBoost or LightGBM (point and quantile), global LSTM.

**Tasks**
1. Train **global** models (one model across all series, with series identifiers and series-level statistics as features) using a **direct multi-horizon** strategy (one model per horizon, or horizon as a feature).
2. Tune hyperparameters with **time-aware** search: use the rolling-origin folds, not random K-fold. Keep the search small and logged.
3. Train the LSTM with a fixed lookback window (for example 52 weeks), per-series normalisation, a quantile (pinball) loss head, early stopping on a validation block that is *after* the training block, and fixed seeds. Treat it as a challenger, not the favourite.
4. Add **conformal calibration** to point models so they also produce intervals (Section 8.6).
5. Log **every run** to MLflow with tags: `stage`, `model_family`, `horizon`, `data_hash`, `git_sha`.
6. Compute permutation importance and SHAP values for the best tree model, and check they agree with domain sense (for example lag-0 price and seasonality dominate; rainfall lags matter more for perishables).

**Outputs:** MLflow experiment with 30 to 100 logged runs; backtest predictions for all models.

**DoD:** each model family has fold-level predictions on exactly the same folds and series as the baselines.

---

### Stage 8. Evaluation and model selection (about 1 week)

**Goal:** choose the champion with evidence, and be honest about where it fails.

**Tasks**
1. Aggregate metrics per model by horizon, commodity, market, season and volatility regime.
2. Run **Diebold-Mariano tests** (with the small-sample correction) for each candidate against the best baseline.
3. Evaluate **intervals**: empirical coverage at 80% and 95%, mean interval width, pinball loss.
4. **Ablation studies:** remove weather; remove macro; remove cross-market features; show which add value.
5. **Stress test:** report performance specifically during the high-volatility periods; show errors during the worst 10 weeks per commodity.
6. Evaluate on the **locked final test set** (last 6 months, untouched until now) exactly once for the shortlisted models. Never tune after seeing it.
7. Run the **Zindi benchmark replication** (Section 8.8) with the same model.
8. Select the champion using a **pre-declared rule** (Section 8.7). Write the decision as `docs/decisions/ADR-00X-model-selection.md`.
9. Write the **evaluation report** (Section 13) and the **model card**.

**Outputs:** evaluation report, model card, champion artifact, ADR.

**DoD:** the report states, with numbers, whether complex models beat simple baselines. If they do not, that is a valid and valuable result.

---

### Stage 9. Productionise, monitor, document (about 2 weeks)

**Goal:** turn the champion into a monitored service. Details in Sections 9 to 13.

**Tasks**
1. Package the champion (Section 9.1). Register it in MLflow with alias `champion`.
2. Implement the full API (Section 9.2) and the feature/history store.
3. Implement monitoring jobs and the retrain gate (Section 10).
4. Build the dashboard (Section 11).
5. Containerise everything with Docker Compose; deploy to a cloud or VPS (Section 9.5).
6. Finish tests (Section 12), CI/CD, documentation and portfolio materials (Section 13).
7. Run a **fire drill**: inject a synthetic price shock, confirm the drift alert fires, confirm the retrain gate evaluates a challenger, and record the outcome in the runbook.

**DoD:** Appendix C checklist is fully ticked.

---

## 8. Modelling specification

### 8.1 Forecast definition

| Item | Specification |
|---|---|
| Series key | `(market, commodity, price_type)` where price type is wholesale or retail |
| Frequency | Weekly (Monday-start) |
| Unit | KES per kg |
| Horizons | 1, 2, 4 and 8 weeks ahead (the Zindi benchmark uses 2 consecutive weeks) |
| Origin | The last week for which the price is observed |
| Model target | `y = log(price[t+h]) − log(price[t])` (log-return over the horizon). Convert back with `price[t] · exp(ŷ)` |
| Why log-return | Stabilises variance, removes level differences across commodities, makes one global model sensible |
| Strategy | **Direct multi-horizon:** a separate model (or a horizon feature) per horizon, no recursive error accumulation |
| Loss for point forecasts | Absolute error (price errors are skewed, so avoid optimising squared error only) |

### 8.2 Leakage-safe feature builder (tested reference implementation)

**Rules**
1. A row represents an **origin week** `t`. All features use data with timestamp ≤ `t`.
2. The target is `y` at `t+h`. The row's `target_week = t + h`.
3. Calendar features may use the **target week** (the calendar is known in advance).
4. Covariates carry an explicit **availability lag**: weather aggregated up to `t − 1`, fuel price known from its effective date, CPI lagged by its publication delay.
5. Training rows for a fold with cutoff `T` must satisfy `target_week ≤ T` (so no label is "from the future").

```python
# src/bei/features/build.py
import numpy as np
import pandas as pd

LAGS = [0, 1, 2, 3, 4, 8, 12, 26, 52]   # lag_0 is the latest observed value at the origin
ROLL = [4, 8, 13]
KEYS = ["market", "commodity", "price_type"]


def complete_weekly_index(df: pd.DataFrame) -> pd.DataFrame:
    """df has market, commodity, price_type, week (Monday), price. Every series gets every week."""
    weeks = pd.date_range(df["week"].min(), df["week"].max(), freq="W-MON")
    out = []
    for key, g in df.groupby(KEYS, sort=False):
        g = g.set_index("week")["price"].reindex(weeks).rename_axis("week").reset_index()
        g[KEYS] = key
        out.append(g)
    return pd.concat(out, ignore_index=True)


def add_features(g: pd.DataFrame, horizon: int) -> pd.DataFrame:
    g = g.sort_values("week").copy()
    s = np.log(g["price"])
    for k in LAGS:
        g[f"lag_{k}"] = s.shift(k)
    for w in ROLL:
        r = s.rolling(w, min_periods=int(np.ceil(0.75 * w)))
        g[f"roll_mean_{w}"] = r.mean() - s            # distance of today from recent average
        g[f"roll_std_{w}"] = r.std()
    g["mom_4"] = s - s.shift(4)
    g["gap_52"] = s - s.rolling(52, min_periods=40).mean()
    g["n_missing_13"] = g["price"].isna().rolling(13, min_periods=1).sum()

    g["horizon"] = horizon
    g["target_week"] = g["week"] + pd.Timedelta(weeks=horizon)
    woy = g["target_week"].dt.isocalendar().week.astype(int)
    g["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    g["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)

    g["y"] = s.shift(-horizon) - s                   # target: log-return over the horizon
    return g.dropna(subset=["lag_0"])                # need an observed price at the origin


def build_supervised(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    return pd.concat(
        [add_features(g, horizon) for _, g in panel.groupby(KEYS, sort=False)],
        ignore_index=True,
    )
```

**Further feature families to add (Tier 2), each with its availability lag documented:**

| Family | Examples | Notes |
|---|---|---|
| Spread | `retail − wholesale` (log), spread z-score | Only where both price types exist at the origin |
| Cross-market | Mean log-return of *other* markets over the last 1, 4 weeks; Nairobi lag-1 return | Excludes the series itself |
| Source-region rainfall | Anomaly vs the 1981-2020 climatology for the source counties, at 4, 8, 12, 16 week lags; 3-month standardised precipitation index | See Section 4.2 design rule |
| Temperature / radiation | Anomalies, lagged | From NASA POWER |
| Vegetation | NDVI anomaly lagged 4 and 8 weeks | Optional |
| Fuel and FX | Log change in diesel price (Nairobi) over 4 and 13 weeks; USD/KES 4-week change | Transport and import-cost channel |
| Calendar | Rain-season flags, school-opening week, Ramadan/Eid, Christmas | Config-driven |
| Series descriptors | Commodity (categorical), market (categorical), perishability flag, series mean log-price | For global models |

### 8.3 Baseline and statistical models

| Model | Definition | Fit scope | Notes |
|---|---|---|---|
| Naive | `ŷ[t+h] = y[t]` (log-return 0) | Per series | Hardest baseline for random-walk-like prices |
| Seasonal naive | `ŷ[t+h] = y[t+h−52]` | Per series | Needs at least a year of history |
| Moving average | Mean of the last 4 or 8 weeks | Per series | Course baseline |
| ETS | Exponential smoothing (additive error and trend, optional seasonality) | Per series | Quick strong statistical baseline |
| ARIMA | Orders selected by AIC on the training window of each fold | Per series | Differenced log-price |
| SARIMA | Seasonal period 52 with small seasonal orders | Per series | Slow; restrict the grid; try Fourier terms as exogenous regressors if runtime explodes |

### 8.4 Rolling-origin backtest (tested reference implementation)

```python
# src/bei/evaluation/folds.py
import numpy as np
import pandas as pd


def rolling_origin_folds(df: pd.DataFrame, min_train_weeks: int = 104,
                         step: int = 4, test_weeks: int = 4):
    """Yield (cutoff, train_index, test_index).

    Train rows: labels fully known by the cutoff (target_week <= cutoff).
    Test rows : origins in (cutoff, cutoff + test_weeks]. Their features use only data up to
                their own origin; the model was fitted only on data known at the cutoff.
    """
    origins = pd.DatetimeIndex(np.sort(df["week"].unique()))
    for cut in origins[min_train_weeks:][::step]:
        train = df.index[df["target_week"] <= cut]
        test = df.index[(df["week"] > cut) & (df["week"] <= cut + pd.Timedelta(weeks=test_weeks))]
        if len(test):
            yield cut, train, test
```

**Backtest design**
- Minimum training window: 104 weeks (2 years). If a series is shorter, drop it or use a global model only.
- Step: 4 weeks (retrain monthly, like production).
- **Locked final test:** the last 26 weeks are excluded from all folds used for tuning and selection.
- Save **every** fold prediction (series, origin, horizon, truth, point, quantiles, model).

### 8.5 Machine learning and deep learning models

| Model | Type | Setup | Notes |
|---|---|---|---|
| Linear / Ridge regression | ML | Global, standardised features, `alpha` tuned | Interpretable; often surprisingly strong |
| Random Forest | Ensemble | Global, 300 to 500 trees, `min_samples_leaf` tuned | Use out-of-bag diagnostics; no extrapolation beyond seen returns |
| XGBoost or LightGBM | Ensemble | Global, point (L1 or Huber) and quantile objectives | Your likely champion on tabular features |
| LSTM | Deep learning | Global; input window 52 weeks of log-price plus covariates; per-series scaling; quantile head (0.1, 0.5, 0.9); early stopping; fixed seeds | Include for the course, but expect it to be competitive rather than dominant on small weekly data |
| Ensemble | Combination | Mean (or median) of the top 2 to 3 models | Forecast combination frequently beats every member |

**Rules**
- Use the same folds, series and horizons for every model.
- Tune hyperparameters with the rolling-origin folds. Random K-fold is **forbidden** (it leaks the future).
- Fix random seeds (NumPy, PyTorch, library-specific) and log them.
- Keep search budgets small and equal across models so the comparison is fair.

### 8.6 Prediction intervals (two complementary methods)

**Method 1: quantile models.** Train LightGBM with `objective="quantile"` at alpha 0.1, 0.5, 0.9 (for the 80% interval) and 0.025, 0.975 (for 95%), or an LSTM with pinball loss.

**Method 2: split conformal calibration** (applies to any point model). For each horizon, hold out the most recent calibration residuals (for example the last 52 weeks of out-of-sample errors) and use their quantile as the interval half-width.

```python
# src/bei/models/intervals.py
import numpy as np


def conformal_halfwidth(abs_resid: np.ndarray, alpha: float = 0.2) -> float:
    """Split-conformal half-width for a (1 - alpha) interval from out-of-sample absolute residuals."""
    n = len(abs_resid)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(abs_resid)[k - 1])


def interval(point: float, abs_resid: np.ndarray, alpha: float = 0.2) -> tuple[float, float]:
    h = conformal_halfwidth(abs_resid, alpha)
    return point - h, point + h
```

Work in log-return space and convert back, so intervals are multiplicative and always positive. Calibrate per horizon, and ideally per commodity group (staples vs perishables), because volatility differs.

**Interval quality targets:** empirical coverage within about ±5 percentage points of nominal (so 75 to 85% for an 80% interval) on the backtest, reported alongside mean interval width. A model with perfect coverage and enormous width is useless; report both.

### 8.7 Metrics and the champion selection rule

| Metric | Formula / meaning | Use |
|---|---|---|
| MAE (KES/kg) | Mean absolute error | Interpretable for users |
| WAPE | Sum of absolute errors divided by sum of actuals | Pools across series without dividing by tiny prices |
| **rMAE** | MAE of the model divided by MAE of naive on the same rows. Below 1 beats naive | **Primary headline metric** |
| RMSE | Penalises large misses | Secondary |
| MAPE / sMAPE | Percentage errors | Report with caution (unstable near small prices) |
| Directional accuracy | Share of correct up/down calls vs the origin price | Useful to farmers |
| Pinball loss | Quantile loss | Interval quality |
| Coverage and width | Share of actuals inside the interval; mean width | Interval quality |

```python
# src/bei/evaluation/metrics.py
import numpy as np


def wape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def rmae(y, p, naive):
    return float(np.abs(y - p).mean() / np.abs(y - naive).mean())


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))
```

**Pre-declared selection rule (write it into ADR before you see results):**
1. Candidate must beat the best baseline on pooled **rMAE at horizon 4** by at least 3%, with a **Diebold-Mariano** p-value below 0.10 (document multiple-comparison caveats).
2. No commodity group may be worse than naive by more than 5%.
3. 80% interval coverage between 75% and 85% on the backtest.
4. Among the survivors, prefer the **simplest** model within 1% of the best rMAE.
5. If no model qualifies, **ship the best baseline** and say so. That is a legitimate engineering outcome.

### 8.8 Zindi benchmark replication

**Purpose:** gives you an external reference point that does not depend on your own choices.

1. Reconstruct the task: forecast **weekly average maize prices** for Kiambu, Kirinyaga, Mombasa, Nairobi and Uasin Gishu, **two consecutive weeks** ahead, over the final six-week window the organisers specified (17 November 2025 to 10 January 2026).
2. Train **only on data available before that window** (the provided KAMIS and agriBORA files).
3. Score with the competition's published metric (**VERIFY** on the competition page) on the released final-weeks file.
4. Compare with the public leaderboard and describe the gap honestly (the leaderboard had hundreds of participants).
5. Present this as "an independent check of my pipeline", not as a competition entry.

### 8.9 Common mistakes checklist

- [ ] Using `train_test_split` with shuffling.
- [ ] Fitting scalers, imputers or encoders on the full dataset instead of the fold's training part.
- [ ] Computing rolling statistics that include the target week.
- [ ] Using rainfall *from the market county* when the relevant signal is the *source region*.
- [ ] Comparing models on different folds or series.
- [ ] Reporting only MAPE.
- [ ] Declaring a winner from one fold.
- [ ] Peeking at the locked test set during tuning.

---

## 9. Serving, packaging and deployment specification

### 9.1 Model persistence and versioning

**Artifact layout**
```
models/bei-global-gbm/2026.12.0/
├── model.joblib        # sklearn Pipeline (preprocessing + estimator) or dict of per-horizon models
├── metadata.json
├── residuals.parquet   # calibration residuals per horizon and group
└── requirements.lock   # exact library versions used to train
```

**`metadata.json` (required fields)**
```json
{
  "model_name": "bei-global-gbm",
  "version": "2026.12.0",
  "trained_at": "2026-12-05T09:30:00Z",
  "git_sha": "abc1234",
  "data_hash": "sha256:...",
  "train_window": {"start": "2021-01-04", "end": "2026-11-23"},
  "horizons": [1, 2, 4, 8],
  "feature_schema": [{"name": "lag_0", "dtype": "float64", "min": 0.0, "max": 9.0}],
  "supported_series": [{"market": "Nairobi", "commodity": "maize_white_dry", "price_type": "wholesale"}],
  "backtest": {"rmae_h4": 0.93, "wape_h4": 0.071, "coverage_80": 0.79},
  "libraries": {"python": "3.12", "scikit-learn": "x.y.z", "lightgbm": "x.y.z"}
}
```

**Versioning scheme:** `YYYY.MM.patch` for models; Git tags for code; the MLflow registry stores versions with aliases `champion` and `challenger`.

**Security note:** `joblib` and `pickle` can execute arbitrary code when loading. Only load artifacts you produced or downloaded from your own registry, verify the SHA-256 in the metadata, and never accept model files from users. (Document this in the README; it is a real interview question.)

**Compatibility check at load time:** refuse to start if the library versions in the artifact metadata do not match the installed versions, or log a loud warning.

### 9.2 API specification (FastAPI, REST, Pydantic v2)

| Method and path | Purpose | Notes |
|---|---|---|
| `GET /health/live` | Process is alive | No dependencies |
| `GET /health/ready` | Model loaded, store reachable | Returns model name and version |
| `GET /v1/meta` | Supported series, horizons, model version, training window, headline backtest metrics | Powers dashboard dropdowns |
| `GET /v1/series` | List of supported `(commodity, market, price_type)` | Paginated |
| `GET /v1/history` | Weekly history for a series (`from`, `to`) | From the store |
| `POST /v1/predict` | **Stateless:** body carries recent history; returns forecasts | The Phase 9 assignment endpoint |
| `POST /v1/forecast` | **Stateful:** body carries series key (and optional `as_of`); history and covariates come from the store | Realistic usage |
| `POST /v1/forecast/batch` | Many series at once | Limit batch size (for example 200) |
| `POST /v1/observations` | Submit actual prices as they are published; protected by an API key | Feeds monitoring |
| `GET /v1/monitoring/drift` | Latest drift report | JSON |
| `GET /v1/monitoring/performance` | Rolling error vs actuals by series/horizon | JSON |
| `/docs`, `/openapi.json` | Auto-generated documentation | Keep enabled; publish a static copy in `docs/api.md` |

**Validation rules (return HTTP 422 with a clear message):**
- Unknown commodity, market or price type (include a few supported examples in the error).
- Horizon not in {1, 2, 4, 8}.
- History shorter than 26 weeks or longer than 260 weeks; weeks not strictly increasing; gaps longer than a configurable limit; non-positive or absurd prices (for example above 5,000 KES/kg).
- Weeks that are not Mondays (or auto-normalise and warn).

**Response conventions:** always include `model_name`, `model_version`, `as_of`, `data_freshness_days`, a `warnings` list (stale data, extrapolation, high drift), and the **naive baseline value** so clients can see the model's added value. Error format: `{"error": "<code>", "message": "...", "request_id": "..."}`.

```python
# src/bei/serving/api/schemas.py
from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator


class PricePoint(BaseModel):
    week: date
    price_kes_kg: float = Field(gt=0, lt=5000)


class PredictRequest(BaseModel):
    commodity: str
    market: str
    price_type: Literal["wholesale", "retail"] = "wholesale"
    history: list[PricePoint] = Field(min_length=26, max_length=260)
    horizons: list[int] = Field(default=[1, 4], min_length=1, max_length=4)

    @field_validator("horizons")
    @classmethod
    def horizons_supported(cls, v: list[int]) -> list[int]:
        bad = [h for h in v if h not in (1, 2, 4, 8)]
        if bad:
            raise ValueError(f"unsupported horizons {bad}; allowed: 1, 2, 4, 8")
        return sorted(set(v))

    @model_validator(mode="after")
    def weeks_strictly_increasing(self):
        weeks = [p.week for p in self.history]
        if weeks != sorted(weeks) or len(set(weeks)) != len(weeks):
            raise ValueError("history must be strictly increasing by week")
        return self


class IntervalForecast(BaseModel):
    horizon_weeks: int
    target_week: date
    point: float
    lower_80: float
    upper_80: float
    lower_95: float
    upper_95: float


class ForecastResponse(BaseModel):
    commodity: str
    market: str
    price_type: str
    as_of: date
    model_name: str
    model_version: str
    naive_baseline: float
    forecasts: list[IntervalForecast]
    warnings: list[str] = []
```

```python
# src/bei/serving/api/main.py
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from bei.config import settings
from bei.serving.registry import ModelRegistry
from bei.serving.api.routes import health, meta, predict, forecast

log = logging.getLogger("bei.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = ModelRegistry.load(settings.model_dir)   # fail fast if the artifact is bad
    log.info("loaded model %s", app.state.registry.version)
    yield


app = FastAPI(title="Bei: Kenya Food Price Intelligence", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    response = await call_next(request)
    response.headers["x-request-id"] = request.state.request_id
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error request_id=%s", getattr(request.state, "request_id", "-"))
    return JSONResponse(status_code=500, content={
        "error": "internal_error", "message": "Unexpected server error.",
        "request_id": getattr(request.state, "request_id", None)})


for r in (health.router, meta.router, predict.router, forecast.router):
    app.include_router(r)
```

**Performance and robustness:**
- Load the model **once** at startup, never per request.
- Keep inference synchronous and CPU-light (tree models are fast; avoid loading PyTorch in the API unless the LSTM is champion).
- Log one structured JSON line per request (request ID, series, horizons, latency, model version).
- Write every prediction to a **prediction log** (SQLite/Postgres table) so you can later join with actuals.
- Set request-size limits and a timeout; add simple API-key auth to write endpoints.
- Add CORS settings via configuration, restricted to the dashboard origin.

### 9.3 Dockerfile (multi-stage, non-root)

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.lock .
RUN python -m venv /opt/venv && /opt/venv/bin/pip install -r requirements.lock

FROM python:3.12-slim AS runtime
# LightGBM needs the OpenMP runtime, which slim images lack
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src
WORKDIR /app
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser models ./models
COPY --chown=appuser:appuser configs ./configs
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/live')" || exit 1
CMD ["uvicorn", "bei.serving.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

`.dockerignore`: `data/`, `notebooks/`, `.git/`, `tests/`, `__pycache__/`, `.venv/`, `mlruns/`, `*.ipynb`, `.env`.

### 9.4 Docker Compose

```yaml
# docker-compose.yml
services:
  api:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    environment:
      MODEL_DIR: /app/models/bei-global-gbm/2026.12.0
      DATABASE_URL: postgresql+psycopg://bei:${POSTGRES_PASSWORD}@db:5432/bei
    depends_on:
      db: {condition: service_healthy}
    restart: unless-stopped

  db:
    image: postgres:16
    environment:
      POSTGRES_USER: bei
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: bei
    volumes: [pgdata:/var/lib/postgresql/data]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U bei"]
      interval: 10s
      retries: 5

  mlflow:
    image: ghcr.io/mlflow/mlflow:latest   # pin a specific version tag in real use
    command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////mlflow/mlflow.db --default-artifact-root /mlflow/artifacts
    ports: ["5000:5000"]
    volumes: [mlflowdata:/mlflow]

  dashboard:
    build: ./dashboard
    ports: ["3000:80"]
    environment:
      API_BASE_URL: http://api:8000

volumes: {pgdata: {}, mlflowdata: {}}
```

**Environment configuration:** every setting comes from environment variables (12-factor style) through a Pydantic `Settings` class. Commit `.env.example` with documented keys (`MODEL_DIR`, `DATABASE_URL`, `API_KEY`, `LOG_LEVEL`, `ALLOWED_ORIGINS`, `MLFLOW_TRACKING_URI`). Never commit real secrets.

### 9.5 Cloud deployment fundamentals

Deploy the container somewhere public so your portfolio link works.

| Option | Good for | Considerations |
|---|---|---|
| Small VPS + Docker Compose + Caddy or Nginx for HTTPS | Learning the full stack, lowest cost, full control | You handle updates, firewall and backups |
| Managed container platforms (Google Cloud Run, AWS App Runner, Fly.io, Render, Railway) | Fast deploys from a container image, automatic HTTPS | Cold starts; free tiers and pricing change, so **check current pricing and limits**; keep the database managed or on a separate service |
| Kubernetes | Not needed for this project | Mention in docs as the scaling path, do not build it |

**Fundamentals to demonstrate and document:** container registry (push your image), environment variables and secrets, HTTPS, health checks, logs, a rollback procedure (redeploy the previous tag), and a cost note. Keep a "How to deploy" section in `docs/runbook.md`.

---

## 10. MLOps specification

### 10.1 Experiment tracking and registry (MLflow)

```python
# src/bei/training/train.py (excerpt)
import os
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("bei-backtests")

with mlflow.start_run(run_name=f"lgbm_h{horizon}") as run:
    mlflow.set_tags({"stage": "backtest", "model_family": "lightgbm", "horizon": horizon,
                     "data_hash": data_hash, "git_sha": git_sha})
    mlflow.log_params(params)
    mlflow.log_metrics({"rmae": rmae_value, "wape": wape_value, "coverage_80": cov80})
    mlflow.log_artifact("reports/backtests/lgbm.parquet")
    # The argument name for the artifact path differs between MLflow 2.x and 3.x; check your version.
    mlflow.sklearn.log_model(pipeline, "model", registered_model_name="bei-global-gbm")

# After the selection rule passes:
client = MlflowClient()
client.set_registered_model_alias("bei-global-gbm", "champion", version="7")
```

**Log for every run:** parameters, seeds, data hash, git SHA, fold-level metrics (not just the average), plots, the prediction table, library versions. **Registry rules:** versions are immutable; promotion is done by moving an alias (`champion`, `challenger`), not by editing files; every promotion links to an ADR or a retrain-gate report.

### 10.2 Reproducibility checklist

- [ ] Pinned dependencies (`requirements.lock`).
- [ ] Fixed random seeds, logged.
- [ ] Raw data immutable, hashes in `manifest.json`.
- [ ] One command per stage (`make data`, `make features`, `make train`).
- [ ] Config in YAML, not hard-coded in notebooks.
- [ ] Notebooks for exploration only. Production logic lives in `src/` with tests.
- [ ] Same code path for training and inference (one `Pipeline`).
- [ ] A clean-clone smoke test in CI.

### 10.3 Drift monitoring

**Data drift:** compare the distribution of each key feature over the **last 12 weeks of incoming data** with the **training reference window**.

```python
# src/bei/monitoring/drift.py
import numpy as np
from scipy import stats


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index using quantile bins from the reference (expected) sample."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_drift(expected: np.ndarray, actual: np.ndarray, alpha: float = 0.01) -> dict:
    stat, p = stats.ks_2samp(expected, actual)
    return {"ks_stat": float(stat), "p_value": float(p), "drift": bool(p < alpha)}
```

| Signal | Rule of thumb (put real values in `configs/monitoring.yaml` and justify them) |
|---|---|
| PSI < 0.10 | No meaningful shift |
| 0.10 to 0.25 | Moderate shift: warn and watch |
| PSI > 0.25 | Major shift: alert and trigger the retrain gate |
| KS test | p < 0.01 on several top-importance features flags drift (large samples make KS over-sensitive, so combine with PSI) |

Monitor: lag-0 and rolling-mean features by commodity, key covariates (rainfall anomaly, fuel price, FX), the **share of missing values** and **data freshness** (days since the last observation per series). Also monitor the **prediction distribution** (are forecasts suddenly all in one direction?).

**Model drift (concept drift):** because actual prices arrive every week, join each logged prediction with its realised price once `target_week` passes:
- Rolling 8-week and 26-week **rMAE**, **WAPE**, **bias** (mean signed error), and **interval coverage**, by commodity and horizon.
- Alert when rolling rMAE is above 1.0 (worse than naive) for 4 consecutive weeks, or when coverage falls below 65% or rises above 95%.

**Output:** a JSON report served by `/v1/monitoring/*` and an HTML report (optionally generated with Evidently) saved per week.

### 10.4 Pipelines and scheduled retraining

**Weekly pipeline (cron or scheduler):**
1. Ingest the latest prices and covariates (append to raw, never overwrite).
2. Clean, rebuild the panel and features; run data tests (fail the pipeline if they fail).
3. Join new actuals to the prediction log; compute monitoring metrics.
4. If a retrain trigger fires, train a **challenger**.
5. Run the **promotion gate**; if it passes, move the `champion` alias; otherwise keep the current champion and record why.
6. Publish the monitoring report; notify (GitHub issue, email or chat webhook).

**Retrain triggers (any one):** scheduled monthly; PSI above 0.25 on three or more important features; rolling 8-week rMAE above 1.0 for 4 weeks; new supported series added.

**Promotion gate (champion/challenger):**
- Challenger improves pooled rMAE (h4) by at least 2% over the champion on the **same recent rolling folds**.
- No commodity group degrades by more than 5%.
- 80% coverage between 75% and 85%.
- All schema, unit and API contract tests pass.
- Artifact metadata complete and hash verified.

**Rollback:** move the `champion` alias back to the previous version and redeploy; document the steps in `docs/runbook.md`.

### 10.5 CI/CD (GitHub Actions)

```yaml
# .github/workflows/ci.yml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12", cache: pip}
      - run: pip install -r requirements.lock
      - run: ruff check src tests
      - run: pytest -q --maxfail=1
      - run: docker build -t bei:ci .
```

```yaml
# .github/workflows/retrain.yml (scheduled, optional)
name: weekly-pipeline
on:
  schedule: [{cron: "0 5 * * 1"}]    # Mondays, 05:00 UTC
  workflow_dispatch: {}
jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12", cache: pip}
      - run: pip install -r requirements.lock
      - run: make data features monitor
      - run: make train-if-triggered
```

**CD:** on a Git tag, build and push the image to a registry, then deploy to your host. Keep CD manual-approval at first. Explain continuous integration versus continuous delivery versus continuous deployment in your docs, since Phase 9 lists these concepts.

---

## 11. Dashboard specification

**Technology:** React + TypeScript (Vite) with a charting library such as Recharts or ECharts, calling the FastAPI service. Streamlit is an acceptable faster alternative if you prefer to stay in Python. Either way the dashboard is a **client of the API**, which proves the "consumed by other applications" outcome from Phase 9.

**Screens**

| Screen | Content |
|---|---|
| Forecast | Selectors for commodity, market, price type, horizon. History line, **fan chart** (80% and 95% bands), naive baseline line, table of point forecasts with intervals, a "data freshness" badge and any warnings |
| Compare markets | Same commodity across markets: current price, 4-week forecast, expected change, ranked |
| Trends | Seasonal profile (average by week of year), year-over-year overlay, volatility indicator |
| Model performance | Backtest metrics by commodity and horizon, rolling live error, "predicted vs actual" chart, coverage gauge |
| Monitoring | Drift status per feature (traffic light), data freshness per series, current champion version, last retrain and outcome |
| About | Data sources, methodology summary, limitations, link to model card |

**UX rules:** always show uncertainty next to the point forecast; show the baseline so users can see model value; use plain language ("likely range", not "prediction interval"); mobile-friendly layout since many users in the target audience are on phones; optional English/Swahili toggle (stretch). Include a visible disclaimer that forecasts are statistical estimates, not guarantees or financial advice.

---

## 12. Testing strategy

| Layer | What to test | Tools |
|---|---|---|
| Data tests | No duplicate keys; Monday weeks; positive prices; units normalised; plausible price bounds per commodity; panel completeness | pytest (or pandera) |
| Unit tests | Feature functions, calendar logic, metrics, fold generator, conformal intervals, PSI | pytest |
| Leakage tests | Future perturbation does not change origin features; fold training labels never exceed the cutoff; **the leak detector itself works** | pytest |
| Model tests | Predictions finite and positive; monotonic interval ordering (lower below point below upper); same input gives same output; beats naive on a held-out fixture | pytest |
| API tests | Every route; every validation failure (422); error format; auth on write endpoints; OpenAPI schema stays valid | FastAPI `TestClient` or `httpx` |
| Container tests | Image builds; container starts; `/health/ready` returns 200; runs as non-root | CI script |
| Performance | p95 latency for `/v1/forecast` under a modest concurrent load; batch endpoint scaling | `locust` or a simple async `httpx` script |
| Monitoring tests | PSI is near 0 for identical samples and above 0.25 for a shifted sample; the retrain gate rejects a worse challenger | pytest |

```python
# tests/unit/test_leakage.py
import pandas as pd
from bei.features.build import build_supervised, KEYS


def test_features_do_not_use_future(panel):
    base = build_supervised(panel, horizon=4)
    t = pd.Timestamp("2023-03-06")
    perturbed = panel.copy()
    perturbed.loc[perturbed["week"] > t, "price"] *= 3            # corrupt everything after t
    pert = build_supervised(perturbed, horizon=4)
    feats = [c for c in base.columns if c.startswith(("lag_", "roll_", "mom_", "gap_", "n_missing"))]
    a = base[base["week"] <= t].set_index(KEYS + ["week"])[feats]
    b = pert[pert["week"] <= t].set_index(KEYS + ["week"])[feats]
    pd.testing.assert_frame_equal(a, b)                          # features at or before t unchanged
```

```python
# tests/api/test_predict.py
def test_predict_rejects_short_history(client):
    body = {"commodity": "maize_white_dry", "market": "Nairobi",
            "history": [{"week": "2025-01-06", "price_kes_kg": 60.0}]}
    r = client.post("/v1/predict", json=body)
    assert r.status_code == 422


def test_predict_returns_ordered_intervals(client, valid_history):
    r = client.post("/v1/predict", json={"commodity": "maize_white_dry", "market": "Nairobi",
                                         "history": valid_history, "horizons": [1, 4]})
    assert r.status_code == 200
    for f in r.json()["forecasts"]:
        assert f["lower_95"] <= f["lower_80"] <= f["point"] <= f["upper_80"] <= f["upper_95"]
```

**Coverage target:** at least 80% line coverage on `src/bei` excluding notebooks, with 100% of API routes exercised.

---

## 13. Documentation and portfolio deliverables

### 13.1 Required deliverables (from the Phase 10 brief) mapped to files

| Deliverable | File or location |
|---|---|
| Data exploration notebook | `notebooks/01_data_audit.ipynb`, `02_eda.ipynb` |
| Data preprocessing pipeline | `src/bei/data/*`, `src/bei/features/*`, `make data features` |
| Model training notebooks | `notebooks/03` to `05`, plus `src/bei/training/train.py` for the scripted version |
| Model evaluation report | `docs/evaluation_report.md` (export a PDF copy) |
| Trained model | `models/<name>/<version>/` and the MLflow registry |
| FastAPI backend | `src/bei/serving/api/*` |
| API documentation | Auto-generated `/docs` plus `docs/api.md` with request and response examples |
| Deployment configuration | `Dockerfile`, `docker-compose.yml`, `.env.example`, deploy notes in `docs/runbook.md` |
| Technical documentation | `docs/architecture.md`, `data_card.md`, `model_card.md`, `feature_dictionary.md`, `limitations_and_ethics.md`, ADRs |
| GitHub repository | Public (code only, no restricted data), with CI badge and a clear README |

### 13.2 Evaluation report outline (aim for 12 to 20 pages)

1. Summary: the question, the answer, and one chart.
2. Data: sources, coverage, cleaning decisions, series retained (with the inclusion table).
3. EDA findings and how they shaped the features.
4. Methods: validation design, leakage controls, metrics, selection rule.
5. Results: baselines vs statistical vs ML vs DL, by horizon and commodity; intervals; ablations; stress periods; locked test; Zindi replication.
6. Error analysis: where and why the model fails, with examples.
7. Champion selection and the decision record.
8. Production behaviour: latency, drift fire drill outcome.
9. Limitations, risks and ethical considerations.
10. Future work.

### 13.3 Model card (fields)

Intended use and users; out-of-scope uses; training data and period; evaluation data and period; headline metrics with confidence information; performance by subgroup (commodity, market, region, season); interval calibration; known failure modes (supply shocks, policy changes such as import duty changes, extreme weather, data outages); update policy; contact and version.

### 13.4 Data card (fields)

Source, owner, licence/terms, collection method, coverage, update frequency, known biases (five markets per county, enumerator error, grade/unit inconsistencies), preprocessing applied, retention and redistribution rules.

### 13.5 Limitations and ethics (must be in the docs)

- **Forecasts are uncertain and can be wrong.** Show intervals and avoid language of certainty.
- **Not financial advice.** Users with limited information could over-rely on a forecast; design the interface to discourage that.
- **Coverage bias:** markets and counties with sparse reporting get worse forecasts. Report error by region and say so.
- **Exogenous shocks** (policy, border closures, disease, extreme weather) are not predictable from price history; the model should surface drift warnings rather than hide them.
- **Data governance:** respect the terms of every source; do not redistribute restricted datasets; cite NASA POWER, CHIRPS and other sources as their providers request.
- **No personal data** is collected; API logs should avoid storing client identifiers beyond what is needed.

### 13.6 Portfolio packaging

- **README** with a 30-second pitch, an architecture picture, a screenshot or GIF of the dashboard, a "try it" link, quickstart commands, a results table and a link to the report.
- **Short demo video** (2 to 3 minutes): problem, dashboard, API call, drift alert fire drill.
- **Blog post or write-up:** "What I learned forecasting Kenyan food prices", with the honest finding about simple versus complex models.
- **Presentation** (10 slides): problem, data, method, results, service, monitoring, lessons, next steps.
- **Pinned repo, clean commit history, tagged release** `v1.0.0`.

---

## 14. Timeline

Assumes Phase 9 is Weeks 18 and 19 and Phase 10 starts in Week 20 and continues independently. Adjust the dates to your calendar.

| Week | Focus | Key outputs |
|---|---|---|
| **18** | Stage 0 and Stage 1a: skeleton | Repo, lockfile, Zindi maize loaded, baseline and Ridge, joblib artifact, FastAPI `/predict`, 5 tests, Docker image |
| **19** | Stage 1b: MLOps basics | One sklearn `Pipeline`, MLflow tracking and registry alias, drift endpoint, CI, README that works from a clean clone |
| **20** | Stage 2: data acquisition | Data inventory, raw lake, manifest, covariate downloads |
| **21** | Stages 3 and 4: panel and EDA | `panel.parquet`, data tests, EDA notebook with 8 to 10 findings |
| **22** | Stages 5 and 6: features, baselines, statistical models | Feature table, leakage tests, baseline and ARIMA/SARIMA backtests |
| **23 to 24** | Stage 7: ML and DL | Global Ridge/RF/GBM, quantile models, conformal intervals, LSTM, MLflow runs |
| **25** | Stage 8: evaluation | DM tests, ablations, stress tests, locked test, Zindi replication, ADR, model card draft |
| **26 to 27** | Stage 9: productionise | Stateful API, store, monitoring jobs, retrain gate, dashboard, cloud deploy |
| **28** | Polish | Evaluation report, docs, demo video, blog post, release `v1.0.0` |

**Daily rhythm for Weeks 18 and 19**

| Day | Task |
|---|---|
| W18 D1 | Repo, environment, lockfile; load Zindi maize data; first plots |
| W18 D2 | Weekly aggregation; baselines; chronological split; metrics |
| W18 D3 | Ridge model; save with joblib; write metadata |
| W18 D4 | FastAPI, Pydantic schemas, `/health`, `/v1/predict` |
| W18 D5 | Tests; Dockerfile; run container; `curl` demo |
| W19 D1 | Refactor into a single `Pipeline`; reload and verify identical predictions |
| W19 D2 | MLflow tracking server; log runs; register model; set alias |
| W19 D3 | PSI and KS drift module; monitoring endpoint; synthetic-shift test |
| W19 D4 | GitHub Actions CI; pre-commit; README quickstart |
| W19 D5 | Clean-clone test; write the "what broke" note; tag `v0.1.0` |

**If you only have 4 weeks for the capstone:** deliver Tier 1 only (3 commodities, 5 markets, baselines plus ARIMA, Ridge, RF, XGBoost; LSTM on a single commodity; conformal intervals; API, Docker, tests, docs). Skip weather covariates except calendar features, and skip the cloud deployment in favour of Docker Compose locally with a recorded demo.

---

## 15. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| KAMIS cannot be accessed programmatically, or changes format | Medium | High | Day-1 verification; polite caching scraper; Plan B (Zindi + WFP + World Bank); keep raw HTML/CSV |
| Scraping or redistribution terms are unclear | Medium | Medium | Read terms; do not commit raw data; publish scripts and a manifest; consider contacting the data owner |
| Too few series pass the quality rule | Medium | High | Relax the rule gradually and document it; use global models; add WFP monthly data for sparse series |
| Leakage inflates results | High (common) | High | Leakage tests; rolling-origin only; locked test set; peer review |
| Over-engineering the LSTM | High | Medium | Treat as a challenger; fixed time-box (2 days); compare with the same folds |
| Covariate availability in production differs from training | Medium | High | Document availability lags; only use covariates you can fetch weekly; test the weekly pipeline end to end |
| No natural drift occurs during the project | High | Medium | Run the synthetic fire drill; replay history in time-slices to show drift alerts firing in a past stress period |
| Time overrun | High | Medium | Scope tiers; weekly checkpoint against the timeline; cut from Tier 3 first |
| Library version mismatch breaks model loading | Medium | Medium | Pinned lockfile; version check at load; same image for train and serve |
| Model beats baselines only in-sample | Medium | High | Report rolling-origin and locked-test results; simplest-within-1% rule |
| Forecasts misused as certainty | Low | Medium | Intervals, plain-language warnings, disclaimer, limitations doc |

---

## 16. Stretch goals (after Tier 2 is done)

1. **Spike early-warning classifier.** Label = 1 if the 4-week-ahead log-return exceeds `log(1.2)` (a 20% rise); define the threshold in config and justify it with EDA. Train LightGBM; evaluate with PR-AUC, precision at a fixed alert budget (for example top 10 alerts per week), and calibration curves. Expose `GET /v1/alerts/spikes`. This is the natural home for the FEWS NET food-insecurity context from project B.
2. **Margin monitor.** Track the wholesale-to-retail spread per commodity-market and flag when it deviates from its trailing six-month norm (the Fair Food Price Monitor uses a similar comparison). Cite it as inspiration, build it yourself from your panel.
3. **SMS or WhatsApp alert prototype** via a messaging API provider (for example Africa's Talking; **VERIFY** current terms and pricing). Prototype with a test number only.
4. **Swahili interface** and plain-language explanations.
5. **Hierarchical reconciliation:** national, county and market-level forecasts made coherent (for example with MinT-style reconciliation).
6. **Adaptive conformal intervals** that respond to recent errors.
7. **Observability:** Prometheus metrics (request rate, latency, error rate) and a Grafana dashboard.
8. **Feature store upgrade:** move from SQLite to Postgres with a documented schema and migrations.
9. **Second portfolio project** from the backlog: FinAccess analysis (project C) or Nairobi PM2.5 forecasting (project D), reusing your MLOps scaffolding.

---

## 17. Appendix A: Requirement traceability

### Phase 9 topics

| Phase 9 topic | Where it is delivered |
|---|---|
| Model persistence: saving, loading, serialization, joblib/pickle, versioning | Section 9.1; Stage 1 |
| Prediction APIs: FastAPI, REST, validation, endpoints, response format, errors | Section 9.2; Stage 1 and Stage 9 |
| Data and model pipelines: preprocessing, training, inference, scheduled retraining | Stage 1b; Sections 8.2, 10.4 |
| Deployment: Docker, environment config, model serving, cloud fundamentals | Sections 9.3 to 9.5 |
| MLOps: tracking, MLflow, registry, monitoring, data drift, model drift, reproducibility, CI/CD concepts | Section 10 |
| **Practical assignment** (train, save, FastAPI, endpoint, accept input, return predictions, Docker) | Stage 1, Weeks 18 and 19 |

### Phase 10 components

| # | Component | Stage |
|---|---|---|
| 1 | Data acquisition | Stage 2 |
| 2 | Data cleaning | Stage 3 |
| 3 | Exploratory data analysis | Stage 4 |
| 4 | Feature engineering | Stage 5 |
| 5 | Time-series analysis | Stage 4 (decomposition, stationarity, ACF/PACF) |
| 6 | Baseline forecasting | Stage 6 |
| 7 | Statistical forecasting | Stage 6 |
| 8 | Machine learning model training | Stage 7 |
| 9 | Model evaluation | Stage 8 |
| 10 | Model selection | Stage 8 (Section 8.7) |
| 11 | Prediction API | Stage 9 (Section 9.2) |
| 12 | Application integration | Stage 9 (dashboard, Section 11) |

### Suggested features

| Feature | Delivered by |
|---|---|
| Commodity selection | Forecast screen; `/v1/series` |
| Market or geographical selection | Forecast and Compare screens |
| Historical price visualisation | Forecast and Trends screens; `/v1/history` |
| Price trend analysis | Trends screen; STL and seasonal profiles |
| Short-term forecasting | `/v1/forecast`, horizons 1 to 8 weeks |
| Forecast confidence or uncertainty | 80% and 95% intervals (Section 8.6) |
| Model performance reporting | Model performance screen; evaluation report |
| Predicted vs actual comparison | Model performance screen; monitoring endpoints |

### Suggested model experiments

| Model | Category | Where |
|---|---|---|
| Moving average | Baseline | Section 8.3 |
| ARIMA | Statistical | Section 8.3 |
| SARIMA | Statistical | Section 8.3 |
| Linear regression (Ridge) | Machine learning | Section 8.5 |
| Random Forest | Ensemble | Section 8.5 |
| XGBoost (and LightGBM) | Ensemble | Section 8.5 |
| LSTM | Deep learning | Section 8.5 |

Additional baselines (naive, seasonal naive, ETS) and an ensemble are included because they make the comparison honest, in line with the brief's instruction not to assume the most complex model wins.

---

## 18. Appendix B: Source links

Verified to exist on 18 November 2026. Re-check availability, terms and file lists when you start.

**Price data**
- KAMIS (home): https://kamis.kilimo.go.ke/
- KAMIS (about): https://kamis.kilimo.go.ke/index.php/site/about
- Zindi agriBORA Commodity Price Forecasting Challenge (data page): https://zindi.africa/competitions/agribora-commodity-price-forecasting-challenge/data
- WFP Kenya food prices (HDX showcase): https://data.humdata.org/showcase/wfp-food-prices-for-kenya-showcase
- World Bank Real Time Food Prices, Kenya: https://microdata.worldbank.org/index.php/catalog/6167
- World Bank Real Time Prices series: https://microdata.worldbank.org/catalog/4509
- Fair Food Price Monitor, Kenya (example monthly report, March 2026): https://www.foodsecurityportal.org/sites/default/files/2026-07/Monthly%20Report_Kenya_March_2026_final.pdf
- Fair Food Prices in Kenya evidence brief: https://www.consumersinternational.org/media/498990/fair-food-price-monitor-kenya-november.pdf
- Kenya open data, 2015 Q1/Q2 wholesale and retail prices: https://open.africa/dataset/wholesale-and-retail-prices-of-food-crop-at-various-towns-across-kenya-2015-q1-and-q2

**Weather and climate**
- CHIRPS overview: https://www.chc.ucsb.edu/data/chirps
- CHIRPS v3 page: https://www.chc.ucsb.edu/node/497
- CHIRPS data server: https://data.chc.ucsb.edu/products/CHIRPS-2.0/
- CHIRPS v3 in Google Earth Engine: https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_DAILY_RNL
- NASA POWER: https://power.larc.nasa.gov/ (API documentation under `/docs/`)

**Macro and cost**
- EPRA (example monthly press release with town annex): https://www.epra.go.ke/sites/default/files/2024-11/EPRA%20PRESS%20RELEASE-%20NOVEMBER%202024_1.pdf
- Central Bank of Kenya: https://www.centralbank.go.ke
- KNBS: https://www.knbs.or.ke

**Stretch and alternative projects**
- FEWS NET Kenya classification (example): https://fews.net/kenya-acute-food-insecurity-classification-may-2026-september-2026
- FinAccess survey site: https://finaccess.knbs.or.ke/
- Kenya National Data Archive (KeNADA): https://statistics.knbs.or.ke/nada/
- WAQI air-quality data platform: https://aqicn.org/data-platform/api/
- OpenAQ: https://openaq.org

**Prior art and context**
- A public KAMIS forecasting project (monthly data, XGBoost, LSTM, SARIMA): https://agricultural-commodity-price-foreca.vercel.app/review
- Article on KAMIS rows with missing grade and farm-gate versus market margins: https://streamlinefeed.co.ke/news/from-farm-gate-to-market-kenyas-2026-food-price-chain

---

## 19. Appendix C: Definition-of-done checklist

**Data**
- [ ] `data_inventory.md` complete; manifest with hashes; raw data immutable
- [ ] Data tests pass; series inclusion table published
- [ ] Data card written

**Modelling**
- [ ] Baselines, ARIMA, SARIMA, Ridge, RF, XGBoost/LightGBM, LSTM evaluated on identical rolling-origin folds
- [ ] Leakage tests pass (and the detector is proven to work)
- [ ] Intervals evaluated: coverage and width reported
- [ ] Ablations, stress periods, locked test set and Zindi replication done
- [ ] Champion chosen by the pre-declared rule; ADR written; model card complete

**Engineering**
- [ ] Model artifacts versioned with metadata and hashes
- [ ] FastAPI with all endpoints, validation, error format, request IDs and logs
- [ ] Prediction log and observation ingestion working
- [ ] Dockerfile is multi-stage and non-root; Compose runs the whole stack
- [ ] Tests at or above the coverage target; CI green

**MLOps**
- [ ] MLflow experiments and registry with `champion` alias
- [ ] Drift (PSI and KS) and rolling performance monitoring running
- [ ] Retrain gate implemented and exercised in a fire drill; rollback documented

**Delivery**
- [ ] Dashboard consumes the API
- [ ] Deployed publicly (or a recorded demo if cloud was out of scope)
- [ ] Evaluation report, technical docs, runbook, limitations and ethics page
- [ ] README works from a clean clone in under 5 minutes
- [ ] Demo video, blog post, tagged release `v1.0.0`

---

*End of blueprint.*
