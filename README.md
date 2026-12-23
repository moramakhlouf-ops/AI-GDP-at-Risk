# AI Readiness and Growth-at-Risk

Replication code and data for *AI Readiness and Growth-at-Risk: Is Digital Preparedness Associated with Smaller Downside Growth Shocks Under Country Risk?*

The paper estimates method-of-moments panel quantile regressions (Machado and Santos Silva, 2019) of one-year-ahead GDP growth for 150 economies over 2017-2024. The regressors are an AI Readiness Index (AIRI), political, financial and geopolitical risk, and their interactions. Inference uses a country-cluster bootstrap with 999 replications.

## Pipeline

Run the scripts in `code/` in order from the project root (Python 3.11+; pandas, numpy, scipy, statsmodels, scikit-learn, joblib, matplotlib, requests, pypdf).

| Step | Script | Output |
|---|---|---|
| 1 | `01_fetch.py`, `01b_fetch_wgi_api.py`, `01c_fetch_revision.py` | raw downloads in `data/raw/` |
| 2 | `02_build.py` | `data/panel.csv` (estimation panel), `data/panel_all.csv` (unbalanced) |
| 2b | `02b_build_long.py` | `data/panel_long.csv` (2002-2023 panel for the shock design) |
| 3 | `03_estimate.py` | `output/results.pkl` (not tracked; about 50 MB). Set `NJOBS` for parallel bootstrap |
| 4 | `04_figures.py` | `figures/*.png`, `output/gar_densities.csv`, `output/fitted_gar.csv` |
| 5 | `05_tables.py`, `05b_observed_profiles.py` | `output/table*.csv` |

`03_estimate.py` with B = 999 takes several hours on a laptop.

## Data sources

All inputs are public:

- **World Development Indicators** and the **Worldwide Governance Indicators** (2026 update, data through 2025), from the World Bank API.
- **Geopolitical Risk index**: Caldara and Iacoviello (2022).
- **Fiscal space database**: Kose et al. (2022).
- **Economic Complexity Index**: Growth Lab at Harvard.
- **Oxford COVID-19 Government Response Tracker**: Hale et al. (2021).
- **AI publications**: Our World in Data / CSET.
- **VIX**: Cboe.
- **Validation indices, 2023 only**: the IMF AI Preparedness Index and the Oxford Insights Government AI Readiness Index.

Each dataset stays under its original provider's terms: World Bank data are CC BY 4.0, and Our World in Data is CC BY 4.0.

## Licence

Code: MIT. Data: see the original providers.
