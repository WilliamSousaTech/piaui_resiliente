<div align="center">

# Piauí Resiliente

**Drought monitoring and next-month forecasting for the 216 semi-arid municipalities of Piauí, Brazil.**

Satellite rainfall since 1981 → a drought index per municipality → a small neural network trained from scratch in PyTorch → a static website that shows where rain has failed, what the model expects next month, and how far to trust it.

[![CI](https://github.com/WilliamSousaTech/piaui_resiliente/actions/workflows/ci.yml/badge.svg)](https://github.com/WilliamSousaTech/piaui_resiliente/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-CHIRPS-4285F4?logo=google&logoColor=white)
![GeoPandas](https://img.shields.io/badge/GeoPandas-Parquet-139C5A)
![Tests](https://img.shields.io/badge/tests-2%2C176%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-experimental%20MVP-orange)

**Live (earlier 6-page version):** [piaui-resiliente.vercel.app](https://piaui-resiliente.vercel.app)

<img src="docs/assets/index.webp" alt="Home page: map of Piauí's semi-arid region with municipalities in drought highlighted" width="720">

</div>

> **Experimental MVP, still being calibrated against official records (S2iD / TCE-PI).** It does not replace official drought alerts. Every forecast on the site is shown with its error margin and the validation numbers.

## Why

Drought in the Brazilian semi-arid is declared municipality by municipality, often after the damage is done. This project asks a narrower, testable question: *with public satellite rainfall alone, how early and how reliably can we flag a municipality heading into drought?* And it answers honestly, including where the answer is "not well enough yet".

## What it does

| Page | What you see |
|---|---|
| **Monitor** | SPI-3 and SPI-6 for each municipality, month by month since 1981, with a low-confidence flag for the dry season (when a few millimetres swing the index), plus a live panel with the last 30 days of rain and a 16-day outlook (Open-Meteo). |
| **Forecast** | Next month's SPI-3 and SPI-6 for all 216 municipalities, each with an 80 % error margin, an alert threshold and a "how much to trust this" section with the validation results. |
| **Planning** | Technical draft plans per municipality, written by an LLM **only from the numbers on the site**, checked automatically (numbers, language, characters) and labelled *reviewed* or *not reviewed* by a person. |
| **El Niño**, **Method**, **About** | Climate context, every methodological choice, and what does not exist yet. |

<img src="docs/assets/monitor.webp" alt="Monitor page: map, distribution of drought classes and the SPI time series for one municipality" width="720">

## Pipeline

```mermaid
flowchart LR
    GEE["Google Earth Engine<br/>CHIRPS daily rain<br/>1981 → today"] -->|zonal stats per municipality| RAW["RAW<br/>Parquet + SHA-256"]
    REF["IBGE 2022 mesh<br/>SUDENE semi-arid list"] --> RAW
    RAW --> Q["Quality<br/>coverage, causal imputation"]
    Q --> SPI["SPI-3 / SPI-6<br/>Gamma fitted on<br/>training years only"]
    SPI --> S["Chronological split<br/>train → val A/B → frozen test<br/>5-month embargo"]
    S --> NN["PyTorch MLP<br/>ensemble of 5"]
    S --> BL["Baselines<br/>persistence, climatology"]
    NN --> SITE["Static site<br/>8 pages, offline"]
    BL --> SITE
    SITE --> IA["LLM drafts<br/>human review"]
```

- **Leakage control is the point.** Splits are by *target month*, with a 5-month embargo between sets; the SPI's Gamma distribution and every scaler are fitted on the training years only; the frozen test set has **never been read** (the forecast file records `teste_congelado_lido: false`).
- **Reproducible.** One `params.yaml`, a `dataset_sha256` for the data that trained the model, a manifest with the hash of every file, weights saved as tensors only (`weights_only=True`) with their hash beside them.
- **Model.** A multilayer perceptron written from scratch (`src/model/rede.py`): shared trunk, one linear head per target (SPI-3 and SPI-6 at *t+h*), random initial weights, trained on CPU; five seeds averaged. A hyper-parameter search ran in two rounds and was confirmed once on the second half of validation.

## Results (validation half B, 28 months, read once)

| | SPI-3 | SPI-6 |
|---|---|---|
| MAE, neural ensemble | **0.395** | **0.309** |
| MAE, persistence | 0.638 | 0.473 |
| MAE, partial rain + climatology | 0.414 | 0.326 |
| Real droughts caught | 64 of 251 (25.5 %) | 37 of 126 (29.4 %) |
| Alert precision | 56 % | 28.5 % |
| 80 % margin actually covering | 76 % | 71 % |

**Honest reading:** the network clearly beats persistence; on SPI-3 it is not distinguishable from the partial-rain baseline, on SPI-6 it beats both by a small margin. It catches about one drought in four, and the error margin is slightly too narrow. The site says all of this next to every number.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q                               # 2,176 tests, ~2 min on a laptop CPU
python -m src.web.build_site            # writes the static site to site/
```

Re-extracting rainfall needs a Google Earth Engine project (`python -m src.data.extract_chirps`, project id from an environment variable). Training: `python -m src.model.treino`; forecast: `python -m src.model.prever`. The full data contract, with every decision and acceptance criterion, is in [`docs/contrato_de_dados.md`](docs/contrato_de_dados.md) (Portuguese).

## Layout

```
src/data/    extraction (GEE), quality, SPI, splits, manifest
src/model/   network, training, search, baselines, metrics, forecast
src/ia/      LLM drafts: facts sheet, checklist, validation, CLI, provider fallback
src/web/     static site generator, pages, assets
tests/       2,176 tests (data rules, leakage, model, site, browser checks with Playwright)
docs/        data contract and the LLM prompt
```

## Team

**Team V.I.G.I.A.** · William Sousa and Armando · university capstone project (AI for public-sector resilience).
