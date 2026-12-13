# 🚃 Tokyo Transit Delay Prediction & Route Optimization Engine

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4CHP?style=for-the-badge&logo=streamlit&logoColor=white)](https://tokyotransferoptimization-ekzyexddndqrgnvqlbeswy.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-Automated_ETL_%26_MLOps-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/features/actions)

An end-to-end machine learning and mathematical optimization system that predicts weather-induced railway delays across Tokyo and computes delay-risk-minimizing detour routes in real time.

👉 **[Try the Interactive Live Web Demo (Streamlit)](https://tokyotransferoptimization-ekzyexddndqrgnvqlbeswy.streamlit.app/)**

---

## 📖 Overview / プロジェクト枆要

Conventional transit routing apps only react *after* train delays or suspensions occur. During severe weather events (typhoons, localized torrential rain, strong gusts), above-ground and river-crossing lines in Tokyo frequently face speed restrictions or service suspensions while underground lines remain operational.

This project solves that problem proactively through an automated pipeline:
1. **24/7 Serverless Data Ingestion (ETL):** Polls live railway status (ODPT API) and hyper-local weather data (Open-Meteo API with automatic JMA fallback) every 15 minutes via GitHub Actions, storing schema-enforced records in compressed **Apache Parquet** format.
2. **Domain-Driven Cleansing & Hybrid Prediction:** Filters out non-weather anomalies (e.g., medical emergencies, trespassing, equipment failures) via NLP keyword classification, combines meteorological variables with railway physical vulnerability features (elevation ratio, major river bridge exposure), and predicts expected delay minutes using a **RandomForest** model protected by a validation safety gate (`is_ml_ready`).
3. **Risk-Aware Route Optimization:** Models the Tokyo rail network as a directed graph (`NetworkX`) separating ride edges from transfer edges, and runs a **modified Dijkstra algorithm** with dynamic delay-risk edge penalties to recommend weather-resilient routes.

> **JP 日本語サマリー:**  
> 既存は乗換案内が「発速済ょの保延「しか反映できない課硌に寸し、遗象硑件と路線の圩理潋造（高架比率・河川斯械の有無）から各路線の保延リスクを事前に予測し。拉会囋事逛玉を最小化する代替ルートを自動提桘するEnd-to-EndのWebアプリ��す。

---

## 🏗️ System Architecture

```text
[15-Min Cron: GitHub Actions]
       │
       ├──ODPT Train Status API ▐─ NLP Cause Classification & Delay Extraction
       └──Open-Meteo Weather API ▐─ (Auto-Failover to JMA Official JSON)
                     └
                     ▼
      data/raw/tokyo_transit_weather.parquet  (Schema-enforced, deduplicated)
                     │
                     ├  [Weekly MLOps Retraining: GitHub Actions]
           src/model/train.py
             ├ Non-weather incident filtering (Noise removal)
             ├ Domain structural features (Elevated ratio, River bridge flag)
             └ RandomForestRegressor + Time-series validation (is_ml_ready gate)
                     │
                     ├  [Real-Time Inference & Routing]
     src/model/delay_predictor.py  ──▶  src/optimizer/router.py (Modified Dijkstra)
                                          └
                                          ▼
                               Streamlit Interactive Web App (app.py)
```

---

## ✨ Key Engineering Highlights

* **Fault-Tolerant ETL & ELT Design:**
  * Implements primary ingestion from Open-Meteo (capturing `wind_gusts_10m` and WMO weather codes) with automatic failover to the Japan Meteorological Agency (JMA) JSON endpoint, preventing silent data corruption (`wkeather_source == "unavailable"` tagging).
  * Retains raw unstructured status text in Parquet while performing task-specific anomaly filtering downstream in `train.py`.
* **Preventing Label Contamination & Cold-Start Overfitting:**
  * Excludes non-weather incidents (`|��:�事故， `車両故障`, `急彅人`, etc.) so the model learns pure meteorological sensitivity.
  * Uses an automated validation gate (`is_ml_ready`) model_metadata.json that seamlessly switches between physical-structure rule baselines and the trained RandomForest model until sufficient adverse-weather samples are accumulated.
* **Graph-Based Decision Optimization:**
  * Constructs `(station_name, line_name)` tuple nodes with virtual `__START__` and `__END__` nodes to compute global optimal multi-line paths in $O((V + E)\log V)$ time, parameterized by user `risk_aversion`.

---

## 📂 Repository Structure

```text
├─ .github/workflows/
│   ├─ collect_data.yml       # Automated 15-min ETL pipeline (ODPT + Weather -> Parquet)
│   └─  retrain_model.yml      # Weekly automated ML retraining & metadata update
├─ data/
⤂   ├─ master/                # Station coordinates & network edge definitions
│   └─  raw/                   # Continuously updated Parquet dataset
├─ models/                   # Serialized RandomForest model (.joblib) & validation metadata (.json)
├─ src/
�   ├─ collector/             # API clients (fetch_weather.py, fetch_odpt.py, pipeline.py)
⤂   ├─ model/                 # Training pipeline (train.py) & hybrid predictor (delay_predictor.py)
�   └─ optimizer/             # Modified Dijkstra routing engine (router.py)
├─ app.py                     # Streamlit interactive web application
�─ requirements.txt           # Python dependencies
```

---

## 🚀 Local Setup & Execution

```bash
# 1. Clone the repository
git clone https://github.com/itsukisakano/tokyo_transfer_optimization.git
cd tokyo_transfer_optimization

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit web application
streamlit run app.py
```

---

## 🗺️ Roadmap & Planned Improvements

* **Adverse Weather Backfilling & Monotonic LightGBM:** Enrich historical training samples via Open-Meteo Historical Weather API and introduce monotonicity-constrained LightGBM models.
* **Exact Entry-Edge Delay Penalty:** Shift delay penalty injection from per-segment ride edges to boarding/transfer edges to eliminate multi-hop penalty scaling.
* **Segment-Level Granularity:** Tag individual station-to-station edges (`underground`, `elevated`, `bridge`) to model partial line suspensions accurately.
