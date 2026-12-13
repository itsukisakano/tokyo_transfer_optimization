#  Tokyo Transit Delay Prediction & Route Optimization Engine

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://tokyotransferoptimization-ekzyexddndqrgnvqlbeswy.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-Automated_ETL_%26_MLOps-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/features/actions)

An end-to-end machine learning and mathematical optimization system that predicts weather-induced railway delays across Tokyo and computes delay-risk-minimizing detour routes in real time.

 **[Try the Interactive Live Web Demo (Streamlit)](https://tokyotransferoptimization-ekzyexddndqrgnvqlbeswy.streamlit.app/)**

---

## Overview / プロジェクト概要

Conventional transit routing apps only react *after* train delays or suspensions occur. During severe weather events (typhoons, localized torrential rain, strong gusts), above-ground and river-crossing lines in Tokyo frequently face speed restrictions or service suspensions while underground lines remain operational.

This project solves that problem proactively through an automated pipeline:
1. **24/7 Serverless Data Ingestion (ETL):** Polls live railway status (ODPT API) and hyper-local weather data (Open-Meteo API with automatic JMA fallback) every 15 minutes via GitHub Actions, storing schema-enforced records in compressed **Apache Parquet** format.
2. **Domain-Driven Cleansing & Hybrid Prediction:** Filters out non-weather anomalies (e.g., medical emergencies, trespassing, equipment failures) via NLP keyword classification, combines meteorological variables with railway physical vulnerability features (elevation ratio, major river bridge exposure), and predicts expected delay minutes using a **RandomForest** model protected by a validation safety gate (`is_ml_ready`).
3. **Risk-Aware Route Optimization:** Models the Tokyo rail network as a directed graph (`NetworkX`) separating ride edges from transfer edges, and runs a **modified Dijkstra algorithm** with dynamic delay-risk edge penalties to recommend weather-resilient routes.

> **日本語サマリー:**  
> 既存の乗換案内が「発生済みの遅延」しか反映できない課題に対し、気象条件と路線の物理構造（高架比率・河川橋梁の有無）から各路線の遅延リスクを事前に予測し、拡張ダイクストラ法によって遅刻確率を最小化する代替ルートを自動提案するEnd-to-EndのWebアプリケーションです。GitHub Actionsによる15分間隔の自動データ収集・Parquet蓄積、非気象ノイズのNLP除去、データ蓄積量に応じたハイブリッド予測切り替えまでを一貫して実装しています。

---

## 🏗️ System Architecture

```text
[15-Min Cron: GitHub Actions]
       │
       ├──▶ ODPT Train Status API ──▶ NLP Cause Classification & Delay Extraction
       └──▶ Open-Meteo Weather API ──▶ (Auto-Failover to JMA Official JSON)
                     │
                     ▼
      data/raw/tokyo_transit_weather.parquet  (Schema-enforced, deduplicated)
                     │
                     ▼  [Weekly MLOps Retraining: GitHub Actions]
           src/model/train.py
             ├─ Non-weather incident filtering (Noise removal)
             ├─ Domain structural features (Elevated ratio, River bridge flag)
             └─ RandomForestRegressor + Time-series validation (is_ml_ready gate)
                     │
                     ▼  [Real-Time Inference & Routing]
     src/model/delay_predictor.py  ──▶  src/optimizer/router.py (Modified Dijkstra)
                                                  │
                                                  ▼
                                   Streamlit Interactive Web App (app.py)