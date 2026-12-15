import json

import pandas as pd
import pytest

from src.model.train import train_and_evaluate


def _dataset(n_total: int, n_weather_pos: int, n_noise_pos: int) -> pd.DataFrame:
    rows = []
    for i in range(n_total):
        if i < n_weather_pos:
            status, text, cause, delay = "一部列車遅延", "大雨のため、一部の列車に遅れが出ています。", "weather", 20
        elif i < n_weather_pos + n_noise_pos:
            status, text, cause, delay = "一部列車遅延", "一部の列車に遅れが出ています。", "unknown", 0
        else:
            status, text, cause, delay = "平常運転", "現在、平常どおり運転しています。", "normal", 0
        rows.append({
            "fetched_at": f"2026-11-{1 + i % 28:02d}T{i % 24:02d}:00:00+09:00",
            "railway_id": "odpt.Railway:JR-East.ChuoRapid",
            "status_ja": status,
            "text_ja": text,
            "cause_category": cause,
            "estimated_delay_min": delay,
            "precipitation": 10.0 if cause == "weather" else 0.0,
            "wind_gusts_10m": 60.0 if cause == "weather" else 10.0,
            "weather_code": 63 if cause == "weather" else 0,
            "weather_source": "open-meteo",
        })
    return pd.DataFrame(rows)


def _train(tmp_path, df):
    data = tmp_path / "data.parquet"
    df.to_parquet(data, index=False)
    return train_and_evaluate(data, tmp_path / "model.joblib", tmp_path / "meta.json")


def test_non_weather_positives_do_not_make_ml_ready(tmp_path):
    # 非気象の正例が 64 件あっても、天気由来の正例が 0 件なら ML は使わない
    meta = _train(tmp_path, _dataset(800, n_weather_pos=0, n_noise_pos=64))
    assert meta["positive_delay_samples"] == 64
    assert meta["weather_positive_samples"] == 0
    assert meta["is_ml_ready"] is False


def test_weather_positives_below_threshold(tmp_path):
    meta = _train(tmp_path, _dataset(800, n_weather_pos=19, n_noise_pos=50))
    assert meta["weather_positive_samples"] == 19
    assert meta["is_ml_ready"] is False


def test_enough_weather_positives_make_ml_ready(tmp_path):
    meta = _train(tmp_path, _dataset(800, n_weather_pos=20, n_noise_pos=0))
    assert meta["weather_positive_samples"] == 20
    assert meta["is_ml_ready"] is True


def test_total_threshold_unchanged(tmp_path):
    meta = _train(tmp_path, _dataset(499, n_weather_pos=40, n_noise_pos=0))
    assert meta["is_ml_ready"] is False


def test_metadata_contains_baseline_mae(tmp_path):
    meta = _train(tmp_path, _dataset(600, n_weather_pos=30, n_noise_pos=0))
    saved = json.loads((tmp_path / "meta.json").read_text())
    assert saved["baseline_mae"] == pytest.approx(meta["baseline_mae"])
    assert saved["baseline_mae"] >= 0
