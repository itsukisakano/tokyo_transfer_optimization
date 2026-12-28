import pandas as pd

from src.model.delay_predictor import (
    LINE_PROFILES,
    TransitDelayPredictor,
    build_realtime_statuses,
    normalize_railway_id,
)
from src.model.train import build_features


def _odpt(railway_id, status, text=""):
    # fetch_tokyo_train_info() が返す形と同じ
    return {"railway_id": railway_id, "status_ja": status, "text_ja": text}


def test_normalize_railway_id():
    assert normalize_railway_id("odpt.Railway:TokyoMetro.Tozai") == "TokyoMetro.Tozai"
    assert normalize_railway_id("TokyoMetro.Tozai") == "TokyoMetro.Tozai"
    assert normalize_railway_id(None) == ""


def test_build_realtime_statuses_uses_collector_fields():
    statuses = build_realtime_statuses([
        _odpt("odpt.Railway:TokyoMetro.Tozai", "一部列車遅延", "一部の列車に遅れが出ています。"),
        _odpt("odpt.Railway:Toei.Mita", "一部見合わせ", "運転を見合わせています。"),
        _odpt("odpt.Railway:TokyoMetro.Ginza", "平常運転", "現在、１５分以上の遅延はありません。"),
    ])
    assert statuses == {"TokyoMetro.Tozai": "一部列車遅延", "Toei.Mita": "一部見合わせ"}


def test_realtime_status_reaches_prediction():
    predictor = TransitDelayPredictor()
    predictor.is_ml_ready = False  # 保存済みモデルに左右されないようにする
    statuses = build_realtime_statuses([
        _odpt("odpt.Railway:TokyoMetro.Tozai", "一部列車遅延"),
        _odpt("odpt.Railway:Toei.Mita", "一部見合わせ"),
        _odpt("odpt.Railway:TokyoMetro.Hibiya", "ダイヤ乱れ"),
    ])
    calm = {"precipitation": 0.0, "wind_gusts_10m": 0.0, "weather_code": 0}
    delays = predictor.predict_all_lines(calm, realtime_statuses=statuses)
    assert delays["TokyoMetro.Tozai"] == 15.0
    assert delays["Toei.Mita"] == 60.0
    assert delays["TokyoMetro.Hibiya"] == 15.0
    assert delays["TokyoMetro.Ginza"] == 0.0
    # 接頭辞付きのキーが別路線として紛れ込まない
    assert not any(k.startswith("odpt.Railway:") for k in delays)


def test_prefixed_and_plain_ids_give_same_prediction():
    predictor = TransitDelayPredictor()
    predictor.is_ml_ready = False
    args = dict(precipitation_mm=10.0, wind_gusts_kmh=70.0, weather_code=63)
    assert predictor.predict_line_delay("odpt.Railway:TokyoMetro.Tozai", **args) == \
        predictor.predict_line_delay("TokyoMetro.Tozai", **args)


def test_training_features_use_line_structure():
    df = pd.DataFrame({
        "fetched_at": ["2026-12-01T08:00:00+09:00"] * 3,
        "railway_id": [
            "odpt.Railway:TokyoMetro.Tozai",
            "odpt.Railway:Toei.Oedo",
            "odpt.Railway:Toei.Shinjuku",
        ],
        "precipitation": [0.0] * 3,
        "wind_gusts_10m": [0.0] * 3,
        "weather_code": [0] * 3,
    })
    feat = build_features(df)
    for i, rid in enumerate(df["railway_id"]):
        profile = LINE_PROFILES[normalize_railway_id(rid)]
        assert feat["elevated_ratio"].iloc[i] == profile.elevated_ratio
        assert feat["river_bridge_flag"].iloc[i] == profile.river_bridge_flag
    assert feat["elevated_ratio"].nunique() == 3
