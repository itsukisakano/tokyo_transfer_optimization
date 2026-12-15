import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src.collector.fetch_odpt import is_negated_delay_text, normalize_text

RAW_PARQUET_PATH = Path("data/raw/tokyo_transit_weather.parquet")
MODEL_OUTPUT_PATH = Path("models/delay_model.joblib")
METADATA_OUTPUT_PATH = Path("models/model_metadata.json")

LINE_STRUCTURE = {
    "JR-East.ChuoRapid": (0.85, 1),
    "JR-East.Yamanote": (0.75, 0),
    "JR-East.KeihinTohokuNegishi": (0.80, 1),
    "JR-East.SobuRapid": (0.70, 1),
    "JR-East.SaikyoKawagoe": (0.85, 1),
    "TokyoMetro.Ginza": (0.05, 0),
    "TokyoMetro.Marunouchi": (0.10, 0),
    "TokyoMetro.Hibiya": (0.15, 0),
    "TokyoMetro.Tozai": (0.35, 1),
    "TokyoMetro.Chiyoda": (0.10, 0),
    "TokyoMetro.Yurakucho": (0.15, 0),
    "TokyoMetro.Hanzomon": (0.05, 0),
    "TokyoMetro.Namboku": (0.05, 0),
    "TokyoMetro.Fukutoshin": (0.05, 0),
    "Toei.Asakusa": (0.05, 0),
    "Toei.Mita": (0.20, 0),
    "Toei.Shinjuku": (0.25, 1),
    "Toei.Oedo": (0.00, 0),
}

FEATURE_COLS = [
    "precipitation",
    "wind_gusts_10m",
    "weather_code",
    "hour",
    "dayofweek",
    "elevated_ratio",
    "river_bridge_flag",
]

# 天候では予測不可能な突発事故・外部ショック（ラベル汚染防止のため除外）
NON_WEATHER_KEYWORDS = [
    "人身事故",
    "人立入",
    "動物",
    "車両故障",
    "信号機故障",
    "急病人",
    "荷物",
    "異音",
    "停電",
    "踏切",
]


def _get_status_text(row: pd.Series) -> str:
    status_cols = [c for c in row.index if "status" in c.lower() or "text" in c.lower()]
    return " ".join(str(row[c]) for c in status_cols if pd.notna(row[c]))


def _is_non_weather_incident(row: pd.Series) -> bool:
    text = _get_status_text(row)
    return any(kw in text for kw in NON_WEATHER_KEYWORDS)


SUSPENSION_TARGET_KEYWORDS = ["見合わせ", "運休", "不通"]
DELAY_STATUS_KEYWORDS = ["遅延", "遅れ", "ダイヤ乱れ"]


def _extract_target_delay(row: pd.Series) -> float:
    """status_ja / cause_category / estimated_delay_min を根拠にラベルを決める。

    「現在、１５分以上の遅延はありません」のような平常時の否定文は正例にしない。
    """
    status = normalize_text(row.get("status_ja"))
    text = normalize_text(row.get("text_ja"))
    cause = str(row.get("cause_category") or "")
    delay_min = pd.to_numeric(row.get("estimated_delay_min"), errors="coerce")
    delay_min = 0.0 if pd.isna(delay_min) else float(delay_min)

    status_says_delay = any(k in status for k in DELAY_STATUS_KEYWORDS)

    # 平常運転、または異常を示す status がないまま遅延を否定している文は負例
    if "平常" in status or cause == "normal":
        return 0.0
    if is_negated_delay_text(text) and not status_says_delay:
        return 0.0
    if delay_min >= 999 or any(k in status or k in text for k in SUSPENSION_TARGET_KEYWORDS):
        return 60.0
    if delay_min > 0 or status_says_delay or any(k in text for k in DELAY_STATUS_KEYWORDS):
        return 15.0
    return 0.0


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    feat["precipitation"] = pd.to_numeric(df.get("precipitation", 0.0), errors="coerce").fillna(0.0)
    feat["wind_gusts_10m"] = pd.to_numeric(df.get("wind_gusts_10m", 0.0), errors="coerce").fillna(0.0)
    feat["weather_code"] = pd.to_numeric(df.get("weather_code", 0), errors="coerce").fillna(0)

    dt = pd.to_datetime(df["fetched_at"], errors="coerce")
    feat["hour"] = dt.dt.hour.fillna(12)
    feat["dayofweek"] = dt.dt.dayofweek.fillna(0)

    railway_col = next((c for c in df.columns if "railway" in c.lower()), None)
    if railway_col:
        structures = df[railway_col].map(lambda r: LINE_STRUCTURE.get(str(r), (0.5, 0)))
        feat["elevated_ratio"] = [s[0] for s in structures]
        feat["river_bridge_flag"] = [s[1] for s in structures]
    else:
        feat["elevated_ratio"] = 0.5
        feat["river_bridge_flag"] = 0

    return feat[FEATURE_COLS]


def train_and_evaluate(
    data_path: Path = RAW_PARQUET_PATH,
    model_path: Path = MODEL_OUTPUT_PATH,
    metadata_path: Path = METADATA_OUTPUT_PATH,
) -> dict:
    data_path, model_path, metadata_path = Path(data_path), Path(model_path), Path(metadata_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_parquet(data_path)
    if "weather_source" in df.columns:
        df = df[df["weather_source"] != "unavailable"].copy()

    # 非気象要因の突発遅延を除外
    non_weather_mask = df.apply(_is_non_weather_incident, axis=1)
    excluded_count = int(non_weather_mask.sum())
    df = df[~non_weather_mask].copy()

    X = build_features(df)
    y = df.apply(_extract_target_delay, axis=1)

    positive_samples = int((y > 0).sum())
    total_samples = len(df)
    # 気象モデルの学習可否は「天気が原因の正例」で判定する（非気象の正例では天候との関係を学べない）
    if "cause_category" in df.columns:
        weather_positive_samples = int(((y > 0) & (df["cause_category"] == "weather")).sum())
    else:
        weather_positive_samples = 0
    is_ml_ready = total_samples >= 500 and weather_positive_samples >= 20

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    # 全行 0 と予測した場合の MAE（モデルがこれを下回らなければ学習の意味がない）
    baseline_mae = float(mean_absolute_error(y_test, [0.0] * len(y_test)))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata = {
        "total_samples": total_samples,
        "excluded_non_weather_samples": excluded_count,
        "positive_delay_samples": positive_samples,
        "weather_positive_samples": weather_positive_samples,
        "mae": round(mae, 3),
        "baseline_mae": round(baseline_mae, 3),
        "is_ml_ready": is_ml_ready,
        "feature_cols": FEATURE_COLS,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print("学習完了:", json.dumps(metadata, ensure_ascii=False))
    return metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="遅延予測モデルの学習")
    parser.add_argument("--data", type=Path, default=RAW_PARQUET_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_OUTPUT_PATH)
    parser.add_argument("--metadata-out", type=Path, default=METADATA_OUTPUT_PATH)
    args = parser.parse_args()
    train_and_evaluate(args.data, args.model_out, args.metadata_out)
