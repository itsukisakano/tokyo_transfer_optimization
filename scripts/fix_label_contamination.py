"""既存 parquet のラベル汚染を補正して別名で保存する（元データは上書きしない）。

平常時の文章「現在、１５分以上の遅延はありません」から 15 分を拾っていた
estimated_delay_min / is_delayed_weather を、修正後の extract_delay_minutes で再計算する。

使い方:
    python -m scripts.fix_label_contamination \
        [--src data/raw/tokyo_transit_weather.parquet] \
        [--dst data/processed/tokyo_transit_weather_label_fixed.parquet]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.collector.fetch_odpt import extract_delay_minutes

DEFAULT_SRC = Path("data/raw/tokyo_transit_weather.parquet")
DEFAULT_DST = Path("data/processed/tokyo_transit_weather_label_fixed.parquet")


def count_contaminated(df: pd.DataFrame) -> int:
    """status_ja が平常運転なのに estimated_delay_min > 0 の行数。"""
    return int(((df["status_ja"] == "平常運転") & (df["estimated_delay_min"] > 0)).sum())


def fix_labels(df: pd.DataFrame) -> pd.DataFrame:
    fixed = df.copy()
    fixed["estimated_delay_min"] = [
        extract_delay_minutes(t, s) for t, s in zip(fixed["text_ja"], fixed["status_ja"])
    ]
    fixed["is_delayed_weather"] = (
        (fixed["cause_category"] == "weather") & (fixed["estimated_delay_min"] > 0)
    ).astype("int64")
    return fixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    args = parser.parse_args()

    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("--dst must differ from --src (元データは上書きしない)")

    df = pd.read_parquet(args.src)
    fixed = fix_labels(df)
    changed = int((df["estimated_delay_min"] != fixed["estimated_delay_min"]).sum())

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    fixed.to_parquet(args.dst, index=False)

    print(f"rows: {len(df)}")
    print(f"平常運転かつ estimated_delay_min>0: before={count_contaminated(df)} after={count_contaminated(fixed)}")
    print(f"estimated_delay_min を変更した行: {changed}")
    print(f"is_delayed_weather=1: before={int(df['is_delayed_weather'].sum())} after={int(fixed['is_delayed_weather'].sum())}")
    print(f"saved: {args.dst}")


if __name__ == "__main__":
    main()
