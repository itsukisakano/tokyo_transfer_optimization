import pandas as pd
import pytest

from src.collector.fetch_odpt import extract_delay_minutes, is_negated_delay_text
from src.model.train import _extract_target_delay


def _row(status, text, cause, delay_min):
    return pd.Series(
        {"status_ja": status, "text_ja": text, "cause_category": cause, "estimated_delay_min": delay_min}
    )


# --- fetch_odpt.extract_delay_minutes ---------------------------------------

@pytest.mark.parametrize(
    "text, status",
    [
        ("現在、１５分以上の遅延はありません。", "平常運転"),
        ("現在、１５分以上の遅延はありません。", ""),  # status がなくても否定文なら 0
        ("現在、15分以上の遅れはありません。", ""),
        ("現在、平常どおり運転しています。", "平常運転"),
        ("現在、平常どおり運転しています。", ""),
        ("ただいまの時間は運行を終了しております。", "平常運転"),
        ("", ""),
    ],
)
def test_extract_delay_minutes_normal_is_zero(text, status):
    assert extract_delay_minutes(text, status) == 0


def test_extract_delay_minutes_full_width_digits():
    assert extract_delay_minutes("約１５分の遅れが出ています。", "遅延") == 15
    assert extract_delay_minutes("約15分の遅れが出ています。", "遅延") == 15


def test_extract_delay_minutes_normal_status_overrides_digits():
    assert extract_delay_minutes("約２０分の遅れが出ています。", "平常運転") == 0


@pytest.mark.parametrize(
    "text, status",
    [
        ("大雨のため、運転見合わせ中です。", ""),
        ("強風のため、王子駅前～早稲田間で運転を見合わせています。", "一部見合わせ"),
        ("台風の影響により、終日運休となります。", "運休"),
    ],
)
def test_extract_delay_minutes_suspension(text, status):
    assert extract_delay_minutes(text, status) == 999


def test_is_negated_delay_text():
    assert is_negated_delay_text("現在、１５分以上の遅延はありません。")
    assert is_negated_delay_text("遅れは発生していません。")
    assert not is_negated_delay_text("一部の列車に遅れが出ています。")


# --- train._extract_target_delay --------------------------------------------

def test_target_negated_text_is_negative_even_with_contaminated_delay():
    # 汚染済みの旧データ（estimated_delay_min=15）でも平常運転なら負例
    row = _row("平常運転", "現在、１５分以上の遅延はありません。", "normal", 15)
    assert _extract_target_delay(row) == 0.0


def test_target_negated_text_without_status_is_negative():
    row = _row("", "現在、１５分以上の遅延はありません。", "", 15)
    assert _extract_target_delay(row) == 0.0


def test_target_normal_operation_is_negative():
    row = _row("平常運転", "現在、平常どおり運転しています。", "normal", 0)
    assert _extract_target_delay(row) == 0.0


def test_target_partial_delay_is_positive():
    row = _row("一部列車遅延", "一部の列車に遅れが出ています。", "unknown", 0)
    assert _extract_target_delay(row) > 0
    # status が欠けていても本文が遅延を述べていれば正例
    row = _row("", "一部の列車に遅れが出ています。", "unknown", 0)
    assert _extract_target_delay(row) > 0


@pytest.mark.parametrize(
    "status, text, delay_min",
    [
        ("一部見合わせ", "強風のため、運転を見合わせています。", 999),
        ("運休", "台風の影響により、終日運休となります。", 999),
        ("", "大雨のため、運転見合わせ中です。", 0),
    ],
)
def test_target_suspension(status, text, delay_min):
    assert _extract_target_delay(_row(status, text, "weather", delay_min)) == 60.0
