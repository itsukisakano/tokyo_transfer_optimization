from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

import src.collector.fetch_odpt as fetch_odpt
import src.collector.fetch_weather as fetch_weather
from src.optimizer.router import TransitRouter

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_has_no_own_penalty_formula():
    source = APP_PATH.read_text(encoding="utf-8")
    assert "normal_risk_penalty" not in source
    assert "* 0.5" not in source


@pytest.mark.parametrize("origin, dest", [("新宿", "東京"), ("新宿", "渋谷")])
def test_app_shows_router_expected_minutes(monkeypatch, origin, dest):
    monkeypatch.setattr(fetch_weather, "fetch_tokyo_weather",
                        lambda *a, **k: {"precipitation": 0.0, "wind_gusts_10m": 0.0, "weather_code": 0})
    monkeypatch.setattr(fetch_odpt, "fetch_tokyo_train_info", lambda *a, **k: [])

    at = st_testing.AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    at.sidebar.radio[0].set_value("悪天候シミュレーション（手動設定）").run()
    [s for s in at.sidebar.selectbox if s.label == "出発駅"][0].set_value(origin)
    [s for s in at.sidebar.selectbox if s.label == "到着駅"][0].set_value(dest)
    at.run()
    assert not at.exception, at.exception

    risk_aversion = [s for s in at.sidebar.slider if "リスク回避" in s.label][0].value
    delay_df = next(d.value for d in at.dataframe if "予想遅延リスク (分)" in d.value.columns)
    delays = dict(zip(delay_df["路線名"], delay_df["予想遅延リスク (分)"]))
    assert any(v > 0 for v in delays.values())

    router = TransitRouter()
    normal = router.find_optimal_route(origin, dest, delays, risk_aversion, optimize_for_delay=False)
    opt = router.find_optimal_route(origin, dest, delays, risk_aversion)

    shown_normal, shown_opt = (m.value for m in at.metric[:2])
    assert shown_normal == f"{normal['expected_minutes']} 分"
    assert shown_opt == f"{opt['expected_minutes']} 分"
