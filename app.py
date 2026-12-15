import json
from pathlib import Path
import pandas as pd
import streamlit as st

from src.collector.fetch_weather import fetch_tokyo_weather
from src.collector.fetch_odpt import fetch_tokyo_train_info
from src.model.delay_predictor import TransitDelayPredictor
from src.optimizer.router import TransitRouter

st.set_page_config(
    page_title="Tokyo Transit Delay Risk & Route Optimizer",
    page_icon="🚃",
    layout="wide",
)

# ODPT英語ID と router.py 内日本語路線名のマッピング
ODPT_TO_JP_LINE = {
    "JR-East.ChuoRapid": "JR中央線快速",
    "JR-East.Yamanote": "JR山手線",
    "JR-East.KeihinTohokuNegishi": "JR京浜東北線",
    "JR-East.SobuRapid": "JR総武線快速",
    "JR-East.SaikyoKawagoe": "JR埼京線",
    "JR-East.Keiyo": "JR京葉線",
    "TokyoMetro.Ginza": "東京メトロ銀座線",
    "TokyoMetro.Marunouchi": "東京メトロ丸ノ内線",
    "TokyoMetro.Hibiya": "東京メトロ日比谷線",
    "TokyoMetro.Tozai": "東京メトロ東西線",
    "TokyoMetro.Chiyoda": "東京メトロ千代田線",
    "TokyoMetro.Yurakucho": "東京メトロ有楽町線",
    "TokyoMetro.Hanzomon": "東京メトロ半蔵門線",
    "TokyoMetro.Namboku": "東京メトロ南北線",
    "TokyoMetro.Fukutoshin": "東京メトロ副都心線",
    "Toei.Asakusa": "都営浅草線",
    "Toei.Mita": "都営三田線",
    "Toei.Shinjuku": "都営新宿線",
    "Toei.Oedo": "都営大江戸線",
}


@st.cache_resource
def load_engines():
    router = TransitRouter()
    predictor = TransitDelayPredictor()
    return router, predictor


@st.cache_data(ttl=300)
def get_live_conditions():
    weather = fetch_tokyo_weather()
    try:
        odpt_rows = fetch_tokyo_train_info()
        statuses = {
            r.get("railway", ""): r.get("status_text", "")
            for r in odpt_rows
            if r.get("railway")
        }
    except Exception:
        statuses = {}
    return weather, statuses


router, predictor = load_engines()
stations = sorted(router.df_nodes["station_name"].dropna().unique().tolist())

# --- ヘッダー ---
st.title("🚃 東京鉄道 遅延リスク予測 × 最適ルート探索エンジン")
st.caption("気象データ × 路線の物理構造（高架・長大橋梁比率）× 機械学習ハイブリッド予測による事前予防型ルーティング")

# --- サイドバー：検索・シナリオ設定 ---
with st.sidebar:
    st.header("1. 移動ルート設定")
    default_origin = stations.index("新宿") if "新宿" in stations else 0
    default_dest = stations.index("東京") if "東京" in stations else min(1, len(stations) - 1)
    origin = st.selectbox("出発駅", stations, index=default_origin)
    dest = st.selectbox("到着駅", stations, index=default_dest)

    risk_aversion = st.slider(
        "遅刻リスク回避度（保守性）",
        min_value=0.0,
        max_value=2.5,
        value=1.2,
        step=0.1,
        help="0.0は平常時の最短時間のみ重視。値が大きいほど遅延リスクの高い地上・高架路線を強く回避します。",
    )

    st.divider()
    st.header("2. 気象・運行シナリオ")
    mode = st.radio(
        "入力データソース",
        ["リアルタイム気象・ODPTデータ", "悪天候シミュレーション（手動設定）"],
    )

    live_weather, live_statuses = get_live_conditions()

    if mode == "リアルタイム気象・ODPTデータ":
        precip = float(live_weather.get("precipitation") or 0.0)
        gust = float(live_weather.get("wind_gusts_10m") or 0.0)
        w_code = int(live_weather.get("weather_code") or 0)
        statuses = live_statuses
        st.info(f"現在の東京: 降水量 {precip} mm/h / 最大瞬間風速 {gust} km/h")
    else:
        scenario_preset = st.selectbox(
            "プリセット選択",
            ["強風・ゲリラ豪雨（台風接近）", "激しい雨（時間30mm）", "暴風（最大瞬間風速 80km/h）", "カスタム"],
        )
        if scenario_preset == "強風・ゲリラ豪雨（台風接近）":
            precip, gust, w_code = 35.0, 85.0, 95
        elif scenario_preset == "激しい雨（時間30mm）":
            precip, gust, w_code = 30.0, 35.0, 65
        elif scenario_preset == "暴風（最大瞬間風速 80km/h）":
            precip, gust, w_code = 2.0, 80.0, 3
        else:
            precip = st.slider("降水量 (mm/h)", 0.0, 80.0, 20.0, 1.0)
            gust = st.slider("最大瞬間風速 (km/h)", 0.0, 120.0, 65.0, 1.0)
            w_code = 63 if precip > 0 else 0
        statuses = {}

    st.divider()
    st.header("3. モデル稼働ステータス")
    meta_path = Path("models/model_metadata.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        st.write(f"- 蓄積学習データ: **{meta.get('total_samples', 0)} 件**")
        st.write(f"- 除外済み突発事故: **{meta.get('excluded_non_weather_samples', 0)} 件**")
        st.write(f"- 推論エンジン: **{'MLモデル (RandomForest)' if predictor.is_ml_ready else '物理構造ベースライン (データ蓄積中)'}**")

# --- 遅延予測の実行 ---
sim_weather = {
    "precipitation": precip,
    "wind_gusts_10m": gust,
    "weather_code": w_code,
}
raw_delays = predictor.predict_all_lines(sim_weather, realtime_statuses=statuses)

# router.py 用の日本語路線名辞書へ変換
jp_delays = {}
for odpt_line, delay_min in raw_delays.items():
    jp_name = ODPT_TO_JP_LINE.get(odpt_line, odpt_line)
    jp_delays[jp_name] = max(jp_delays.get(jp_name, 0.0), delay_min)

# --- メイン画面：ルート比較 ---
if origin == dest:
    st.warning("出発駅と到着駅には異なる駅を選択してください。")
else:
    try:
        # 通常ルート = 平常時の最短経路。期待時間は router が最適ルートと同じ数え方で計算する
        route_normal = router.find_optimal_route(
            origin, dest, predicted_delays=jp_delays, risk_aversion=risk_aversion, optimize_for_delay=False
        )
        route_opt = router.find_optimal_route(origin, dest, predicted_delays=jp_delays, risk_aversion=risk_aversion)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("⏱️ 通常の最短ルート（遅延未考慮）")
            normal_expected_under_weather = route_normal["expected_minutes"]
            st.metric(
                label="天候リスク込み期待所要時間",
                value=f"{normal_expected_under_weather} 分",
                delta=f"平常時 {route_normal['base_minutes']} 分",
                delta_color="off",
            )
            st.write("**使用路線:**", " → ".join(route_normal["used_lines"]))
            with st.expander("乗り換え・区間詳細", expanded=True):
                for step in route_normal["steps"]:
                    st.text(step)

        with col2:
            st.subheader("🛡️ リスク回避・最適ルート（本システム提案）")
            diff = round(route_opt["expected_minutes"] - normal_expected_under_weather, 1)
            st.metric(
                label="天候リスク込み期待所要時間",
                value=f"{route_opt['expected_minutes']} 分",
                delta=f"{diff:+.1f} 分（通常ルート比）",
                delta_color="inverse",
            )
            st.write("**使用路線:**", " → ".join(route_opt["used_lines"]))
            with st.expander("乗り換え・区間詳細", expanded=True):
                for step in route_opt["steps"]:
                    st.text(step)

        # 路線別遅延リスク一覧と駅マップ
        st.divider()
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.subheader("📊 路線別 予想遅延リスク（上位路線）")
            df_delay = pd.DataFrame(
                [{"路線名": k, "予想遅延リスク (分)": v} for k, v in jp_delays.items()]
            ).sort_values("予想遅延リスク (分)", ascending=False)
            st.dataframe(df_delay, use_container_width=True, hide_index=True, height=320)

        with c_right:
            st.subheader("🗺️ 対象ネットワーク駅マップ")
            st.map(router.df_nodes.rename(columns={"lon": "longitude", "lat": "latitude"}), zoom=11)

    except Exception as e:
        st.error(f"ルート計算中にエラーが発生しました: {e}")
