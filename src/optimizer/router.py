from __future__ import annotations
import math
from pathlib import Path
import networkx as nx
import pandas as pd

NODES_PATH = Path("data/master/station_nodes.csv")
EDGES_PATH = Path("data/master/network_edges.csv")

# 遅延ペナルティ = 予測遅延 × risk_aversion × DELAY_PENALTY_FACTOR（乗車1回につき1回）
DELAY_PENALTY_FACTOR = 0.5
WAIT, ONBOARD = "wait", "onboard"


def calc_walking_minutes_fallback(
    lat1: float, lon1: float, lat2: float, lon2: float, detour_factor: float = 1.3
) -> float:
    """Fallback walking time calculation (80m/min) when explicit transfer data is unavailable."""
    r = 6371000  # Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    straight_dist_m = 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    walking_dist_m = straight_dist_m * detour_factor
    return round(max(2.0, walking_dist_m / 80.0), 1)


class TransitRouter:
    def __init__(self, edges_path: Path = EDGES_PATH, nodes_path: Path = NODES_PATH):
        self.df_edges = pd.read_csv(edges_path)
        self.df_nodes = pd.read_csv(nodes_path)
        self.graph = self._build_base_graph()

    def _build_base_graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for _, row in self.df_edges.iterrows():
            u = (row["from_station"], row["from_line"])
            v = (row["to_station"], row["to_line"])
            minutes = float(row["base_minutes"])
            edge_type = row["edge_type"]
            line_name = row["from_line"] if edge_type == "ride" else "transfer"

            # Add bidirectional edges
            g.add_edge(u, v, base_minutes=minutes, edge_type=edge_type, line=line_name)
            g.add_edge(v, u, base_minutes=minutes, edge_type=edge_type, line=line_name)
        return g

    @staticmethod
    def delay_penalty(line_delay: float, risk_aversion: float) -> float:
        """1回の乗車に加算する遅延ペナルティ（分）。"""
        return max(0.0, float(line_delay)) * max(0.0, float(risk_aversion)) * DELAY_PENALTY_FACTOR

    def _build_boarding_graph(self, delays: dict[str, float], risk_aversion: float) -> nx.DiGraph:
        """乗車1回につき1回だけペナルティが付くよう、駅×路線を「待ち」と「乗車中」に分けたグラフ。

        - (駅, 路線, WAIT) -ride-> (次駅, 路線, ONBOARD): 乗り込む辺。base + ペナルティ
        - (駅, 路線, ONBOARD) -ride-> (次駅, 路線, ONBOARD): 乗り続ける辺。base のみ
        - (駅, 路線, ONBOARD) -alight-> (駅, 路線, WAIT): 降車。0分
        - (駅, A, WAIT) -transfer-> (駅', B, WAIT): 乗り換え・徒歩。base のみ
        どの重みも負にならないので、ダイクストラ法でそのまま最短経路を求められる。
        """
        g = nx.DiGraph()
        for u, v, data in self.graph.edges(data=True):
            base = float(data["base_minutes"])
            if data["edge_type"] == "ride":
                line = data["line"]
                penalty = self.delay_penalty(delays.get(line, 0.0), risk_aversion)
                attrs = dict(edge_type="ride", line=line, base_minutes=base)
                g.add_edge((*u, WAIT), (*v, ONBOARD), penalty=penalty, boarding=True, **attrs)
                g.add_edge((*u, ONBOARD), (*v, ONBOARD), penalty=0.0, boarding=False, **attrs)
            else:
                g.add_edge((*u, WAIT), (*v, WAIT), edge_type=data["edge_type"], line=data["line"],
                           base_minutes=base, penalty=0.0, boarding=False)
        for station, line in self.graph.nodes:
            g.add_edge((station, line, ONBOARD), (station, line, WAIT), edge_type="alight", line=line,
                       base_minutes=0.0, penalty=0.0, boarding=False)
        for _, _, data in g.edges(data=True):
            data["weight"] = data["base_minutes"] + data["penalty"]
        return g

    def find_optimal_route(
        self,
        origin_station: str,
        dest_station: str,
        predicted_delays: dict[str, float] | None = None,
        risk_aversion: float = 1.0,
        optimize_for_delay: bool = True,
    ) -> dict:
        """
        Find optimal route considering predicted line delays.
        predicted_delays: mapping of line_name -> expected delay minutes
        risk_aversion: multiplier for delay penalty (1.0 = expected value, >1.0 = conservative)
        optimize_for_delay: True なら遅延込みの期待時間が最小の経路を選ぶ。False なら平常時の
            最短経路を選び、その経路の遅延込み期待時間を同じ数え方で返す（通常ルートの表示用）。

        遅延ペナルティ（遅延 × risk_aversion × 0.5）は乗車1回につき1回だけ加算する。
        """
        delays = predicted_delays or {}
        g = self._build_boarding_graph(delays, risk_aversion)

        start_node = ("__START__", origin_station, WAIT)
        end_node = ("__END__", dest_station, WAIT)

        origin_candidates = [n for n in g.nodes if n[0] == origin_station and n[2] == WAIT]
        dest_candidates = [n for n in g.nodes if n[0] == dest_station]

        if not origin_candidates or not dest_candidates:
            raise ValueError(f"Unknown station: {origin_station} or {dest_station}")

        virtual = dict(base_minutes=0.0, penalty=0.0, weight=0.0, boarding=False)
        for node in origin_candidates:
            g.add_edge(start_node, node, edge_type="access", line="start", **virtual)
        for node in dest_candidates:
            g.add_edge(node, end_node, edge_type="egress", line="end", **virtual)

        path = nx.dijkstra_path(g, start_node, end_node, weight="weight" if optimize_for_delay else "base_minutes")

        total_base_min = 0.0
        total_penalty_min = 0.0
        boardings = 0
        steps = []
        used_lines = set()

        for u, v in zip(path[1:-2], path[2:-1]):
            edge = g[u][v]
            if edge["edge_type"] == "alight":
                continue
            total_base_min += edge["base_minutes"]
            total_penalty_min += edge["penalty"]
            if edge["edge_type"] == "ride":
                used_lines.add(edge["line"])
                boardings += int(edge["boarding"])
            steps.append(
                f"{u[0]}({u[1]}) -> {v[0]}({v[1]}) [{edge['edge_type']}: {edge['base_minutes'] + edge['penalty']:.1f}m]"
            )

        return {
            "origin": origin_station,
            "destination": dest_station,
            "base_minutes": round(total_base_min, 1),
            "expected_minutes": round(total_base_min + total_penalty_min, 1),
            "boardings": boardings,
            "used_lines": sorted(used_lines),
            "steps": steps,
        }


if __name__ == "__main__":
    router = TransitRouter()

    print("=== Case 1: Normal Weather (新宿 -> 東京) ===")
    res_normal = router.find_optimal_route("新宿", "東京")
    print(f"所要時間(平常): {res_normal['base_minutes']}分 / 使用路線: {res_normal['used_lines']}")
    for s in res_normal["steps"]:
        print("  ", s)

    print("\n=== Case 2: Strong Wind / Heavy Rain (JR中央線快速が25分遅延予測) ===")
    storm_delays = {"JR中央線快速": 25.0, "JR京葉線": 30.0, "東京メトロ東西線": 20.0}
    res_storm = router.find_optimal_route("新宿", "東京", predicted_delays=storm_delays, risk_aversion=1.2)
    print(f"平常基準: {res_storm['base_minutes']}分 -> 遅延考慮期待時間: {res_storm['expected_minutes']}分 / 使用路線: {res_storm['used_lines']}")
    for s in res_storm["steps"]:
        print("  ", s)
