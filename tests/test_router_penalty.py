from pathlib import Path

import pandas as pd
import pytest

from src.optimizer.router import TransitRouter

RA = 1.2
DELAY = 20.0
PENALTY = DELAY * RA * 0.5  # 乗車1回あたり 12分


def _router(tmp_path: Path, edges: list[tuple]) -> TransitRouter:
    df = pd.DataFrame(edges, columns=["from_station", "from_line", "to_station", "to_line", "base_minutes", "edge_type"])
    stations = sorted(set(df.from_station) | set(df.to_station))
    nodes = pd.DataFrame({"station_name": stations, "lat": 35.68, "lon": 139.76})
    df.to_csv(tmp_path / "edges.csv", index=False)
    nodes.to_csv(tmp_path / "nodes.csv", index=False)
    return TransitRouter(edges_path=tmp_path / "edges.csv", nodes_path=tmp_path / "nodes.csv")


def test_single_line_three_segments_penalized_once(tmp_path):
    r = _router(tmp_path, [
        ("A", "X", "B", "X", 5, "ride"),
        ("B", "X", "C", "X", 5, "ride"),
        ("C", "X", "D", "X", 4, "ride"),
    ])
    res = r.find_optimal_route("A", "D", {"X": DELAY}, RA)
    assert res["base_minutes"] == 14.0
    assert res["boardings"] == 1
    assert res["expected_minutes"] == pytest.approx(14.0 + PENALTY)  # 3区間でも1回分だけ


def test_transfer_route_penalized_per_boarding(tmp_path):
    r = _router(tmp_path, [
        ("A", "X", "B", "X", 5, "ride"),
        ("B", "X", "C", "X", 5, "ride"),
        ("C", "X", "C", "Y", 3, "transfer"),
        ("C", "Y", "D", "Y", 4, "ride"),
        ("D", "Y", "E", "Y", 4, "ride"),
    ])
    res = r.find_optimal_route("A", "E", {"X": DELAY, "Y": 10.0}, RA)
    assert res["boardings"] == 2
    assert res["base_minutes"] == 21.0
    assert res["expected_minutes"] == pytest.approx(21.0 + PENALTY + 10.0 * RA * 0.5)


def test_reboarding_same_line_counts_each_boarding(tmp_path):
    # X に乗り、Y に乗り換え、また X に乗り直す（X の区間は B-C で途切れている）
    r = _router(tmp_path, [
        ("A", "X", "B", "X", 5, "ride"),
        ("B", "X", "B", "Y", 2, "transfer"),
        ("B", "Y", "C", "Y", 5, "ride"),
        ("C", "Y", "C", "X", 2, "transfer"),
        ("C", "X", "D", "X", 5, "ride"),
    ])
    res = r.find_optimal_route("A", "D", {"X": DELAY, "Y": DELAY}, RA)
    assert res["boardings"] == 3
    assert res["expected_minutes"] == pytest.approx(19.0 + 3 * PENALTY)


def test_walking_through_line_node_without_riding_is_not_penalized(tmp_path):
    # 大手町(東西線) -> 東京(JR中央線快速) のような徒歩乗り換えで、乗っていない路線 Z は加算しない
    r = _router(tmp_path, [
        ("A", "X", "B", "X", 5, "ride"),
        ("B", "X", "B", "Z", 2, "transfer"),
        ("B", "Z", "C", "Y", 8, "transfer"),
        ("C", "Y", "D", "Y", 4, "ride"),
    ])
    res = r.find_optimal_route("A", "D", {"Z": 100.0}, RA)
    assert res["used_lines"] == ["X", "Y"]
    assert res["expected_minutes"] == res["base_minutes"] == 19.0


def test_penalty_shifts_choice_by_boardings_not_segments(tmp_path):
    # 区間数の多い路線が不当に不利にならない: 4区間 12分の X と 1区間 13分の Y、同じ遅延
    r = _router(tmp_path, [
        ("A", "X", "B", "X", 3, "ride"),
        ("B", "X", "C", "X", 3, "ride"),
        ("C", "X", "D", "X", 3, "ride"),
        ("D", "X", "E", "X", 3, "ride"),
        ("A", "Y", "E", "Y", 13, "ride"),
    ])
    res = r.find_optimal_route("A", "E", {"X": DELAY, "Y": DELAY}, RA)
    assert res["used_lines"] == ["X"]
    assert res["expected_minutes"] == pytest.approx(12.0 + PENALTY)


def test_zero_delay_expected_equals_base_on_real_network():
    r = TransitRouter()
    stations = sorted(r.df_nodes["station_name"].unique())
    for o in stations:
        for d in stations:
            if o == d:
                continue
            for optimize in (True, False):
                res = r.find_optimal_route(o, d, {}, RA, optimize_for_delay=optimize)
                assert res["expected_minutes"] == res["base_minutes"], (o, d)


def test_normal_route_is_base_shortest_and_never_beats_optimal():
    r = TransitRouter()
    lines = set(r.df_edges.from_line)
    delays = {line: DELAY for line in lines}
    stations = sorted(r.df_nodes["station_name"].unique())
    for o in stations:
        for d in stations:
            if o == d:
                continue
            normal = r.find_optimal_route(o, d, delays, RA, optimize_for_delay=False)
            shortest = r.find_optimal_route(o, d, {}, 0.0)
            opt = r.find_optimal_route(o, d, delays, RA)
            assert normal["base_minutes"] == shortest["base_minutes"], (o, d)
            assert opt["expected_minutes"] <= normal["expected_minutes"], (o, d)
