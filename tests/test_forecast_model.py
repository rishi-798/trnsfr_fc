"""Guard the new forecast's time boundary, fee parsing, additive explanations and history."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_transfer_fees as fees
import forecast_history as fh
import forecast_model as fm


def raw_data():
    """Two clubs, two seasons, one fixture a day; enough for one checkpoint (50 fixtures)."""
    games, apps = [], []
    for season in (2022, 2023):
        for day in range(60):
            game = season * 1000 + day
            date = pd.Timestamp(f"{season}-08-01") + pd.Timedelta(days=day)
            games.append([game, "GB1", season, "1", date, 10, 20, 2, 1])
            for player, club in ((1, 10), (2, 20)):
                apps.append([game, player, club, 1, 0, 90, season, date, "GB1"])
    games = pd.DataFrame(games, columns=["game_id", "competition_id", "season", "round", "date", "home_club_id",
                                         "away_club_id", "home_club_goals", "away_club_goals"])
    apps = pd.DataFrame(apps, columns=["game_id", "player_id", "player_club_id", "goals", "assists", "minutes_played",
                                       "season", "date", "competition_id"])
    values = pd.DataFrame([[p, d, v] for p in (1, 2) for d, v in (("2021-06-01", 4e6), ("2022-01-15", 5e6), ("2022-06-01", 6e6),
                           ("2023-01-15", 8e6), ("2023-06-01", 10e6), ("2024-06-01", 30e6))],
                          columns=["player_id", "date", "market_value_in_eur"])
    values["date"] = pd.to_datetime(values.date)
    players = pd.DataFrame({"name": ["A One", "B Two"], "position": "Attack", "sub_position": "Centre-Forward",
                            "date_of_birth": pd.Timestamp("2002-01-01")}, index=pd.Index([1, 2], name="player_id"))
    moves = pd.DataFrame({"player_id": [1, 2], "transfer_date": pd.to_datetime(["2023-07-01", "2024-01-10"]), "transfer_fee": [12e6, 99e6]})
    return {"games": games, "apps": apps, "valuations": values.sort_values("date"), "players": players, "fees": moves}


def test_snapshot_uses_nothing_dated_after_it(monkeypatch):
    monkeypatch.setattr(fm, "CHECKPOINTS", (5,))
    before = fm.build_snapshots(raw_data(), [2023])
    row = before.set_index("player_id").loc[1]
    assert (row.minutes, row.goals, row.value_start, row.value_1y, row.value_end) == (4500, 50, 10e6, 6e6, 30e6)
    assert row.fee_eur == 12e6
    assert np.isnan(before.set_index("player_id").fee_eur[2])  # signed after the snapshot
    # rewriting everything after the cutoff changes the answer, never the inputs
    raw, cutoff = raw_data(), before.cutoff.iloc[0]
    raw["apps"].loc[raw["apps"].date > cutoff, "goals"] = 9
    raw["games"].loc[raw["games"].date > cutoff, "home_club_goals"] = 9
    raw["valuations"].loc[raw["valuations"].date > cutoff, "market_value_in_eur"] = 1e6
    after = fm.build_snapshots(raw, [2023])
    pd.testing.assert_frame_equal(fm.features(before), fm.features(after))


def test_every_feature_has_one_reason_and_explanations_add_up(monkeypatch):
    assert len(fm.FEATURES) == len(set(fm.FEATURES))

    class Model:
        def predict(self, X):
            X = np.nan_to_num(np.asarray(X))
            return np.tanh(X[:, 0] * X[:, 1]) + X.sum(axis=1) / 100
    monkeypatch.setattr(fm, "features", lambda rows: rows[fm.FEATURES])
    rng = np.random.default_rng(0)
    rows, background = (pd.DataFrame(rng.random((n, len(fm.FEATURES))), columns=fm.FEATURES) for n in (6, 60))
    models = {"point": [Model()]}
    np.testing.assert_allclose(fm.explain(models, rows, background).sum(axis=1), fm.point(models, rows))


def test_margin_gives_target_coverage():
    rng = np.random.default_rng(1)
    rows = pd.DataFrame({"value_start": 1e7, "value_end": 1e7 * np.exp(rng.normal(0, 0.3, 500)), "low": -0.1, "high": 0.1})
    shift, y = fm.margin(rows), np.log(rows.value_end / rows.value_start)
    assert y.between(-0.1 - shift, 0.1 + shift).mean() == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize("cell, expected", [
    ("{{ntsh|15500000}}£15.5m", ("fee", 17825000)), ("€30m", ("fee", 30000000)), ("£750,000", ("fee", 862500)),
    ("Undisclosed", ("undisclosed", None)), ("Free", ("free", None)), ("Loan (£2m fee)", ("loan", None)),
    ("£900m", ("undisclosed", None)),
])
def test_fee_cells(cell, expected):
    assert fees.parse_fee(cell, 2026) == expected


def test_fee_table_handles_shared_dates_and_skips_ambiguous_names():
    table = """{| class="wikitable"
!Date
!Player
!Moving from
!Moving to
!Fee
|-
| rowspan="2" |9 July 2026
|{{sortname|José|Pérez}}
|[[A F.C.|A]]
|[[B F.C.|B]]
|£10m<ref>x|y</ref>
|-
|{{sortname|John|Smith}}
|[[A F.C.|A]]
|[[B F.C.|B]]
|£20m
|}"""
    moves = fees.parse(table, 2026, "page")
    assert moves.date.tolist() == ["2026-07-09"] * 2 and moves.to_club.tolist() == ["B", "B"]
    players = pd.DataFrame({"player_id": [1, 2, 3], "name": ["Jose Perez", "John Smith", "John Smith"]})
    assert fees.fees_for(players, 2026, "2026-08-01", moves).to_dict() == {1: 11500000.0}
    assert fees.fees_for(players, 2026, "2026-07-01", moves).empty


def test_weekly_moves_compare_one_model_and_restated_rows_stay_out_of_the_record(tmp_path, monkeypatch):
    monkeypatch.setattr(fh, "HISTORY", tmp_path / "history.csv")
    row = {"season": 2026, "player_id": 1, "minutes": 90, "goals": 0, "assists": 0, "league_position": 3}
    history = pd.DataFrame([
        {**row, "gameweek": 14, "predicted": 50, "model_version": "old", "restated": False},
        {**row, "gameweek": 14, "predicted": 80, "model_version": "new", "restated": True},
    ])
    live = {"season": 2026, "gameweek": 15}
    player = {"id": 1, "season": 2026, "predicted": 100, "minutes": 180, "goals": 1, "assists": 0,
              "league_position": 2, "model_version": "new"}
    history = fh.save(history, fh.rows_for([player], live))
    assert fh.attach([player], live, history) == 1
    assert player["last_gw"]["predicted"] == 80
    assert [(h["gameweek"], h["value"]) for h in player["forecast_history"]] == [(14, 50), (15, 100)]
