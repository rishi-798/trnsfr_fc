"""Guard the time boundary, model selection, and empirical interval calibration."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import backtest_forecasts as bt
import train_model as tm


def player_row(**changes):
    row = dict.fromkeys(tm.NUMERIC, 0)
    row.update(player_id=1, season=2023, age=23, position="Midfield", minutes=3000,
               goals=20, assists=10, club_id=999, club_name="Future club", apps=38,
               club_in_pl_last_season=True, prev_league="GB1", prev_minutes=900,
               prev_goals=2, prev_assists=1, prev_stats_missing_reason=None,
               value_1y_ago=10e6, value_2y_ago=8e6, value_3y_ago=5e6,
               value_end=15e6, value_end_age_days=10, usable_for_training=True)
    row.update(changes)
    return row


def fixtures():
    games = pd.DataFrame([
        [1, "GB1", 2023, "1. Matchday", "2023-08-10", 10, 20, 2, 0],
        [2, "GB1", 2023, "2. Matchday", "2023-08-20", 20, 10, 0, 8],
        [3, "CL", 2023, "final", "2024-06-01", 10, 30, 5, 0],
        [4, "GB1", 2022, "38. Matchday", "2023-05-20", 10, 20, 0, 0],
    ], columns=["game_id", "competition_id", "season", "round", "date", "home_club_id",
                "away_club_id", "home_club_goals", "away_club_goals"])
    games["date"] = pd.to_datetime(games.date)
    apps = pd.DataFrame([[1, 1, 10, 90, 1, 0], [2, 1, 999, 90, 8, 3]],
        columns=["game_id", "player_id", "player_club_id", "minutes_played", "goals", "assists"])
    values = pd.DataFrame([[1, "2023-06-01", 10e6], [1, "2023-08-21", 50e6]],
                         columns=["player_id", "date", "market_value_in_eur"])
    values["date"] = pd.to_datetime(values.date)
    return games, apps, values


def test_snapshot_ignores_future_matches_club_and_valuation():
    games, apps, values = fixtures()
    rows = bt.snapshot(pd.DataFrame([player_row()]), apps, games, values, {"GB1"},
                       2023, pd.Timestamp("2023-08-15"), 5)
    p = rows.iloc[0]
    assert (p.minutes, p.goals, p.assists, p.apps) == (90, 1, 0, 1)
    assert p.club_id == 10 and p.club_name is None
    assert p.club_league_position == 1 and p.ucl_stage_reached == 0
    assert p.season_fraction == 1 / 38
    assert p.latest_value == 10e6
    assert p.latest_value_date <= p.snapshot_date < p.label_date
    assert p.other_league_goals == 0
    # Changing future match results and the full-season aggregate cannot change inputs.
    games.loc[games.game_id == 2, "home_club_goals"] = 100
    changed = bt.snapshot(pd.DataFrame([player_row(goals=200, club_id=123)]), apps, games, values,
                          {"GB1"}, 2023, pd.Timestamp("2023-08-15"), 5)
    pd.testing.assert_frame_equal(rows, changed)


def test_snapshot_excludes_outcome_already_known_and_future_debut():
    games, apps, values = fixtures()
    table = pd.DataFrame([player_row(value_end_age_days=330), player_row(player_id=2)])
    result = bt.snapshot(table, apps, games, values, {"GB1"}, 2023, pd.Timestamp("2023-08-15"), 5)
    assert result.empty


def test_temporal_folds_keep_entire_seasons_together():
    seasons = np.array([2024, 2022, 2023, 2022, 2024, 2023])
    folds = tm.season_splits(seasons)
    assert len(folds) == 2
    for train, valid in folds:
        assert seasons[train].max() < seasons[valid].min()
        assert len(set(seasons[valid])) == 1
        assert set(valid) == set(np.flatnonzero(seasons == seasons[valid[0]]))
    assert tm.season_splits([2022, 2022]) == []


def test_temporal_training_and_exact_explanations():
    rows = pd.DataFrame([player_row(player_id=i, season=year, age=20 + i,
                        goals=i, value_end=5e6 + i * 1e6)
                         for year in [2022, 2023, 2024] for i in range(1, 8)])
    model = tm.train(rows, temporal=True)
    assert model.validation_seasons_ == [2023, 2024]
    reasons = tm.explain(model, rows)
    np.testing.assert_allclose(reasons.sum(axis=1), model.predict(tm.features(rows)), atol=0.002)
    assert np.isfinite(tm.predict_values(model, rows)).all()
    one_season = tm.train(rows[rows.season == 2022], temporal=True)
    assert one_season[-1].alpha == tm.DEFAULT_ALPHA
    assert one_season.validation_male_ is None


@pytest.mark.parametrize("fraction", [0, -0.5, 1.1])
def test_invalid_live_progress_fails_instead_of_infinite_prediction(fraction):
    with pytest.raises(ValueError, match="season_fraction"):
        tm.features(pd.DataFrame([player_row(season_fraction=fraction)]))


def test_calibration_and_selection_do_not_use_test_outcomes():
    rows = []
    for year in [2023, 2024, 2025]:
        for i in range(10):
            row = player_row(season=year, checkpoint=10, latest_value=10e6)
            row.update({method: 12e6 + i * 1e5 for method in bt.METHODS})
            rows.append(row)
    data = pd.DataFrame(rows)
    first = bt.report(data)
    data.loc[data.season == 2025, "value_end"] = 100e6
    second = bt.report(data)
    assert first["candidate_comparison"] == second["candidate_comparison"]
    assert first["intervals"][0]["test_log_radius"] == second["intervals"][0]["test_log_radius"]
    assert first["intervals"][0]["test_coverage"] > second["intervals"][0]["test_coverage"]


def test_error_radius_uses_conservative_rank_and_rejects_invalid_data():
    assert bt.error_radius(np.arange(10), 0.8) == 8
    for invalid in [[], [np.nan], [np.inf]]:
        with pytest.raises(ValueError):
            bt.error_radius(invalid)
