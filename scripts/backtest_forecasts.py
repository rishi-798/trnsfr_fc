"""Reconstruct dated in-season inputs and compare forecasts on later seasons.

Checkpoints are the end of the day containing the 50th, 100th, 150th, 200th
and 300th completed Premier League fixture, approximately GW5/10/15/20/30.
Postponed fixtures are ordered by the date actually played, never by round.
The frozen source is not a vintage archive: later corrections, historical
position changes and differences between Transfermarkt and FPL remain limitations.
Run before train_model.py/export_site_data.py when historical inputs change.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import build_training_table as btt
import train_model as tm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed"
CHECKPOINTS = (5, 10, 15, 20, 30)
METHODS = ("season_ridge", "snapshot_ridge", "snapshot_boosting", "legacy_ridge")


def standings(games):
    """Standings from completed results only; administrative deductions aren't in this feed."""
    home = games[["home_club_id", "home_club_goals", "away_club_goals"]].copy()
    away = games[["away_club_id", "away_club_goals", "home_club_goals"]].copy()
    home.columns = away.columns = ["club_id", "scored", "conceded"]
    results = pd.concat([home, away], ignore_index=True)
    results["points"] = 3 * (results.scored > results.conceded) + (results.scored == results.conceded)
    table = results.groupby("club_id").agg(played=("points", "size"), points=("points", "sum"),
                                           scored=("scored", "sum"), conceded=("conceded", "sum"))
    table["gd"] = table.scored - table.conceded
    table = table.reset_index().sort_values(["points", "gd", "scored", "club_id"],
                                            ascending=[False, False, False, True])
    table["club_league_position"] = np.arange(1, len(table) + 1)
    return table.set_index("club_id")


def snapshot(table, appearances, games, valuations, covered_leagues, season, cutoff, checkpoint):
    """Replace every current-season aggregate with facts dated on/before cutoff."""
    known_games = games[(games.season == season) & (games.date <= cutoff)]
    pl = known_games[known_games.competition_id == btt.LEAGUE]
    known_apps = appearances[appearances.game_id.isin(known_games.game_id)]
    league_apps = known_apps[known_apps.game_id.isin(pl.game_id)]
    totals = league_apps.groupby("player_id").agg(apps=("game_id", "size"),
        minutes=("minutes_played", "sum"), goals=("goals", "sum"), assists=("assists", "sum"))
    totals = totals[totals.minutes > 0]
    # As-of main club, not the club the player finishes the season at.
    club_minutes = league_apps.groupby(["player_id", "player_club_id"]).minutes_played.sum().reset_index()
    main = club_minutes.sort_values(["minutes_played", "player_club_id"], ascending=[False, True])
    main = main.drop_duplicates("player_id").set_index("player_id").player_club_id
    rows = table[table.season == season].set_index("player_id").copy()
    rows = rows.loc[rows.index.intersection(totals.index)]
    for col in ("apps", "minutes", "goals", "assists"):
        rows[col] = totals[col]
    rows["club_id"] = main
    rows["club_name"] = None  # full-season identity must not survive into an as-of record
    league = standings(pl)
    rows["club_league_position"] = rows.club_id.map(league.club_league_position)
    rows["season_fraction"] = rows.club_id.map(league.played) / 38
    previous = games[(games.season == season - 1) & (games.competition_id == btt.LEAGUE)]
    previous_clubs = set(previous.home_club_id) | set(previous.away_club_id)
    rows["club_in_pl_last_season"] = rows.club_id.isin(previous_clubs)
    ucl = known_games[known_games.competition_id == "CL"].copy()
    ucl["stage"] = ucl["round"].map(btt.ucl_stage)
    stages = pd.concat([
        ucl[["home_club_id", "stage"]].rename(columns={"home_club_id": "club_id"}),
        ucl[["away_club_id", "stage"]].rename(columns={"away_club_id": "club_id"}),
    ]).groupby("club_id").stage.max()
    rows["ucl_stage_reached"] = rows.club_id.map(stages).fillna(0)
    other_ids = known_games[known_games.competition_id.isin(covered_leagues - {btt.LEAGUE})].game_id
    other = known_apps[known_apps.game_id.isin(other_ids)].groupby("player_id").agg(
        other_league_minutes=("minutes_played", "sum"), other_league_goals=("goals", "sum"),
        other_league_assists=("assists", "sum"))
    for col in other.columns:
        rows[col] = other[col].reindex(rows.index).fillna(0)
    latest = valuations[(valuations.date <= cutoff) & (valuations.market_value_in_eur > 0)]
    latest = latest.sort_values("date").drop_duplicates("player_id", keep="last").set_index("player_id")
    rows["latest_value"] = latest.market_value_in_eur
    rows["latest_value_date"] = latest.date
    rows["snapshot_date"] = cutoff
    rows["checkpoint"] = checkpoint
    rows["league_matches_played"] = len(pl)
    label_date = pd.Timestamp(f"{season + 1}-06-30") - pd.to_timedelta(rows.value_end_age_days, unit="D")
    rows["label_date"] = label_date
    # A stale value already known at the snapshot is not a future outcome.
    rows = rows[rows.usable_for_training & rows.value_1y_ago.gt(0)
                & rows.value_end.gt(0) & (label_date > cutoff)]
    return rows.reset_index()


def build_snapshots():
    table = pd.read_csv(tm.TABLE)
    games = pd.read_csv(btt.RAW / "games.csv.gz", parse_dates=["date"])
    games = games.dropna(subset=["home_club_goals", "away_club_goals"])
    appearances = pd.read_csv(btt.RAW / "appearances.csv.gz")
    valuations = pd.read_csv(btt.RAW / "player_valuations.csv.gz", parse_dates=["date"])
    competitions = pd.read_csv(btt.RAW / "competitions.csv.gz")
    covered = set(competitions.loc[competitions.type == "domestic_league", "competition_id"])
    records = []
    for season in sorted(table.season.unique()):
        league = games[(games.season == season) & (games.competition_id == btt.LEAGUE)].sort_values("date")
        if len(league) != 380:
            raise ValueError(f"{season}: expected 380 completed PL fixtures, found {len(league)}")
        for checkpoint in CHECKPOINTS:
            cutoff = league.iloc[checkpoint * 10 - 1].date
            records.append(snapshot(table, appearances, games, valuations, covered, season, cutoff, checkpoint))
    return pd.concat(records, ignore_index=True)


def error_radius(errors, coverage=0.8):
    """Finite-sample absolute-log residual quantile, with conservative rank rounding."""
    errors = np.sort(np.asarray(errors, dtype=float))
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("calibration requires finite residuals")
    rank = min(len(errors), int(np.ceil((len(errors) + 1) * coverage)))
    return float(errors[rank - 1])


def evaluate(snapshots):
    full = pd.read_csv(tm.TABLE)
    full = full[full.usable_for_training & full.value_1y_ago.gt(0) & full.value_end.gt(0)]
    forecasts = []
    for year in sorted(snapshots.season.unique())[1:]:
        history = full[full.season < year]
        past = snapshots[snapshots.season < year]
        rows = snapshots[snapshots.season == year].copy()
        models = {
            "season_ridge": tm.train(history, temporal=True),
            "snapshot_ridge": tm.train(past, temporal=True),
            "legacy_ridge": make_pipeline(tm.ClipToTrainingRange(), StandardScaler(), tm_legacy()),
            "snapshot_boosting": make_pipeline(tm.ClipToTrainingRange(), HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_leaf_nodes=15, min_samples_leaf=30,
                l2_regularization=10, early_stopping=False, random_state=tm.SEED)),
        }
        models["legacy_ridge"].fit(tm.features(history), tm.target(history))
        models["snapshot_boosting"].fit(tm.features(past), tm.target(past))
        for name, model in models.items():
            rows[name] = tm.predict_values(model, rows)
        forecasts.append(rows)
        print(f"backtested {year}/{str(year + 1)[2:]}: {len(rows)} dated player snapshots", flush=True)
    return pd.concat(forecasts, ignore_index=True)


def tm_legacy():
    return RidgeCV(alphas=tm.ALPHAS)


def report(predictions):
    records = []
    for (year, checkpoint), rows in predictions.groupby(["season", "checkpoint"]):
        groups = {"all": rows, "missing_prev_stats": rows[rows.prev_minutes.isna()],
                  "promoted": rows[~rows.club_in_pl_last_season.astype(bool)]}
        groups.update({f"position_{p.lower()}": g for p, g in rows.groupby("position")})
        for group, part in groups.items():
            if part.empty:
                continue
            for method in (*METHODS, "value_1y_ago", "latest_value"):
                score = tm.scores(part.value_end, part[method])
                records.append({"season": int(year), "checkpoint": int(checkpoint),
                                "group": group, "method": method, **score})
    result = {"model_version": tm.MODEL_VERSION, "evaluation_kind": "dated_in_season_reconstruction",
              "checkpoint_definition": "end of day after checkpoint × 10 completed PL fixtures",
              "test_season": tm.TEST_SEASON, "results": records,
              "limitations": ["Frozen source, not a vintage archive: later source corrections may be present.",
                  "Historical positions come from the source snapshot, not dated position histories.",
                  "Standings exclude administrative points deductions.",
                  "Transfermarkt historical assists and live FPL assists use different definitions.",
                  "Intervals are empirical; season shifts can reduce coverage."]}
    # Model comparison is selected on pre-test seasons, never on the final test year.
    validation = [r for r in records if r["season"] < tm.TEST_SEASON and r["group"] == "all"
                  and r["method"] in METHODS and r["season"] >= 2024]
    if validation:
        means = {m: float(np.mean([r["male"] for r in validation if r["method"] == m])) for m in METHODS}
        result["candidate_comparison"] = {"validation_seasons": sorted({r["season"] for r in validation}),
            "mean_checkpoint_male": means, "best_on_validation": min(means, key=means.get),
            "production_method": "legacy_ridge", "automatic_promotion": False}
    intervals = []
    for checkpoint, rows in predictions.groupby("checkpoint"):
        before = rows[rows.season < tm.TEST_SEASON]
        test = rows[rows.season == tm.TEST_SEASON]
        if before.empty or test.empty:
            continue
        radius = error_radius(np.abs(np.log(before.legacy_ridge / before.value_end)))
        coverage = np.mean(np.abs(np.log(test.legacy_ridge / test.value_end)) <= radius)
        live_radius = error_radius(np.abs(np.log(rows.legacy_ridge / rows.value_end)))
        intervals.append({"checkpoint": int(checkpoint), "target_coverage": 0.8,
            "test_coverage": round(float(coverage), 4), "test_n": len(test),
            "test_log_radius": radius, "calibration_n": len(before),
            "live_log_radius": live_radius, "live_calibration_n": len(rows),
            "live_calibration_last_season": int(rows.season.max())})
    result["intervals"] = intervals
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    snapshots = build_snapshots()
    snapshots.to_csv(OUT / "forecast_snapshots.csv", index=False)
    predictions = evaluate(snapshots)
    predictions.to_csv(OUT / "forecast_backtest.csv", index=False)
    metrics = report(predictions)
    metrics["training_table_sha256"] = hashlib.sha256(tm.TABLE.read_bytes()).hexdigest()
    (OUT / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics.get("candidate_comparison"), indent=2))
    print("interval coverage on test season:", [(r["checkpoint"], r["test_coverage"]) for r in metrics["intervals"]])


if __name__ == "__main__":
    main()
