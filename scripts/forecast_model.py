"""In-season forecast: what a Premier League player will be worth next 30 June, given the
season so far. Replaces the live-season rows that train_model.py writes.

How it differs from train_model.py (kept as the benchmark):
  - learns from dated mid-season snapshots, the situation it is used in, not full-season totals
  - learns from 13 seasons of the five biggest leagues, not a few Premier League seasons
  - knows the player's place in the squad (value against team-mates) and any reported fee
  - gradient boosting, predicting log(value next June / value last June)
Everything it sees is dated on or before the snapshot, and market values are frozen at the
June before the season, because that is all the live site has (the source is paused).

Each forecast also gets:
  - a range: 10th-90th percentile models, widened or narrowed per checkpoint by how far
    earlier seasons' out-of-sample outcomes fell outside (conformalised quantile regression)
  - a breakout chance, for players 23 or under worth up to €40m: value up at least 50% and
    at least €5m by June
  - precedents: the most similar players at the same stage of earlier seasons, and what
    happened to them

Usage:
  python scripts/forecast_model.py             fit on every finished season, forecast the live one
  python scripts/forecast_model.py --backtest  walk forward over past seasons (about 20 minutes)
  python scripts/forecast_model.py --restate 14  also record gameweek 14 as this model sees it,
                                               so weekly moves work right after a model change

Run --backtest again after any change here: live ranges use its calibration, and the model
refuses to forecast with a calibration from another version. Historical inputs are frozen,
so the weekly refresh doesn't need to.

Writes data/processed/{predictions,explanations}.csv (live season only), live_outlook.json
and, with --backtest, forecast_model_metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

import build_training_table as btt
import fetch_transfer_fees
import train_model as tm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed"
METRICS = OUT / "forecast_model_metrics.json"
OUTLOOK = OUT / "live_outlook.json"
PREVIOUS = OUT / "forecast_backtest.csv"  # the earlier model on the same snapshots (backtest_forecasts.py)

MODEL_VERSION = "boost-snapshots-v1"
TRAIN_LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1"]
HISTORY_LEAGUES = TRAIN_LEAGUES + ["NL1", "PO1", "BE1", "TR1", "SC1", "GR1", "DK1", "RU1", "UKR1"]
FIRST_SEASON = 2013
CHECKPOINTS = (5, 10, 15, 20, 30)  # gameweeks; the end of the day with fixture number 10 x checkpoint
BACKTEST_SEASONS = range(2020, 2026)
TEST_SEASON = 2025
COVERAGE = 0.8
BREAKOUT_AGE, BREAKOUT_MAX_VALUE, BREAKOUT_RISE, BREAKOUT_GAIN = 23, 40e6, 1.5, 5e6
NEIGHBOURS, SHOWN_PRECEDENTS = 25, 4

SUB_POSITIONS = ["Goalkeeper", "Centre-Back", "Left-Back", "Right-Back", "Defensive Midfield", "Central Midfield",
                 "Attacking Midfield", "Left Midfield", "Right Midfield", "Left Winger", "Right Winger",
                 "Second Striker", "Centre-Forward"]
# every feature belongs to exactly one reason the site can show
REASONS = {
    "age": ["age"],
    "minutes": ["minutes_share", "minutes_share_change"],
    "goals": ["goals", "goals_rate"],
    "assists": ["assists", "assists_rate"],
    "market_value_history": ["log_value", "trend_half", "trend_1y", "trend_2y", "from_peak", "valuations", "years_valued",
                             "valuation_age"],
    "transfer_fee": ["fee", "fee_known"],
    "squad_standing": ["squad_level", "value_vs_squad", "squad_rank", "league_level", "changed_club",
                       "previous_club_level", "step_up"],
    "club_finish": ["club_position", "points_per_game", "goal_diff_per_game"],
    "ucl": ["ucl_stage"], "promoted": ["new_to_league"], "position": ["sub_position"],
    "last_season": ["prev_share", "prev_goals_rate", "prev_assists_rate"],
    "season_stage": ["season_fraction", "premier_league"],
}
FEATURES = [c for cols in REASONS.values() for c in cols]

# chosen on 2020/21-2024/25 only
SHARED = dict(learning_rate=0.05, min_samples_leaf=100, l2_regularization=10, max_features=0.5, early_stopping=False)
POINT = dict(SHARED, max_leaf_nodes=63, max_iter=250)
TAILS = dict(SHARED, max_leaf_nodes=15, max_iter=200)
SEEDS = 3


# --- snapshots --------------------------------------------------------------------------

def load_raw():
    games = pd.read_csv(btt.RAW / "games.csv.gz", parse_dates=["date"]).dropna(subset=["home_club_goals", "away_club_goals"])
    apps = pd.read_csv(btt.RAW / "appearances.csv.gz", usecols=["game_id", "player_id", "player_club_id", "goals",
                                                                "assists", "minutes_played"])
    apps = apps.merge(games[["game_id", "season", "date", "competition_id"]], on="game_id")
    valuations = pd.read_csv(btt.RAW / "player_valuations.csv.gz", parse_dates=["date"])
    transfers = pd.read_csv(btt.RAW / "transfers.csv.gz", parse_dates=["transfer_date"])
    return {
        "games": games, "apps": apps[apps.competition_id.isin(HISTORY_LEAGUES)],
        "valuations": valuations[valuations.market_value_in_eur > 0].sort_values("date"),
        "players": pd.read_csv(btt.RAW / "players.csv.gz", parse_dates=["date_of_birth"]).set_index("player_id"),
        "fees": transfers[transfers.transfer_fee > 0].sort_values("transfer_date"),
    }


def latest_values(valuations, date):
    known = valuations[valuations.date <= date].drop_duplicates("player_id", keep="last")
    return known.set_index("player_id")[["market_value_in_eur", "date"]].set_axis(["value", "date"], axis=1)


def totals(apps):
    return apps.groupby("player_id").agg(minutes=("minutes_played", "sum"), goals=("goals", "sum"), assists=("assists", "sum"))


def main_club(apps):
    """Club and league with the most minutes; ties go to the lower club id so reruns agree."""
    by_club = apps.groupby(["player_id", "player_club_id", "competition_id"]).minutes_played.sum().reset_index()
    by_club = by_club.sort_values(["minutes_played", "player_club_id"], ascending=[False, True]).drop_duplicates("player_id")
    return by_club.set_index("player_id")[["player_club_id", "competition_id"]].set_axis(["club_id", "league"], axis=1)


def standings(games):
    sides = [games[["competition_id", f"{a}_club_id", f"{a}_club_goals", f"{b}_club_goals"]]
             .set_axis(["league", "club_id", "scored", "conceded"], axis=1) for a, b in (("home", "away"), ("away", "home"))]
    results = pd.concat(sides)
    results["points"] = 3 * (results.scored > results.conceded) + (results.scored == results.conceded)
    table = results.groupby(["league", "club_id"]).agg(played=("points", "size"), points=("points", "sum"),
                                                       scored=("scored", "sum"), conceded=("conceded", "sum")).reset_index()
    table["gd"] = table.scored - table.conceded
    table = table.sort_values(["points", "gd", "scored"], ascending=False)
    table["club_position"] = table.groupby("league").cumcount() + 1
    table["points_per_game"], table["goal_diff_per_game"] = table.points / table.played, table.gd / table.played
    return table.set_index("club_id")


def add_background(rows, season, raw):
    """Everything known on 30 June before the season. rows is indexed by player_id and has
    this season's club_id and league. Used for past snapshots and the live season alike."""
    rows, start = rows.copy(), pd.Timestamp(f"{season}-06-30")
    valuations = raw["valuations"]
    before = latest_values(valuations, start)
    rows["value_start"], valued_on = before.value, before.date
    rows["valuation_age"] = (start - valued_on.reindex(rows.index)).dt.days
    for name, date in {"value_half": f"{season}-01-31", "value_1y": f"{season - 1}-06-30", "value_2y": f"{season - 2}-06-30"}.items():
        rows[name] = latest_values(valuations, date).value
    past = valuations[valuations.date <= start].groupby("player_id")
    rows["value_peak"], rows["valuations"] = past.market_value_in_eur.max(), past.size()
    rows["years_valued"] = (start - past.date.min().reindex(rows.index)).dt.days / 365.25

    last = raw["apps"][raw["apps"].season == season - 1]
    rows = rows.join(totals(last).add_prefix("prev_"))
    last_club = main_club(last)
    rows["prev_club_id"], rows["prev_league_id"] = last_club.club_id, last_club.league
    rows["changed_club"] = (rows.prev_club_id.notna() & (rows.prev_club_id != rows.club_id)).astype(int)

    info = raw["players"].reindex(rows.index)
    rows["name"], rows["position"], rows["sub_position"] = info.name, info.position, info.sub_position
    rows["age"] = (pd.Timestamp(f"{season}-08-01") - info.date_of_birth).dt.days / 365.25

    log_value = np.log(rows.value_start)
    rows["squad_level"] = log_value.groupby(rows.club_id).transform("mean")  # players used so far
    rows["value_vs_squad"] = log_value - rows.squad_level
    rows["squad_rank"] = rows.value_start.groupby(rows.club_id).rank(ascending=False)
    rows["league_level"] = log_value.groupby(rows.league).transform("mean")
    old_squads = np.log(before.value.reindex(last_club.index)).groupby(last_club.club_id).mean()
    rows["previous_club_level"] = rows.prev_club_id.map(old_squads)
    rows["step_up"] = np.where(rows.changed_club == 1, rows.squad_level - rows.previous_club_level, 0)
    return rows


def build_snapshots(raw, seasons=range(FIRST_SEASON, TEST_SEASON + 1)):
    """One row per player, finished season and checkpoint, with the value the season ended on."""
    games, records = raw["games"], []
    for season in seasons:
        played = games[(games.season == season) & games.competition_id.isin(TRAIN_LEAGUES)]
        fixtures = played[played.competition_id == btt.LEAGUE].sort_values("date")
        season_games = standings(played).played
        previous = standings(games[(games.season == season - 1) & games.competition_id.isin(TRAIN_LEAGUES)])
        established = set(zip(previous.index, previous.league))
        end = latest_values(raw["valuations"], f"{season + 1}-06-30")
        apps = raw["apps"][(raw["apps"].season == season) & raw["apps"].competition_id.isin(TRAIN_LEAGUES)]
        champions = games[(games.season == season) & (games.competition_id == "CL")]
        for checkpoint in CHECKPOINTS:
            cutoff = fixtures.iloc[checkpoint * 10 - 1].date
            so_far = apps[apps.date <= cutoff]
            rows = totals(so_far)
            rows = rows[rows.minutes > 0].join(main_club(so_far))
            table = standings(played[played.date <= cutoff])
            for column in ("played", "club_position", "points_per_game", "goal_diff_per_game"):
                rows[column] = rows.club_id.map(table[column])
            rows["season_fraction"] = (rows.played / rows.club_id.map(season_games)).clip(upper=1)
            rows["new_to_league"] = [int(pair not in established) for pair in zip(rows.club_id, rows.league)]
            cup = champions[champions.date <= cutoff]
            stage = cup["round"].map(btt.ucl_stage)
            reached = pd.concat([stage.groupby(cup[f"{side}_club_id"]).max() for side in ("home", "away")])
            rows["ucl_stage"] = rows.club_id.map(reached.groupby(level=0).max()).fillna(0)
            rows = add_background(rows, season, raw)
            signed = raw["fees"][raw["fees"].transfer_date.between(f"{season}-05-15", cutoff)]
            rows["fee_eur"] = signed.drop_duplicates("player_id", keep="last").set_index("player_id").transfer_fee
            rows["latest_value"] = latest_values(raw["valuations"], cutoff).value
            rows["value_end"], rows["label_date"] = end.value, end.date
            rows = rows.assign(season=season, checkpoint=checkpoint, cutoff=cutoff)
            # the answer must post-date the snapshot and be fresh enough to count as an answer
            fresh = (pd.Timestamp(f"{season + 1}-06-30") - rows.label_date).dt.days <= btt.MAX_LABEL_AGE_DAYS
            records.append(rows[(rows.value_start > 0) & (rows.value_end > 0) & (rows.label_date > cutoff) & fresh].reset_index())
    return pd.concat(records, ignore_index=True)


def live_rows(raw, live=None, until=None):
    """The same columns for the season in progress, from update_live.py's FPL rows."""
    live = pd.read_csv(tm.LIVE) if live is None else live
    season = int(live.season.iloc[0])
    rows = live.set_index("player_id")
    rows = pd.DataFrame({
        "club_id": rows.club_id, "league": btt.LEAGUE, "minutes": rows.minutes, "goals": rows.goals, "assists": rows.assists,
        "played": (rows.season_fraction * 38).round(), "season_fraction": rows.season_fraction,
        "club_position": rows.club_league_position, "points_per_game": rows.club_points_per_game,
        "goal_diff_per_game": rows.club_goal_diff_per_game, "ucl_stage": rows.ucl_stage_reached,
        "new_to_league": (~rows.club_in_pl_last_season.astype(bool)).astype(int),
    })
    rows = add_background(rows, season, raw)
    # our Transfermarkt copy only knows signings up to early July, so reported fees fill the gap
    until = until or pd.Timestamp.now().strftime("%Y-%m-%d")
    known = raw["fees"][raw["fees"].transfer_date.between(f"{season}-05-15", until)]
    known = known.drop_duplicates("player_id", keep="last").set_index("player_id").transfer_fee
    reported = fetch_transfer_fees.fees_for(rows.reset_index()[["player_id", "name"]], season, until)
    rows["fee_eur"] = reported.reindex(rows.index).fillna(known.reindex(rows.index))
    rows = rows.assign(season=season)
    return rows[rows.value_start > 0].reset_index()


def features(rows):
    X = pd.DataFrame(index=rows.index)
    log = lambda a, b: np.log(rows[a] / rows[b])
    shrink = lambda stat, minutes: rows[stat] / (rows[minutes] + 450) * 90  # per 90, steadied for small samples
    X["age"] = rows.age
    X["minutes_share"] = rows.minutes / (rows.played * 90)
    X["prev_share"] = rows.prev_minutes / (38 * 90)
    X["minutes_share_change"] = X.minutes_share - X.prev_share
    X["goals"], X["goals_rate"] = rows.goals, shrink("goals", "minutes")
    X["assists"], X["assists_rate"] = rows.assists, shrink("assists", "minutes")
    X["prev_goals_rate"], X["prev_assists_rate"] = shrink("prev_goals", "prev_minutes"), shrink("prev_assists", "prev_minutes")
    X["log_value"] = np.log(rows.value_start)
    X["trend_half"], X["trend_1y"] = log("value_start", "value_half"), log("value_start", "value_1y")
    X["trend_2y"], X["from_peak"] = log("value_1y", "value_2y"), log("value_start", "value_peak")
    X["fee"], X["fee_known"] = log("fee_eur", "value_start"), rows.fee_eur.notna().astype(int)
    X["sub_position"] = rows.sub_position.map({name: i for i, name in enumerate(SUB_POSITIONS)})
    X["premier_league"] = (rows.league == btt.LEAGUE).astype(int)
    for column in FEATURES:
        if column not in X:
            X[column] = rows[column]
    return X[FEATURES].astype(float)


# --- model ------------------------------------------------------------------------------

def broke_out(rows):
    return ((rows.value_end >= BREAKOUT_RISE * rows.value_start) & (rows.value_end - rows.value_start >= BREAKOUT_GAIN)).astype(int)


def breakout_eligible(rows):
    return (rows.age.astype(float) < BREAKOUT_AGE + 1) & (rows.value_start <= BREAKOUT_MAX_VALUE)


def fit(history):
    X, y = features(history), np.log(history.value_end / history.value_start)
    tail = lambda q: HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=0, **TAILS).fit(X, y)
    return {
        "point": [HistGradientBoostingRegressor(loss="absolute_error", random_state=seed, **POINT).fit(X, y) for seed in range(SEEDS)],
        "low": tail((1 - COVERAGE) / 2), "high": tail((1 + COVERAGE) / 2),
        "breakout": HistGradientBoostingClassifier(random_state=0, **TAILS).fit(X, broke_out(history)),
    }


def point(models, X):
    return np.mean([m.predict(X) for m in models["point"]], axis=0)


def forecast(models, rows):
    """Log changes: the forecast, the raw range around it, and the breakout chance."""
    X, out = features(rows), rows.copy()
    out["point"] = point(models, X)
    out["low"] = np.minimum(models["low"].predict(X), out.point)
    out["high"] = np.maximum(models["high"].predict(X), out.point)
    out["breakout"] = models["breakout"].predict_proba(X)[:, 1]
    return out


def margin(rows):
    """How far the raw range must move at both ends for COVERAGE of these outcomes to fall inside."""
    y = np.log(rows.value_end / rows.value_start)
    misses = np.sort(np.maximum(rows.low - y, y - rows.high).to_numpy())
    return float(misses[min(len(misses), int(np.ceil((len(misses) + 1) * COVERAGE))) - 1])


def precedents(rows, history):
    """For each row, the most similar player-seasons at the same stage and position."""
    def scaled(r):
        share = r.minutes / (r.played * 90)
        involvement = (r.goals + r.assists) / (r.minutes + 450) * 90
        return np.column_stack([np.log(r.value_start) / 0.35, r.age / 1.5, share / 0.15, involvement / 0.12,
                                r.value_vs_squad / 0.6, np.log(r.value_start / r.value_1y).fillna(0) / 0.5])
    found = {}
    for position, group in rows.groupby("position"):
        pool = history[history.position == position]
        pool_scaled = np.nan_to_num(scaled(pool))
        for key, x in zip(group.index, np.nan_to_num(scaled(group))):
            order = np.argsort(((pool_scaled - x) ** 2).sum(axis=1), kind="stable")[:NEIGHBOURS * 3]
            near = pool.iloc[order]
            found[key] = near[near.player_id != rows.player_id[key]].drop_duplicates("player_id").head(NEIGHBOURS)
    return found


def explain(models, rows, background, samples=48):
    """Each reason's share of the forecast (Shapley values, in log-change units).

    Walks from typical past players to this one, switching one reason at a time in random
    order. Every walk starts and ends at real predictions, so base + sum(reasons) equals the
    forecast exactly.
    """
    rng = np.random.default_rng(tm.SEED)
    X = features(rows).to_numpy()
    start = features(background).to_numpy()[rng.choice(len(background), samples, replace=False)]
    columns = [[FEATURES.index(c) for c in cols] for cols in REASONS.values()]
    orders = [rng.permutation(len(columns)) for _ in start]
    walks = []
    for z, order in zip(start, orders):
        walker = np.repeat(z[None, :], len(X), axis=0)
        walks.append(walker.copy())
        for reason in order:
            walker[:, columns[reason]] = X[:, columns[reason]]
            walks.append(walker.copy())
    values = point(models, pd.DataFrame(np.concatenate(walks), columns=FEATURES))
    values = values.reshape(samples, len(columns) + 1, len(X))
    share = np.zeros((len(X), len(columns)))
    for steps, order in zip(np.diff(values, axis=1), orders):
        share[:, order] += steps.T / samples
    return pd.DataFrame(share, columns=list(REASONS), index=rows.index).assign(base=values[:, 0].mean())


# --- backtest ---------------------------------------------------------------------------

def backtest(raw):
    """Forecast each past season from earlier ones, with the fees Wikipedia reported by then."""
    snapshots, done = build_snapshots(raw), []
    for season in BACKTEST_SEASONS:
        history = snapshots[snapshots.season < season]
        rows = snapshots[(snapshots.season == season) & (snapshots.league == btt.LEAGUE)].copy()
        for cutoff, part in rows.groupby("cutoff"):
            reported = fetch_transfer_fees.fees_for(part[["player_id", "name"]], season, cutoff)
            rows.loc[part.index, "fee_eur"] = part.player_id.map(reported)
        rows = forecast(fit(history), rows)
        similar = {}
        for checkpoint, part in rows.groupby("checkpoint"):
            similar.update(precedents(part, history[history.checkpoint == checkpoint]))
        rows["precedents"] = pd.Series({k: np.median(np.log(n.value_end / n.value_start)) for k, n in similar.items()})
        done.append(rows)
        error = np.abs(rows.point - np.log(rows.value_end / rows.value_start)).mean()
        print(f"{season}/{(season + 1) % 100}: {len(rows)} snapshots, mean absolute log error {error:.4f}", flush=True)
    return pd.concat(done, ignore_index=True)


def report(rows):
    rows = rows.copy()
    for name in ("point", "precedents"):
        rows[f"{name}_eur"] = rows.value_start * np.exp(rows[name])
    methods = {MODEL_VERSION: "point_eur", "precedents": "precedents_eur", "value_1y_ago": "value_start", "latest_value": "latest_value"}
    if PREVIOUS.exists():
        previous = pd.read_csv(PREVIOUS, usecols=["player_id", "season", "checkpoint", "legacy_ridge"])
        rows = rows.merge(previous, on=["player_id", "season", "checkpoint"], how="left")
        methods["legacy_ridge"] = "legacy_ridge"
    y = np.log(rows.value_end / rows.value_start)

    intervals = []
    for (season, checkpoint), part in rows.groupby(["season", "checkpoint"]):
        earlier = rows[(rows.season < season) & (rows.checkpoint == checkpoint)]
        if earlier.empty:
            continue
        shift = margin(earlier)
        rows.loc[part.index, "inside"] = y[part.index].between(part.low - shift, part.high + shift).astype(float)
        if season == TEST_SEASON:
            intervals.append({"checkpoint": int(checkpoint), "target_coverage": COVERAGE, "test_n": len(part),
                              "test_coverage": round(float(rows.inside[part.index].mean()), 4),
                              # live ranges may also learn from the test season: it is over
                              "live_margin": margin(rows[rows.checkpoint == checkpoint])})

    groups = {
        "all": rows.season > 0, "under_21": rows.age < 21, "age_29_plus": rows.age >= 29,
        "signed_for_known_fee": rows.fee_eur.notna(), "changed_club": rows.changed_club == 1,
        "promoted": rows.new_to_league == 1, "missing_prev_stats": rows.prev_minutes.isna(),
        "under_quarter_of_minutes": rows.minutes < 0.25 * rows.played * 90,
        "start_under_5m": rows.value_start < 5e6, "start_40m_plus": rows.value_start >= 40e6,
        **{f"position_{p.lower()}": rows.position == p for p in ["Attack", "Midfield", "Defender", "Goalkeeper"]},
    }
    results, coverage = [], []
    for season in sorted(rows.season.unique()):
        for group, mask in groups.items():
            chosen = rows[mask & (rows.season == season)]
            if chosen.empty:
                continue
            if chosen.inside.notna().all():
                coverage.append({"season": int(season), "group": group, "n": len(chosen), "coverage": round(float(chosen.inside.mean()), 4)})
            for checkpoint, part in [("all", chosen), *chosen.groupby("checkpoint")]:
                for method, column in methods.items():
                    scored = part.dropna(subset=[column] + (["legacy_ridge"] if "legacy_ridge" in methods and season >= 2023 else []))
                    if len(scored):
                        results.append({"season": int(season), "checkpoint": checkpoint if checkpoint == "all" else int(checkpoint),
                                        "group": group, "method": method, **tm.scores(scored.value_end, scored[column])})

    breakouts = []
    candidates = rows[breakout_eligible(rows)].assign(hit=lambda r: broke_out(r))
    for (season, checkpoint), part in candidates.groupby(["season", "checkpoint"]):
        picks = part.nlargest(20, "breakout")
        breakouts.append({"season": int(season), "checkpoint": int(checkpoint), "candidates": len(part),
                          "base_rate": round(float(part.hit.mean()), 3), "top20_hit_rate": round(float(picks.hit.mean()), 3),
                          "top20_by_minutes": round(float(part.nlargest(20, "minutes").hit.mean()), 3),
                          "mean_chance": round(float(part.breakout.mean()), 3),
                          "auc": round(float(roc_auc_score(part.hit, part.breakout)), 3)})
    # observed breakout rate for each band of stated chance, so the site can say what a chance has meant
    bands = pd.cut(candidates.breakout, [0, 0.1, 0.25, 0.5, 0.75, 1], include_lowest=True)
    calibration = [{"from": max(0, round(b.left, 2)), "to": round(b.right, 2), "n": len(g), "stated": round(float(g.breakout.mean()), 3),
                    "observed": round(float(g.hit.mean()), 3)} for b, g in candidates.groupby(bands, observed=True)]
    return {
        "model_version": MODEL_VERSION, "evaluation_kind": "dated_in_season_reconstruction", "test_season": TEST_SEASON,
        "design_seasons": [int(s) for s in BACKTEST_SEASONS if s < TEST_SEASON], "results": results, "intervals": intervals,
        "coverage_by_group": coverage, "breakout": breakouts, "breakout_calibration": calibration,
        "limitations": [
            "The historical data is today's copy, not an archive: later corrections may be present.",
            "Positions come from today's data, not what was recorded at the time.",
            "Fees are from Wikipedia lists as they read now; some were reported after the snapshot date.",
            "Training assists follow Transfermarkt's definition; this season's follow the Fantasy Premier League's, which is more generous.",
            "Ranges assume next season's surprises look like past ones. A market-wide shock would break that.",
        ],
    }


# --- live -------------------------------------------------------------------------------

def predict_live(models, rows, metrics):
    """Forecast, calibrated range and breakout chance in euros."""
    if metrics["model_version"] != MODEL_VERSION:
        raise SystemExit("calibration is from another model version: run forecast_model.py --backtest")
    out = forecast(models, rows)
    margins = {i["checkpoint"]: i["live_margin"] for i in metrics["intervals"]}
    gameweek = rows.season_fraction * 38
    nearest = gameweek.map(lambda g: min(margins, key=lambda c: (abs(c - g), c)))
    shift = nearest.map(margins)
    euros = lambda change: (rows.value_start * np.exp(change)).round(-4)
    # before gameweek 5 nothing was tested, so no range is shown
    tested = gameweek >= min(margins) - 0.5
    return pd.DataFrame({
        "player_id": rows.player_id, "season": rows.season, "predicted_value": euros(out.point),
        "trained_on": f"{FIRST_SEASON}-{TEST_SEASON}", "model_version": MODEL_VERSION,
        "range_low": euros(np.minimum(out.low - shift, out.point)).where(tested),
        "range_high": euros(np.maximum(out.high + shift, out.point)).where(tested),
        "range_checkpoint": nearest, "breakout_chance": out.breakout.round(3).where(breakout_eligible(rows)),
        "fee_eur": rows.fee_eur,
    })


def describe(near):
    """Summary and closest examples of a player's precedents, for the site."""
    change = near.value_end / near.value_start
    return {
        "n": len(near), "rose": int((change >= 1.25).sum()), "fell": int((change <= 0.8).sum()),
        "median_change": round(float(change.median() - 1), 3),
        "closest": [{"name": r.name, "season": int(r.season), "league": r.league, "age": int(r.age),
                     "minutes_share": round(float(r.minutes / (r.played * 90)), 2), "start": int(r.value_start), "end": int(r.value_end)}
                    for r in near.head(SHOWN_PRECEDENTS).itertuples(index=False)],
    }


def replace_season(path, rows, season):
    table = pd.read_csv(path)
    pd.concat([table[table.season != season], rows], ignore_index=True).to_csv(path, index=False)


def restate(models, raw, metrics, gameweek):
    """Record an earlier gameweek of this season as this model would have forecast it."""
    import forecast_history
    import update_live
    bootstrap, fixtures = update_live.fetch("bootstrap-static/"), update_live.fetch("fixtures/")
    matches = update_live.MATCHES.read_bytes()
    live, _ = update_live.build(bootstrap, fixtures, gameweek)
    update_live.MATCHES.write_bytes(matches)  # build() rewrites the review file; keep the current gameweek's
    deadline = next(e["deadline_time"][:10] for e in bootstrap["events"] if e["id"] == gameweek)
    predicted = predict_live(models, live_rows(raw, live, deadline), metrics).merge(
        live[["player_id", "gameweek", "minutes", "goals", "assists", "club_league_position"]], on="player_id")
    predicted = predicted.rename(columns={"predicted_value": "predicted", "club_league_position": "league_position"})
    predicted["predicted"] = predicted.predicted.astype(int)
    predicted["restated"] = True
    forecast_history.save(forecast_history.load(), predicted[forecast_history.COLUMNS])
    print(f"restated gameweek {gameweek} for {len(predicted)} players")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--restate", type=int, metavar="GAMEWEEK")
    args = parser.parse_args()
    raw = load_raw()
    if args.backtest:
        metrics = report(backtest(raw))
        METRICS.write_text(json.dumps(metrics, indent=1, allow_nan=False) + "\n")
        return

    metrics = json.loads(METRICS.read_text())
    history, rows = build_snapshots(raw), live_rows(raw)
    models = fit(history)
    season = int(rows.season.iloc[0])
    predictions = predict_live(models, rows, metrics)
    replace_season(tm.PREDICTIONS, predictions, season)

    stage = min(CHECKPOINTS, key=lambda c: (abs(c - 38 * rows.season_fraction.median()), c))
    same_stage = history[history.checkpoint == stage]
    reasons = explain(models, rows, same_stage[same_stage.league == btt.LEAGUE])
    replace_season(tm.EXPLANATIONS, reasons.round(4).assign(player_id=rows.player_id, season=season), season)
    similar = precedents(rows, same_stage)
    OUTLOOK.write_text(json.dumps({"model_version": MODEL_VERSION, "season": season, "checkpoint": stage, "precedents": {
        str(rows.player_id[k]): describe(near) for k, near in similar.items()}}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} live forecasts, {rows.fee_eur.notna().sum()} with a reported fee, trained on {len(history)} snapshots")
    if args.restate:
        restate(models, raw, metrics, args.restate)


if __name__ == "__main__":
    main()
