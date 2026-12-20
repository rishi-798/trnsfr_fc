"""Keep each live-season forecast per gameweek, so the site can show what moved since the last one.

export_site_data.py calls record() then attach(): record() saves this gameweek's forecast
and stat totals for every player to data/live/forecast_history.csv (replacing the rows if
the same gameweek is exported again), and attach() gives each player a "last_gw" entry:
their forecast at the previous recorded gameweek and the minutes, goals and assists
they added since.

Run directly with --backfill to seed earlier gameweeks from the players.json snapshots the
refresh bot committed (one per gameweek), e.g. after first adding this file.
"""
import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "data" / "live" / "forecast_history.csv"
SNAPSHOT = "site/data/players.json"
COLUMNS = ["season", "gameweek", "player_id", "predicted", "minutes", "goals", "assists", "league_position", "model_version", "restated"]
LEGACY_VERSION = "ridge-legacy-v1"


def rows_for(players, live):
    """This gameweek's rows: live-season players that have a forecast."""
    return pd.DataFrame([{
        "season": live["season"], "gameweek": live["gameweek"], "player_id": p["id"],
        "predicted": p["predicted"], "minutes": p["minutes"], "goals": p["goals"],
        "assists": p["assists"], "league_position": p["league_position"],
        "model_version": p.get("model_version") or LEGACY_VERSION, "restated": False,
    } for p in players if p["season"] == live["season"] and p["predicted"] is not None], columns=COLUMNS)


def save(history, new):
    """Replace any rows for the same season, gameweek and model version with the new ones.
    Another version's rows stay: they are what the site really forecast at the time."""
    for (season, gameweek, version) in new[["season", "gameweek", "model_version"]].drop_duplicates().itertuples(index=False):
        history = history[(history.season != season) | (history.gameweek != gameweek) | (history.model_version != version)]
    history = pd.concat([history, new], ignore_index=True).sort_values(["season", "gameweek", "player_id"])
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(HISTORY, index=False)
    return history


def load():
    history = pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame(columns=COLUMNS)
    if "model_version" not in history:
        history["model_version"] = LEGACY_VERSION
    history["model_version"] = history.model_version.fillna(LEGACY_VERSION)
    # restated = worked out later by a newer model (forecast_model.py --restate), so weekly
    # moves have something to compare with; never shown as a forecast the site made
    history["restated"] = history["restated"].fillna(False).astype(bool) if "restated" in history else False
    return history


def record(players, live):
    if not live:
        return load()
    return save(load(), rows_for(players, live))


def attach(players, live, history):
    """Add "last_gw" to each live player who also had a forecast at an earlier gameweek."""
    if not live:
        return 0
    # compare like with like: a model replacement must not look like a performance-driven move
    version = next((p.get("model_version") for p in players if p["season"] == live["season"] and p["predicted"] is not None), None)
    same_model = history[history.model_version == (version or LEGACY_VERSION)]
    earlier = same_model[(same_model.season == live["season"]) & (same_model.gameweek < live["gameweek"])]
    previous_gw = int(earlier.gameweek.max()) if not earlier.empty else None
    before = earlier[earlier.gameweek == previous_gw].set_index("player_id")
    count = 0
    for p in players:
        if p["season"] != live["season"] or p["predicted"] is None or p["id"] not in before.index:
            continue
        b = before.loc[p["id"]]
        p["last_gw"] = {
            "gameweek": previous_gw, "predicted": int(b.predicted),
            # what they added since: usually one gameweek, more if the bot skipped one
            "minutes": int(p["minutes"] - b.minutes), "goals": int(p["goals"] - b.goals),
            "assists": int(p["assists"] - b.assists),
            "league_position": None if pd.isna(b.league_position) else int(b.league_position),
        }
        count += 1
    for p in players:
        if p["season"] != live["season"]:
            continue
        records = history[(history.season == p["season"]) & (history.player_id == p["id"])
                          & (history.gameweek <= live["gameweek"]) & ~history.restated].sort_values("gameweek")
        p["forecast_history"] = [{"gameweek": int(r.gameweek), "value": int(r.predicted),
                                   "model_version": getattr(r, "model_version", LEGACY_VERSION)}
                                  for r in records.itertuples()]
    return count


def backfill():
    """Seed the history from every gameweek snapshot of players.json in git."""
    log = subprocess.run(["git", "log", "--full-history", "--format=%H", "--", SNAPSHOT], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split()
    seen, history = set(), load()
    for commit in log:  # newest first, so the last export of each gameweek wins
        shown = subprocess.run(["git", "show", f"{commit}:{SNAPSHOT}"], cwd=ROOT, capture_output=True, text=True)
        if shown.returncode:
            continue
        data = json.loads(shown.stdout)
        live = data.get("live")
        if not live or (live["season"], live["gameweek"]) in seen:
            continue
        seen.add((live["season"], live["gameweek"]))
        if not ((history.season == live["season"]) & (history.gameweek == live["gameweek"]) & ~history.restated).any():
            history = save(history, rows_for(data["players"], live))
    print(f"history has gameweeks {sorted(history.gameweek.unique().tolist())} -> {HISTORY.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backfill", action="store_true", help="seed earlier gameweeks from git history")
    if parser.parse_args().backfill:
        backfill()
    else:
        parser.print_help()
