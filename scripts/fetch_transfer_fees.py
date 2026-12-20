"""Fetch reported transfer fees for English clubs from Wikipedia's transfer lists.

Why: our Transfermarkt copy stops in early July 2026, before most of that summer's
signings. A fee is the freshest price signal there is for a new signing, and the forecast
model uses it (forecast_model.py). In backtests, fees from these pages were within a few
percent of Transfermarkt's own for the players both cover.

Covers each summer window from 2020 (older ones are only used to backtest the model with the
fees it would really have had) plus this season's winter window once that page exists.
Fees in pounds are converted at a fixed yearly rate. Loans, free transfers and "undisclosed"
deals are kept with no fee. Text is CC BY-SA 4.0; we keep only the facts and link the page.

Writes data/live/transfer_fees.csv. If a page can't be fetched, that season's rows are kept.

Usage:
  python scripts/fetch_transfer_fees.py         this season's windows
  python scripts/fetch_transfer_fees.py --all   every season back to 2020
"""
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

from update_live import LIVE_SEASON, fold

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "live" / "transfer_fees.csv"
COLUMNS = ["season", "date", "player", "from_club", "to_club", "kind", "fee_eur", "page"]
FIRST_SEASON = 2020
# average GBP -> EUR around each summer; fees are rounded far more coarsely than this moves
GBP_EUR = {2020: 1.11, 2021: 1.17, 2022: 1.17, 2023: 1.16, 2024: 1.19, 2025: 1.16, 2026: 1.15}
MIN_FEE, MAX_FEE = 1e4, 250e6  # outside this a number is a typo or vandalism, not a fee


def pages(season):
    return [f"List_of_English_football_transfers_summer_{season}",
            f"List_of_English_football_transfers_winter_{season}–{(season + 1) % 100:02d}"]


def fetch(page):
    """The page's wikitext, or None if it doesn't exist (the winter list appears in December or so)."""
    url = "https://en.wikipedia.org/w/index.php?" + urllib.parse.urlencode({"title": page, "action": "raw"})
    request = urllib.request.Request(url, headers={"User-Agent": "transfer-market/0.1"})
    context = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(request, context=context, timeout=60) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def clean(cell):
    cell = re.sub(r"<ref[^>]*/>", "", cell)
    cell = re.sub(r"<ref.*?</ref>", "", cell, flags=re.S)
    return re.sub(r"<!--.*?-->", "", cell, flags=re.S)


def linked(cell):
    links = re.findall(r"\[\[([^\]|]*)(?:\|([^\]]+))?\]\]", cell)
    return (links[-1][1] or links[-1][0]) if links else re.sub(r"\{\{[^}]*\}\}", "", cell).strip()


def player_name(cell):
    name = re.search(r"\{\{\s*sort\s*name\s*\|([^}|]*)\|([^}|]*)", cell, re.I)
    return f"{name[1].strip()} {name[2].strip()}".strip() if name else linked(cell)


def parse_fee(cell, season):
    """(kind, euros): kind is fee, free, loan or undisclosed; only "fee" has an amount."""
    text = cell.lower()
    if "loan" in text:
        return "loan", None
    if "free" in text:
        return "free", None
    amount = re.search(r"([£€])\s*([\d.,]*\d)\s*(m|million|k)?\b", text)
    if not amount:
        return "undisclosed", None
    euros = float(amount[2].replace(",", "")) * {"m": 1e6, "k": 1e3}.get((amount[3] or " ")[0], 1)
    euros *= GBP_EUR[season] if amount[1] == "£" else 1
    return ("fee", round(euros)) if MIN_FEE <= euros <= MAX_FEE else ("undisclosed", None)


def parse(text, season, page):
    rows = []
    for table in re.findall(r"\{\|.*?\n\|\}", clean(text), flags=re.S):
        if not re.search(r"^!.*\bfee\b", table, re.I | re.M):
            continue  # loans and releases are listed in tables without a fee column
        date = None
        for raw in re.split(r"\n\|-[^\n]*", table)[1:]:
            cells = []
            for line in raw.split("\n"):
                if line.startswith("|") and not line.startswith("|}"):
                    cells += line[1:].split("||")
                elif cells:
                    cells[-1] += line
            if not cells:
                continue
            # a date cell can span several rows; the rows under it start at the player
            found = re.search(r"(\d{1,2})\s+([A-Z][a-z]+)\s+(\d{4})", cells[0])
            sortable = re.search(r"\{\{dts\|(?:format=\w+\|)?(\d{4})\|(\d{1,2})\|(\d{1,2})", cells[0])
            if found or sortable:
                date = " ".join(found.groups()) if found else "-".join(sortable.groups())
                cells = cells[1:]
            if len(cells) < 4 or date is None:
                continue
            kind, fee = parse_fee(cells[3], season)
            rows.append((season, date, player_name(cells[0]), linked(cells[1]), linked(cells[2]), kind, fee, page))
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["date"] = pd.to_datetime(out.date, format="mixed", errors="coerce").dt.strftime("%Y-%m-%d")
    return out.dropna(subset=["date"]).astype({"fee_eur": float})


def load():
    return pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=COLUMNS)


def fees_for(players, season, until, transfers=None):
    """Latest disclosed fee per player_id for moves from 15 May before the season up to `until`.

    players: DataFrame with player_id and name. Matched on the full name with accents folded;
    a name shared by two players (on either side) is skipped rather than guessed.
    """
    moves = load() if transfers is None else transfers
    moves = moves[(moves.season == season) & (moves.date >= f"{season}-05-15") & (moves.date <= str(until)[:10])]
    moves = moves.assign(key=moves.player.map(fold)).sort_values("date").drop_duplicates("key", keep="last")
    names = players.drop_duplicates("player_id").assign(key=lambda p: p.name.map(fold))
    names = names[~names.key.duplicated(keep=False)]
    merged = names.merge(moves[moves.kind == "fee"], on="key")
    return merged.set_index("player_id").fee_eur.astype(float)


def main():
    seasons = range(FIRST_SEASON, LIVE_SEASON + 1) if "--all" in sys.argv else [LIVE_SEASON]
    table = load()
    for season in seasons:
        for page in pages(season):
            if season < LIVE_SEASON and "winter" in page:
                continue
            text = fetch(page)
            if text is None:
                print(f"{page}: no such page yet")
                continue
            rows = parse(text, season, page)
            old = table[table.page == page]
            if len(rows) < 0.5 * len(old) or rows.empty:  # blanked or restructured page: keep what we had
                print(f"{page}: only {len(rows)} rows parsed (had {len(old)}), keeping the old ones")
                continue
            kept = table[table.page != page]
            table = pd.concat([kept.astype(object), rows.astype(object)], ignore_index=True)
            print(f"{page}: {len(rows)} moves, {(rows.kind == 'fee').sum()} with a fee")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values(["season", "date", "player"]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
