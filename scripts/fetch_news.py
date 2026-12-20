"""Fetch Premier League headlines and link each one to the players and clubs it mentions.

Reads the public RSS feeds of BBC Sport, the Guardian and Sky Sports, keeps the last week of
stories, drops repeats of the same story across sources, and finds which current players and
clubs each headline and summary name. Writes site/data/news.json; the site shows the headline,
the publisher's own one-line summary, a link to the article, and each named player's forecast
from players.json (our numbers, not the article's).

Name matching errs on the side of missing a player rather than tagging the wrong one: full
names always count, a surname alone only if no other player shares it and it isn't an
ordinary word, and it must be capitalised in the text and not come straight after another
capitalised word (so pundit "Danny Murphy" doesn't tag Jacob Murphy).

Usage: python scripts/fetch_news.py   (run after export_site_data.py, which writes players.json)
"""
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PLAYERS = ROOT / "site" / "data" / "players.json"
OUT = ROOT / "site" / "data" / "news.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; transfer-fc-news/1.0; static football stats site)"}
DAYS = 7
MAX_ITEMS = 80

# (source name, feed url, keep only stories that name a current player or club)
FEEDS = [
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/football/premier-league/rss.xml", False),
    ("The Guardian", "https://www.theguardian.com/football/premierleague/rss", False),
    ("The Guardian", "https://www.theguardian.com/football/transfer-window/rss", True),  # all leagues, men's and women's
    ("Sky Sports", "https://www.skysports.com/rss/11095", False),
]

# what headlines call each club, besides its full name
CLUB_ALIASES = {
    "AFC Bournemouth": ["Bournemouth", "Cherries"], "Arsenal": ["Gunners"], "Aston Villa": ["Villa"],
    "Brentford": ["Bees"], "Brighton & Hove Albion": ["Brighton", "Seagulls"], "Chelsea": ["Blues"],
    "Coventry City": ["Coventry"], "Crystal Palace": ["Palace", "Eagles"], "Everton": ["Toffees"],
    "Fulham": ["Cottagers"], "Hull City": ["Hull", "Tigers"], "Ipswich Town": ["Ipswich", "Tractor Boys"],
    "Leeds United": ["Leeds"], "Liverpool": ["Reds"], "Manchester City": ["Man City"],
    "Manchester United": ["Man Utd", "Man United", "Red Devils"], "Newcastle United": ["Newcastle", "Magpies"],
    "Nottingham Forest": ["Forest", "Nott'm Forest"], "Sunderland": ["Black Cats"],
    "Tottenham Hotspur": ["Tottenham", "Spurs"], "West Ham United": ["West Ham", "Hammers"],
    "Wolverhampton Wanderers": ["Wolves"], "Burnley": ["Clarets"], "Leicester City": ["Leicester", "Foxes"],
    "Southampton": ["Saints"],
}
# nicknames that are also everyday words need a capital letter (handled below) and still
# collide too often; these are left out of matching entirely
RISKY_ALIASES = {"Blues", "Reds", "Eagles", "Saints", "Tigers", "Bees", "Villa", "Forest"}
# surnames or single names that are ordinary words or common first names
COMMON = {
    "will", "king", "young", "white", "hall", "may", "long", "little", "james", "gray", "grey", "brown",
    "green", "wood", "day", "cash", "pope", "ward", "bell", "rose", "hill", "march", "park", "page", "love",
    "hope", "best", "rich", "kevin", "allan", "alan", "mount", "dean", "carter", "stones", "walker", "frank",
    "gomes", "silva", "santos", "costa", "jesus", "junior", "neto", "pedro", "lewis", "smith", "jones",
}


def fold(text):
    """Strip accents (keeping case), so 'Ødegaard' matches 'Odegaard'."""
    text = text.replace("ø", "o").replace("Ø", "O").replace("æ", "ae").replace("ß", "ss").replace("ł", "l")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def plain(text):
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = re.sub(r"^\s*(FREE TO WATCH|WATCH|LISTEN|LIVE)\s*:\s*", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def shorten(text, limit=220):
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:-– ")
    return cut + "…"


def read_feed(source, url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    items = []
    for it in ET.fromstring(r.content).iter("item"):
        title, link = plain(it.findtext("title")), (it.findtext("link") or "").strip()
        try:
            published = parsedate_to_datetime(it.findtext("pubDate")).astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if title and link:
            items.append({"title": title, "link": link.split("?at_medium")[0], "source": source,
                          "published": published, "summary": shorten(plain(it.findtext("description")))})
    return items


def build_matchers(players):
    """For each current player: a full-name regex, plus their surname when it alone is safe.
    For each club: regexes for its name and nicknames."""
    tokens = {}
    for p in players:
        for t in fold(p["name"]).lower().split():
            tokens.setdefault(t, set()).add(p["id"])
    people = []
    for p in players:
        name = fold(p["name"])
        parts = name.split()
        surname = parts[-1]
        safe = len(surname) >= 4 and surname.lower() not in COMMON and tokens[surname.lower()] == {p["id"]}
        people.append((p["id"], re.compile(rf"\b{re.escape(name)}\b", re.I),
                       re.compile(rf"\b{re.escape(surname)}\b") if safe else None, set(parts)))
    clubs = []
    for club in sorted({p["club"] for p in players if p["club"]}):
        names = [club] + [a for a in CLUB_ALIASES.get(club, []) if a not in RISKY_ALIASES]
        clubs.append((club, [re.compile(rf"\b{re.escape(fold(n))}\b") for n in names]))
    return people, clubs


def mentions(text, full, surname, own):
    if full.search(text):
        return True
    if surname is None:
        return False
    for m in surname.finditer(text):  # case-sensitive: "Rice", not "rice"
        prev = re.search(r"([A-Za-z'’]+)\s*$", text[:m.start()])
        nxt = re.match(r"\s*([A-Za-z'’]+)", text[m.end():])
        if len(own) > 1 and prev and prev.group(1)[0].isupper() and prev.group(1) not in own \
                and not prev.group(1).endswith(("'s", "’s")):
            continue  # "Danny Murphy" isn't Jacob Murphy (misses "Late Rice header", which is fine)
        if len(own) == 1 and nxt and nxt.group(1)[0].isupper():
            continue  # "Gabriel Jesus" isn't the Gabriel known by one name
        return True
    return False


def words(title):
    return {w for w in re.findall(r"[a-z]{4,}", fold(title).lower())}


def main():
    data = json.loads(PLAYERS.read_text())
    season = max(data["seasons"])
    players = [p for p in data["players"] if p["season"] == season]
    people, clubs = build_matchers(players)

    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS)
    stories, failed = [], []
    for source, url, needs_match in FEEDS:
        try:
            items = read_feed(source, url)
        except (requests.RequestException, ET.ParseError) as e:
            failed.append(f"{source} ({e.__class__.__name__})")
            continue
        for s in items:
            if s["published"] < cutoff:
                continue
            text = fold(f"{s['title']}. {s['summary']}")
            s["players"] = [pid for pid, full, surname, own in people if mentions(text, full, surname, own)]
            s["clubs"] = [club for club, pats in clubs if any(p.search(text) for p in pats)]
            if needs_match and not (s["players"] or s["clubs"]):
                continue
            stories.append(s)

    # newest first; the same story from another source (most title words shared) is dropped
    stories.sort(key=lambda s: s["published"], reverse=True)
    kept, seen_links = [], set()
    for s in stories:
        if s["link"] in seen_links:
            continue
        w = words(s["title"])
        if any(len(w & k["_words"]) >= max(3, 0.5 * min(len(w), len(k["_words"]))) for k in kept):
            continue
        s["_words"] = w
        kept.append(s)
        seen_links.add(s["link"])
    kept = kept[:MAX_ITEMS]

    OUT.write_text(json.dumps({
        "updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "sources": sorted({src for src, _, _ in FEEDS}),
        "items": [{"title": s["title"], "link": s["link"], "source": s["source"],
                   "published": s["published"].isoformat(timespec="minutes"), "summary": s["summary"],
                   "players": s["players"], "clubs": s["clubs"]} for s in kept],
    }, ensure_ascii=False, indent=1) + "\n")
    tagged = sum(bool(s["players"]) for s in kept)
    print(f"wrote {len(kept)} stories ({tagged} naming a player) to {OUT.relative_to(ROOT)}"
          + (f"; feeds that failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
