// transfer fc: browse premier league player-seasons from data/players.json
// (built by scripts/export_site_data.py)

const state = { data: null, season: null, group: "all", sort: "value", query: "", list: [], current: null, comparing: null,
  news: null, currentById: new Map(), watchlist: new Set(), watchOnly: false, scout: Scouting.defaults() };

// lowercase and strip accents so "odegaard" finds "ødegaard" and "nunez" finds "núñez"
const fold = (s) => (s ?? "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")
  .replace(/ø/g, "o").replace(/æ/g, "ae").replace(/ß/g, "ss").replace(/ł/g, "l").replace(/đ/g, "d");
const $ = (id) => document.getElementById(id);

const UCL = ["—", "league phase", "playoff", "last 16", "quarter-final", "semi-final", "final"];
const LEAGUES = {
  GB1: "premier league", ES1: "la liga", L1: "bundesliga", IT1: "serie a", FR1: "ligue 1",
  NL1: "eredivisie", PO1: "liga portugal", BE1: "belgian pro league", SC1: "scottish prem",
  TR1: "süper lig", BRA1: "brasileirão", MLS1: "mls", DK1: "superliga", A1: "austrian bundesliga",
};

function money(v) {
  if (v == null) return "—";
  if (v >= 1e6) {
    const m = v / 1e6;
    return `€${m >= 10 ? Math.round(m) : m.toFixed(1).replace(/\.0$/, "")}m`;
  }
  return `€${Math.round(v / 1e3)}k`;
}

const GROUP_NAMES = { fwd: "forwards", mid: "midfielders", def: "defenders", gk: "goalkeepers" };
const rankLabel = (p) => (p.score_rank == null ? "—" : `${p.score_rank}/${p.group_size} ${GROUP_NAMES[p.group]}`);

const seasonLabel = (s) => `${String(s).slice(2)}/${String(s + 1).slice(2)}`;

// --- photos --------------------------------------------------------------
// freely licensed photos from wikimedia commons (scripts/player_photos.py); credits come
// from commons, so escape them before they go into the page
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
function avatar(p, prefix = "") {
  return p.photo
    ? `<img class="${prefix}photo" src="img/players/${p.id}.jpg" alt="" loading="lazy" decoding="async" data-initials="${p.initials}">`
    : `<span class="${prefix}initials">${p.initials}</span>`;
}
// a photo that fails to load falls back to the initials it replaced
document.addEventListener("error", (e) => {
  const img = e.target;
  if (!(img instanceof HTMLImageElement) || !img.dataset.initials) return;
  const span = document.createElement("span");
  span.className = img.className.replace("photo", "initials");
  span.textContent = img.dataset.initials;
  img.replaceWith(span);
}, true);
function creditHtml(c) {
  const license = c.license_url ? `<a href="${esc(c.license_url)}" target="_blank" rel="noopener">${esc(c.license)}</a>` : esc(c.license);
  return `<a href="${esc(c.page)}" target="_blank" rel="noopener">${esc(c.author)}</a>, ${license}`;
}
const photoCredit = (p) => (p.photo ? `<div class="credit">photo: ${creditHtml(p.photo)}, via wikimedia commons</div>` : "");

// --- theme -------------------------------------------------------------
function loadTheme() {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (e) {}
  const dark = saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) {}
}

// --- grid --------------------------------------------------------------
// tiles show the prediction; 22/23 has none (no earlier season to train on), so the
// actual value, which is the season-start value
const shownValue = (p) => p.predicted ?? p.values[2];
// forecast change from the season-start value (null without a prediction)
const change = (p) => (p.predicted != null && p.values[2] ? p.predicted / p.values[2] - 1 : null);
const FLAT = 0.03;  // changes smaller than this read as flat
const FEW_MINUTES = 270;  // under three full games: the forecast leans on very little this season
const lowConfidence = (p) => p.predicted != null && p.minutes < FEW_MINUTES;
const trend = (c) => (c == null ? "" : c > FLAT ? "up" : c < -FLAT ? "down" : "flat");
const arrow = (c) => (c > FLAT ? "↑" : c < -FLAT ? "↓" : "→");
const euroChange = (p) => (change(p) == null ? null : p.predicted - p.values[2]);
// risers/fallers show the euro move too, since that's what they're sorted by
const changeLabel = (p) => {
  const c = change(p);
  if (c == null) return "";
  const pct = `${Math.abs(Math.round(c * 100))}%`;
  return state.sort === "risers" || state.sort === "fallers"
    ? `${arrow(c)} ${money(Math.abs(euroChange(p)))} · ${pct}` : `${arrow(c)} ${pct}`;
};

// --- this gameweek: forecast moves since the previous gameweek (from forecast_history.py) --
const weekMove = (p) => (p.last_gw ? p.predicted - p.last_gw.predicted : null);
const ordinal = (n) => `${n}${[, "st", "nd", "rd"][(n % 100 >> 3 ^ 1) && n % 10] || "th"}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const signedMoney = (v) => (v == null ? "—" : `${v > 0 ? "↑" : v < 0 ? "↓" : "→"} ${money(Math.abs(v))}`);
// "gw 13" when the previous record is the gameweek before, "since gw 11" if the bot skipped one
const weekLabel = (p) => (p.last_gw.gameweek === state.data.live.gameweek - 1
  ? `gw ${state.data.live.gameweek}` : `since gw ${p.last_gw.gameweek}`);
// what the player did in that gameweek: a starting point for a post, not the model's reasons
function weekStory(p) {
  const w = p.last_gw;
  const involvement = [w.goals && plural(w.goals, "goal"), w.assists && plural(w.assists, "assist")].filter(Boolean);
  const parts = [!w.minutes ? "didn't play"
    : `${involvement.length ? involvement.join(", ") : "no goals or assists"} in ${w.minutes} min`];
  if (w.league_position && p.league_position && w.league_position !== p.league_position) {
    parts.push(`club ${p.league_position < w.league_position ? "up" : "down"} to ${ordinal(p.league_position)}`);
  }
  return `${weekLabel(p)}: ${parts.join(" · ")}`;
}

// --- outlook: breakout chance and what happened to similar players (forecast_model.py) ------
const chance = (v) => (v < 0.01 ? "under 1%" : v > 0.99 ? "over 99%" : `${Math.round(v * 100)}%`);
const BREAKOUT = "value up at least 50%, and by €5m or more, by 30 june";
// the backtest's record for the checkpoint closest to now, in the season nothing was tuned on
function breakoutRecord() {
  const report = state.data.forecast_evaluation, gw = state.data.live?.gameweek;
  const rows = (report?.breakout ?? []).filter((r) => r.season === report.test_season);
  return rows.sort((a, b) => Math.abs(a.checkpoint - gw) - Math.abs(b.checkpoint - gw))[0];
}
function breakoutNote() {
  const r = breakoutRecord();
  return `players 23 or under, worth up to €40m. breakout = ${BREAKOUT}.${r ? ` around gw ${r.checkpoint} of ${seasonLabel(state.data.forecast_evaluation.test_season)},
    ${Math.round(r.top20_hit_rate * 20)} of the model's top 20 did it, against ${Math.round(r.base_rate * 100)}% of all such players.` : ""}`;
}
function breakoutHtml(p) {
  if (p.breakout_chance == null) return "";
  const band = state.data.forecast_evaluation?.breakout_calibration?.find((b) => p.breakout_chance <= b.to);
  return `<div class="forecast-range"><div class="label">breakout chance</div><div>${chance(p.breakout_chance)}</div>
    <div class="note">${BREAKOUT}.${band ? ` in past seasons, ${Math.round(band.observed * 100)}% of forecasts given a ${Math.round(band.from * 100)}–${Math.round(band.to * 100)}% chance came true.` : ""}</div></div>`;
}
function precedentsHtml(p) {
  const s = p.precedents;
  if (!s) return "";
  const rows = s.closest.map((r) => `<tr><td>${esc(r.name)}<span class="muted"> ${r.age}</span></td><td>${LEAGUES[r.league] ?? r.league} ${seasonLabel(r.season)}</td>
    <td>${Math.round(r.minutes_share * 100)}%</td><td class="${trend(r.end / r.start - 1)}">${money(r.start)} → ${money(r.end)}</td></tr>`).join("");
  return `<section class="precedents"><div class="label">players like this, at this stage</div>
    <p>of the ${s.n} most similar since 2013/14, <span class="term">${s.rose}</span> ended the season worth at least 25% more and
      <span class="term">${s.fell}</span> at least 20% less.</p>
    <table><caption>the closest ${s.closest.length}</caption><thead><tr><th>player</th><th>season</th><th>minutes</th><th>that season</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">matched on position, age, value, its recent trend, share of minutes, goals and assists, and standing in the squad, across europe's five biggest leagues.
      context, not the forecast: on its own this is less accurate than the model.</p></section>`;
}

function visiblePlayers() {
  let rows = state.data.players.filter((p) => p.season === state.season);
  if (state.group !== "all") rows = rows.filter((p) => p.group === state.group);
  if (state.query) rows = rows.filter((p) => fold(`${p.name} ${p.club}`).includes(state.query));
  rows = rows.filter((p) => Scouting.matches(p, state.scout) && (!state.watchOnly || state.watchlist.has(p.id)));
  if (state.sort === "breakout") rows = rows.filter((p) => p.breakout_chance != null);
  const keys = {
    value: (p) => shownValue(p) ?? -1,
    // "all" compares positions by percentile; within one position the raw score works
    score: (p) => (state.group === "all" ? p.score_pct : p.score) ?? -1,
    // by euro change, so a €500k youngster's +600% doesn't top the list; players
    // without a forecast sink to the bottom of both
    risers: (p) => euroChange(p) ?? -Infinity,
    fallers: (p) => (euroChange(p) == null ? -Infinity : -euroChange(p)),
    weekly: (p) => weekMove(p) ?? -Infinity,
    breakout: (p) => p.breakout_chance ?? -1,
  };
  const key = keys[state.sort];
  return rows.sort((a, b) => key(b) - key(a));
}

// risers/fallers need forecasts; a season without any (22/23) greys them out
function updateSorts() {
  const hasForecasts = state.data.players.some((p) => p.season === state.season && p.predicted != null);
  $("sorts").querySelectorAll('[data-sort="risers"], [data-sort="fallers"]').forEach((b) => {
    b.disabled = !hasForecasts;
    b.title = hasForecasts ? "" : "no forecasts for this season";
  });
  if (!hasForecasts && (state.sort === "risers" || state.sort === "fallers")) {
    state.sort = "value";
    $("sorts").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.sort === "value"));
  }
}

// tiles fade up as they scroll into view, a few at a time, all the way down the page
// (everything simply shows if the browser can't watch scrolling or prefers less motion)
let revealer = null;
function watchReveal(tiles) {
  revealer?.disconnect();
  if (!("IntersectionObserver" in window) || reduceMotion()) return;
  revealer = new IntersectionObserver((entries) => {
    let i = 0;
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.style.setProperty("--delay", `${Math.min(i++, 8) * 45}ms`);
      e.target.classList.replace("pending", "shown");
      revealer.unobserve(e.target);
    }
  });
  tiles.forEach((t) => { t.classList.add("pending"); revealer.observe(t); });
}

// what the grid is showing, between the movers and the tiles
const SORT_NAMES = { value: "value", score: "performance score", risers: "biggest risers", fallers: "biggest fallers", weekly: "weekly forecast change", breakout: "breakout chance" };
function renderGridHead(count) {
  const what = state.query ? `results for “${$("search-input").value.trim()}”`
    : state.group === "all" ? "all players" : GROUP_NAMES[state.group];
  $("grid-head").innerHTML = `<span>${state.watchOnly ? "watchlist · " : ""}${esc(what)}</span><span class="muted">sorted by ${SORT_NAMES[state.sort]} · ${count}</span>`;
  $("grid-head").hidden = !count;
  $("breakout-note").hidden = state.sort !== "breakout" || !count;
  if (state.sort === "breakout") $("breakout-note").textContent = breakoutNote();
}

// after a new sort or filter, start at the top of the list (the old scroll spot is meaningless
// in a new order); only when the list's start is already scrolled past
function scrollToList() {
  const head = $("grid-head").hidden ? $("grid") : $("grid-head");
  const offset = $("top").offsetHeight + 8;
  const y = head.getBoundingClientRect().top + scrollY - offset;
  if (scrollY > y + 4) scrollTo({ top: y, behavior: reduceMotion() ? "auto" : "smooth" });
}

function renderGrid() {
  updateSorts();
  renderNews();
  renderMovers();
  const rows = visiblePlayers();
  const gw = state.data.live && state.season === state.data.live.season ? ` · after gw ${state.data.live.gameweek}` : "";
  $("count").textContent = `${rows.length} ${rows.length === 1 ? "player" : "players"}${gw}`;
  renderGridHead(rows.length);
  $("grid").innerHTML = rows.length ? "" : `<p class="empty">${state.watchOnly && !state.watchlist.size
    ? "your watchlist is empty. open a player and choose watch player."
    : "no players match these filters. try clearing a filter or your search."}</p>`;
  state.list = rows;  // panel arrows step through what's on screen
  rows.forEach((p, i) => {
    const tile = document.createElement("button");
    tile.className = "tile";
    tile.dataset.id = p.id;
    const c = change(p);
    if (c != null) tile.dataset.trend = trend(c);
    tile.innerHTML = `
      <span class="rank">${String(i + 1).padStart(2, "0")}</span>
      <span class="art">${avatar(p)}</span>
      <span class="value ${p.predicted == null ? "actual" : ""}">${state.sort === "score" ? rankLabel(p) : money(shownValue(p))}</span>
      <span class="name">${state.watchlist.has(p.id) ? '<span class="watched-mark" aria-label="watched">★ </span>' : ""}${esc(p.name)}</span>
      <span class="club">${p.club ?? ""}</span>
      ${c != null && state.sort !== "score" ? `<span class="change ${trend(c)}${lowConfidence(p) ? " faint" : ""}"
        ${lowConfidence(p) ? `title="limited playing time: few minutes"` : ""}>${state.sort === "weekly" ? signedMoney(weekMove(p)) : state.sort === "breakout" ? chance(p.breakout_chance) : changeLabel(p)}</span>` : ""}`;
    if (state.comparing === p) tile.classList.add("picked");
    tile.addEventListener("click", () => (state.comparing ? pickToCompare(p) : openPanel(p)));
    $("grid").appendChild(tile);
  });
  watchReveal($("grid").querySelectorAll(".tile"));
}

// --- scouting and saved players -----------------------------------------
function browserStorage() {
  try { return localStorage; } catch { return null; }
}
const SCOUT_FIELDS = { "scout-age": "maxAge", "scout-value": "maxValue", "scout-minutes": "minMinutes",
  "scout-club": "club", "scout-role": "role" };
function updateWatchButton() {
  $("watchlist-toggle").textContent = `watchlist · ${state.watchlist.size}`;
  $("watchlist-toggle").setAttribute("aria-pressed", String(state.watchOnly));
}
function initScouting() {
  state.watchlist = Scouting.readWatchlist(browserStorage());
  updateWatchButton();
  for (const [id, field] of Object.entries(SCOUT_FIELDS)) {
    if (field === "club" || field === "role") {
      const key = field === "club" ? "club" : "initials";
      [...new Set(state.data.players.map((p) => p[key]).filter(Boolean))].sort().forEach((value) => {
        const option = document.createElement("option");
        option.value = option.textContent = value;
        $(id).appendChild(option);
      });
    }
    $(id).addEventListener("change", () => { state.scout[field] = $(id).value; renderGrid(); });
  }
  $("watchlist-toggle").addEventListener("click", () => {
    state.watchOnly = !state.watchOnly; updateWatchButton(); renderGrid(); scrollToList();
  });
  $("scout-reset").addEventListener("click", () => {
    state.scout = Scouting.defaults(); state.group = "all"; state.query = ""; state.watchOnly = false;
    $("search-input").value = ""; $("search-clear").hidden = true;
    syncScouting(); updateWatchButton(); renderGrid();
  });
  $("scout-save").addEventListener("click", () => {
    try {
      browserStorage().setItem(Scouting.SEARCH_KEY, JSON.stringify({ filters: state.scout,
        query: $("search-input").value, group: state.group }));
      $("scout-load").hidden = false; flash($("scout-save"), "search saved");
    } catch { flash($("scout-save"), "browser storage unavailable"); }
  });
  $("scout-load").hidden = !Scouting.readSearch(browserStorage());
  $("scout-load").addEventListener("click", () => {
    const saved = Scouting.readSearch(browserStorage());
    if (!saved) { flash($("scout-load"), "no saved search"); return; }
    state.scout = saved.filters; state.group = saved.group; state.watchOnly = false;
    $("search-input").value = saved.query; $("search-clear").hidden = !saved.query;
    state.query = fold(saved.query.trim());
    syncScouting(); updateWatchButton(); renderGrid();
  });
  window.addEventListener("storage", (event) => {
    if (event.key === Scouting.WATCH_KEY || event.key === null) {
      state.watchlist = Scouting.readWatchlist(browserStorage()); updateWatchButton(); renderGrid();
      if (state.current && $("watch-player")) setWatchPlayerText(state.current);
    }
  });
}
function syncScouting() {
  for (const [id, field] of Object.entries(SCOUT_FIELDS)) {
    const value = state.scout[field];
    state.scout[field] = [...$(id).options].some((o) => o.value === value) ? value : "";
    $(id).value = state.scout[field];
  }
  $("positions").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.group === state.group));
}
function setWatchPlayerText(p) {
  const watched = state.watchlist.has(p.id);
  $("watch-player").textContent = watched ? "★ watching" : "☆ watch player";
  $("watch-player").setAttribute("aria-pressed", String(watched));
}
function toggleWatchPlayer(p) {
  state.watchlist.has(p.id) ? state.watchlist.delete(p.id) : state.watchlist.add(p.id);
  setWatchPlayerText(p); updateWatchButton(); renderGrid(); updateSteps();
  try { browserStorage().setItem(Scouting.WATCH_KEY, JSON.stringify([...state.watchlist])); }
  catch { flash($("watch-player"), "saved for this visit only"); }
}
function renderDataStatus() {
  const live = state.data.live;
  if (!live) { $("data-status").textContent = "historical season data"; return; }
  const age = Math.max(0, Math.floor((Date.now() - Date.parse(live.built_at)) / 86400000));
  const date = new Date(live.built_at).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  $("data-status").textContent = `stats through gw ${live.gameweek} · updated ${date}${age >= 10 ? ` · ${age} days old` : ""}`;
  $("data-status").classList.toggle("caution", age >= 10);
}

// --- news ----------------------------------------------------------------
// headlines from bbc sport, the guardian and sky sports (scripts/fetch_news.py), each tagged
// with the players it names. the figures beside them are this site's forecasts, not the article's
const NEWS_STRIP = 3;
function ago(iso) {
  const mins = Math.max(0, (Date.now() - Date.parse(iso)) / 60000);
  if (mins < 60) return `${Math.max(1, Math.round(mins))} min ago`;
  if (mins < 60 * 24) return `${Math.round(mins / 60)}h ago`;
  const days = Math.round(mins / 1440);
  return days === 1 ? "yesterday" : `${days} days ago`;
}
function dayLabel(iso) {
  const d = new Date(iso), today = new Date();
  const days = Math.round((new Date(today.toDateString()) - new Date(d.toDateString())) / 864e5);
  if (days === 0) return "today";
  if (days === 1) return "yesterday";
  return d.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
}
const newsPlayers = (item) => item.players.map((id) => state.currentById.get(id)).filter(Boolean);
function newsChip(p) {
  const move = weekMove(p);
  const delta = move != null
    ? `<span class="${move > 0 ? "up" : "down"}">${signedMoney(move)} since gw ${p.last_gw.gameweek}</span>`
    : change(p) != null ? `<span>${changeLabel(p)}</span>` : "";
  return `<button class="chip" data-id="${p.id}"><span class="chip-name">${p.name}</span>
    <span class="muted">${money(p.predicted ?? p.values[2])}</span>${delta}</button>`;
}
function clubChip(club) {
  const pos = state.currentById.size && [...state.currentById.values()].find((p) => p.club === club)?.league_position;
  return `<button class="chip" data-club="${esc(club)}"><span class="chip-name">${esc(club)}</span>
    ${pos ? `<span class="muted">${ordinal(pos)} in the league</span>` : ""}</button>`;
}
function storyHtml(item, compact) {
  const players = newsPlayers(item).slice(0, compact ? 2 : 4);
  const chips = players.length ? players.map(newsChip) : item.clubs.slice(0, 2).map(clubChip);
  return `<article class="story">
    <div class="story-meta">${esc(item.source)} · ${ago(item.published)}</div>
    <a class="story-title" href="${esc(item.link)}" target="_blank" rel="noopener">${esc(item.title)}<span class="ext" aria-hidden="true">&nbsp;↗</span></a>
    ${item.summary ? `<p class="story-sum">${esc(item.summary)}</p>` : ""}
    ${chips.length ? `<div class="story-tags"><span class="story-label">${players.length ? "our forecast" : "club"}</span>${chips.join("")}</div>` : ""}
  </article>`;
}
function bindStories(root) {
  root.querySelectorAll(".chip[data-id]").forEach((b) => b.addEventListener("click", () => {
    const p = state.currentById.get(Number(b.dataset.id));
    if (state.comparing) pickToCompare(p); else openPanel(p);
  }));
  root.querySelectorAll(".chip[data-club]").forEach((b) => b.addEventListener("click", () => {
    if ($("panel").classList.contains("open")) closePanel();
    setQuery(b.dataset.club);
  }));
}
const latestSeason = () => state.data.seasons[state.data.seasons.length - 1];
function renderNews() {
  const el = $("news"), items = state.news?.items ?? [];
  if (!items.length || state.query || state.season !== latestSeason()) { el.hidden = true; return; }
  // lead with stories that name players: those are the ones the forecasts speak to
  const named = items.filter((i) => newsPlayers(i).length);
  const top = [...named, ...items.filter((i) => !named.includes(i))].slice(0, NEWS_STRIP);
  el.innerHTML = `
    <div class="movers-head"><span>in the news</span>
      <button class="news-all" id="news-all">all ${items.length} stories →</button></div>
    <div class="news-list">${top.map((i) => storyHtml(i, true)).join("")}</div>`;
  el.hidden = false;
  bindStories(el);
  $("news-all").addEventListener("click", openNews);
}
function openNews() {
  const days = new Map();
  for (const item of state.news.items) {
    const day = dayLabel(item.published);
    if (!days.has(day)) days.set(day, []);
    days.get(day).push(item);
  }
  const sources = state.news.sources.map((s) => s.replace(/^The /, "the ")).join(", ").replace(/, ([^,]*)$/, " and $1");
  $("panel-body").innerHTML = `
    <div class="sub">news · updated ${ago(state.news.updated)}</div>
    <h2>in the news</h2>
    <p class="note news-note">premier league headlines from ${esc(sources)}, linked to the full articles.
      under each story: the players it names and this site's forecast for them (not the article's),
      so you can see where their value is heading. tap a player to open them.</p>
    ${[...days].map(([day, list]) => `<section class="news-day"><div class="label">${day}</div>
      ${list.map((i) => storyHtml(i, false)).join("")}</section>`).join("")}`;
  bindStories($("panel-body"));
  state.current = null;
  setHash("news");
  updateSteps();
  showPanel();
}

const MOVERS = 5;  // per side; phones show the first 3
function renderMovers() {
  const live = state.data.live;
  const rows = state.data.players.filter((p) => p.season === state.season && weekMove(p) != null
    && (state.group === "all" || p.group === state.group));
  if (!live || state.query || !rows.length) { $("movers").hidden = true; return; }
  rows.sort((a, b) => weekMove(b) - weekMove(a));
  const up = rows.slice(0, MOVERS).filter((p) => weekMove(p) > 0);
  const down = rows.slice(-MOVERS).reverse().filter((p) => weekMove(p) < 0);
  const item = (p) => `<li><button class="mover" data-id="${p.id}" ${lowConfidence(p) ? `title="low confidence: few minutes"` : ""}>
      <span class="mover-name">${p.name}</span>
      <span class="mover-move ${weekMove(p) > 0 ? "up" : "down"}${lowConfidence(p) ? " faint" : ""}">${signedMoney(weekMove(p))}
        <span class="muted">· ${money(p.predicted)}</span></span>
      <span class="mover-story">${weekStory(p)}</span>
    </button></li>`;
  const from = rows[0].last_gw.gameweek;
  $("movers").innerHTML = `
    <div class="movers-head"><span>biggest forecast moves after gw ${live.gameweek}</span>
      <span class="muted">change since gw ${from}${state.group === "all" ? "" : ` · ${GROUP_NAMES[state.group]}`}</span></div>
    <div class="movers-cols">
      <div><div class="label">up</div><ol>${up.map(item).join("")}</ol></div>
      <div><div class="label">down</div><ol>${down.map(item).join("")}</ol></div>
    </div>`;
  const byId = new Map(rows.map((p) => [String(p.id), p]));
  $("movers").querySelectorAll(".mover").forEach((b) => b.addEventListener("click", () => {
    const p = byId.get(b.dataset.id);
    state.comparing ? pickToCompare(p) : openPanel(p);
  }));
  $("movers").hidden = false;
}

function renderSeasons() {
  $("seasons").innerHTML = "";
  if (state.data.seasons.length < 2) {  // only the current season: a plain label, no toggle
    $("seasons").innerHTML = `<span class="season-label">${seasonLabel(state.data.seasons[0])}</span>`;
    return;
  }
  state.data.seasons.forEach((s) => {
    const b = document.createElement("button");
    b.textContent = seasonLabel(s);
    b.classList.toggle("on", s === state.season);
    b.addEventListener("click", () => { state.season = s; renderSeasons(); renderGrid(); });
    $("seasons").appendChild(b);
  });
}

function bindToggleGroup(containerId, attr, key) {
  $(containerId).querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      state[key] = b.dataset[attr];
      $(containerId).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      renderGrid();
      scrollToList();
    });
  });
}

// --- detail panel ------------------------------------------------------
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const shortDate = (iso) => `${+iso.slice(8)} ${MONTHS[+iso.slice(5, 7) - 1]}`;

function trendSvg(p) {
  // big labelled dots: june 30 snapshots the model uses (3y ago, 2y ago, season start, season end);
  // small dots: every transfermarkt valuation in between, placed on a real time axis
  const years = [p.season - 2, p.season - 1, p.season, p.season + 1];
  const day = (iso) => Date.parse(iso) / 864e5;
  const t0 = day(`${years[0]}-06-30`), t1 = day(`${years[3]}-06-30`);
  const snaps = p.values.map((v, i) => ({ v, t: day(`${years[i]}-06-30`), label: `jun ${String(years[i]).slice(2)}` }));
  const known = snaps.filter((d) => d.v != null);
  // forecast: dashed line from the season-start value to the predicted season-end value
  const forecast = p.predicted != null && p.values[2] != null ? { v: p.predicted, t: snaps[3].t } : null;
  if (known.length + (forecast ? 1 : 0) < 2) return `<div class="note">not enough history</div>`;
  const updates = (state.data.valuations?.[p.id] ?? [])
    .map(([date, v]) => ({ v, t: day(date), date }))
    .filter((d) => d.t > Math.max(t0, known[0].t) && d.t < t1);
  const all = [...known, ...updates].sort((a, b) => a.t - b.t);
  const scale = forecast ? [...all, forecast] : all;
  const max = Math.max(...scale.map((d) => d.v)), min = Math.min(...scale.map((d) => d.v));
  const x = (t) => 30 + ((t - t0) / (t1 - t0)) * 318;
  const y = (v) => 90 - (max === min ? 40 : ((v - min) / (max - min)) * 70);
  const line = all.map((d) => `${x(d.t)},${y(d.v)}`).join(" ");
  // with an actual season-end value at the same spot, the higher of the two labels goes
  // above its dot and the lower one below, so they never overlap
  const endSnap = snaps[3].v != null ? snaps[3] : null;
  const forecastLabelY = !forecast ? 0 : !endSnap ? y(forecast.v) + 3.5
    : forecast.v > endSnap.v ? y(forecast.v) - 8 : y(forecast.v) + 14;
  return `<svg viewBox="0 0 380 120" preserveAspectRatio="none">
    <rect class="season" x="${x(snaps[2].t)}" y="0" width="${x(snaps[3].t) - x(snaps[2].t)}" height="100"/>
    <polyline class="line" points="${line}"/>
    ${updates.map((d) => `<circle class="dot small" cx="${x(d.t)}" cy="${y(d.v)}" r="1.8"><title>${shortDate(d.date)} ${d.date.slice(0, 4)} · ${money(d.v)}</title></circle>`).join("")}
    ${known.map((d) => `<circle class="dot" cx="${x(d.t)}" cy="${y(d.v)}" r="3"/>
      <text x="${x(d.t)}" y="${d === endSnap && forecast && forecast.v > d.v ? y(d.v) + 16 : y(d.v) - 10}" text-anchor="middle">${money(d.v)}</text>`).join("")}
    ${forecast ? `<line class="forecast" x1="${x(snaps[2].t)}" y1="${y(p.values[2])}" x2="${x(forecast.t)}" y2="${y(forecast.v)}"/>
      <circle class="dot forecast-dot" cx="${x(forecast.t)}" cy="${y(forecast.v)}" r="3"><title>forecast ${money(forecast.v)}</title></circle>
      <text class="forecast-label" x="${x(forecast.t) - 7}" y="${forecastLabelY}" text-anchor="end">${money(forecast.v)}</text>` : ""}
    ${snaps.map((d) => `<text x="${x(d.t)}" y="116" text-anchor="middle">${d.label}</text>`).join("")}
  </svg>
  ${forecast ? `<div class="legend"><span class="key solid"></span>transfermarkt <span class="key dashed"></span>forecast</div>` : ""}`;
}

// the season's own valuation updates, spelled out under the chart
// the season in progress (from the fantasy premier league feed), if this is it
const liveSeason = (p) => state.data.live && p.season === state.data.live.season;

function seasonUpdates(p) {
  if (liveSeason(p)) return `<div class="note">no valuations yet this season (source paused in june 2026)</div>`;
  const from = `${p.season}-06-30`, to = `${p.season + 1}-06-30`;
  const rows = (state.data.valuations?.[p.id] ?? []).filter(([date]) => date > from && date <= to);
  return rows.length
    ? `<div class="note">valuations during ${seasonLabel(p.season)}: ${rows.map(([d, v]) => `${shortDate(d)} ${money(v)}`).join(" · ")}</div>`
    : `<div class="note">no valuation updates during ${seasonLabel(p.season)}</div>`;
}

function predictionNote(p) {
  if (p.predicted == null) {
    return p.values[2] == null ? "estimate unavailable: no season-start valuation" : "no earlier season to learn from";
  }
  const change = Math.round((p.predicted / p.values[2] - 1) * 100);
  const years = p.trained_on.split("-").map((y) => String(y).slice(2)).join("–");
  const basis = liveSeason(p) ? `forecast after gw ${state.data.live.gameweek}` : `learned from ${years}`;
  return `${change >= 0 ? "+" : "−"}${Math.abs(change)}% from start · ${basis}`;
}

// actual = market value at season start: the latest valuation on/before 30 jun before
// the season (the model's starting point, so no "% off" accuracy is shown against it)
function actualNote(p) {
  const cutoff = `${p.season}-06-30`;
  const last = (state.data.valuations?.[p.id] ?? []).filter(([date]) => date <= cutoff).at(-1);
  return last ? `season start · valued ${shortDate(last[0])} ${last[0].slice(2, 4)}` : "season start";
}

// the performance score worked out step by step with this player's numbers
// (weights come from the exporter via players.json, so this always matches the real score)
const STAT_NAMES = { goals: "goals", assists: "assists", clean_sheets: "clean sheets", yellows: "yellow cards", reds: "red cards" };
// in-between steps use 3 decimals so the shown arithmetic adds up when checked by hand
const signed = (n, digits = 3) => (Math.abs(n) < 5e-4 ? "0" : `${n < 0 ? "−" : "+"}${Math.abs(n).toFixed(digits)}`);
const plain3 = (n) => (Math.abs(n) < 5e-4 ? "0" : n.toFixed(3));

function scoreParts(p) {
  const f = state.data.score_formula;
  const weights = { ...f.weights[p.group], ...f.cards };
  const rows = Object.entries(weights).map(([stat, w]) => {
    const per90 = (p[stat] / p.minutes) * 90;
    return { stat, total: p[stat], per90, w, points: w * per90 };
  });
  const raw = rows.reduce((sum, r) => sum + r.points, 0);
  const share = p.minutes / (p.minutes + f.reliability_minutes);
  return { f, rows, raw, share, score: raw * share };
}

// "=" when the shown (rounded) numbers multiply to the shown score, "≈" in the few cases
// where rounding the steps nudges the hand-check by 0.01
const fmt2 = (n) => (Math.abs(n) < 0.005 ? "0.00" : n.toFixed(2));  // no "−0.00"
const round3 = (n) => (Math.abs(n) < 5e-4 ? 0 : +n.toFixed(3));
const shareText = (share) => String(+share.toPrecision(3));  // 0.444, or 0.00332 for a few minutes
function productSymbol(shownRaw, share, score) {
  return fmt2(shownRaw * +shareText(share)) === fmt2(score) ? "=" : "≈";
}

function scoreBreakdown(p) {
  // ends on the stored score (rounded once, in the exporter) so it always matches the big number
  const { f, rows, share } = scoreParts(p);
  // the total shown is the sum of the rows as shown, so the table always adds up by hand
  const raw = rows.reduce((sum, r) => sum + round3(r.points), 0);
  const soFar = liveSeason(p) ? " so far" : "";
  const formula = rows.map((r) => `${r.w < 0 ? "−" : "+"} ${Math.abs(r.w)}×${STAT_NAMES[r.stat]}`).join(" ").replace(/^\+ /, "");
  return `
    <p>${GROUP_NAMES[p.group]} score each stat per 90 minutes, then scale by playing time so a few good games can't top the table.
      premier league only${soFar}.</p>
    <p class="formula">score = (${formula}) per 90 × minutes ÷ (minutes + ${f.reliability_minutes})</p>
    <div class="calc-table">
      <span class="h">stat</span><span class="h num">total</span><span class="h num">per 90</span><span class="h num">× pts</span><span class="h num">=</span>
      ${rows.map((r) => `<span>${STAT_NAMES[r.stat]}</span><span class="num">${r.total}</span><span class="num">${plain3(r.per90)}</span>
        <span class="num">${r.w > 0 ? "+" : "−"}${Math.abs(r.w)}</span><span class="num">${signed(r.points)}</span>`).join("")}
      <span class="sum">per-90 total</span><span class="sum"></span><span class="sum"></span><span class="sum"></span><span class="num sum">${signed(raw)}</span>
    </div>
    <p>playing time: ${p.minutes} ÷ (${p.minutes} + ${f.reliability_minutes}) = <strong>${shareText(share)}</strong>
      <span class="muted">— the more minutes, the closer to 1</span></p>
    <p>score: ${signed(raw)} × ${shareText(share)} ${productSymbol(raw, share, p.score)} <strong>${fmt2(p.score)}</strong></p>
    ${f.weights[p.group].clean_sheets ? `<p class="muted">clean sheet = played ${f.clean_sheet_min_minutes}+ minutes and the team conceded none.</p>` : ""}`;
}

function factorsHtml(p) {
  const overall = `<div class="note"><button class="why" id="factors-record">how accurate is this? →</button></div>`;
  if (!p.factors.length) return `<div class="note">no prediction for this player-season.</div>${overall}`;

  // this player's reasons: each bar grows left (held back) or right (pushed up) from the centre
  const max = Math.max(0.0001, ...p.factors.map((f) => Math.abs(f.effect)));
  const rows = p.factors.map((f) => {
    const width = (Math.abs(f.effect) / max) * 50;
    const side = f.effect > 0 ? `left:50%` : `right:50%`;
    const pct = `${f.effect > 0 ? "+" : "−"}${Math.round(Math.abs(f.effect) * 100)}%`;
    return `<span>${f.name}</span><span class="fbar signed"><i style="${side};width:${width}%"></i></span><span class="pct">${pct}</span>`;
  }).join("");
  return `<div class="stats factors">${rows}</div><p class="note">compared with a typical premier league player at this stage. effects multiply, so the percentages don't add up.</p>${overall}`;
}

function reliabilityHtml(p) {
  const r = p.forecast_range;
  if (!r) return p.predicted == null ? "" : `<div class="note">no tested forecast range at this stage.</div>`;
  // ranges were too narrow for the cheapest players in the test season: say so where it applies
  const report = state.data.forecast_evaluation;
  const cheap = p.values[2] < 5e6 && report.coverage_by_group.find((c) => c.season === report.test_season && c.group === "start_under_5m");
  return `<div class="forecast-range"><div class="label">likely range</div>
    <div>${money(r.low)}–${money(r.high)}</div>
    <div class="note">built to contain the real value ${Math.round(r.target_coverage * 100)}% of the time. in ${seasonLabel(report.test_season)},
    around gw ${r.checkpoint}, it did for ${Math.round(r.test_coverage * 100)}% of ${r.test_n} players.</div>
    ${cheap ? `<div class="note caution">less reliable here: for players starting under €5m it held only ${Math.round(cheap.coverage * 100)}% of the time that season.</div>` : ""}</div>`;
}
function forecastHistoryHtml(p) {
  const rows = p.forecast_history ?? [];
  if (rows.length < 2) return "";
  return `<section><details class="forecast-history"><summary>forecast history · ${rows.length} updates</summary>
    <p class="note">estimates recorded after each gameweek, not published market valuations.</p>
    <table><thead><tr><th>gameweek</th><th>forecast</th><th>change</th></tr></thead><tbody>${rows.map((r, i) => {
      const prior = rows[i - 1];
      const change = !prior ? "—" : r.model_version !== prior.model_version ? "model updated" : signedMoney(r.value - prior.value);
      return `<tr><td>${r.gameweek}</td><td>${money(r.value)}</td><td>${change}</td></tr>`;
    }).join("")}</tbody></table></details></section>`;
}

function openPanel(p) {
  const prev = p.prev.minutes == null
    ? "no data"
    : `${p.prev.minutes} min · ${p.prev.goals}g ${p.prev.assists}a · ${LEAGUES[p.prev.league] ?? p.prev.league ?? ""}`;
  const stale = p.value_end_age_days > 180 ? `<div class="note">season-end value is ${p.value_end_age_days} days old — excluded from training</div>` : "";
  const stats = [
    ["age", p.age], ["apps", p.apps], ["minutes", p.minutes], ["goals", p.goals], ["assists", p.assists],
    ...(p.group === "def" || p.group === "gk" ? [["clean sheets", p.clean_sheets]] : []),
    ["cards", `${p.yellows}y ${p.reds}r`], [liveSeason(p) ? "club position so far" : "club finish", p.league_position ?? "—"],
    ["champions league", UCL[p.ucl_stage]], ["promoted club", p.promoted ? "yes" : "no"],
    ...(p.other_league_minutes ? [["other league min", p.other_league_minutes]] : []),
    ["last season", prev],
    ...(p.fee ? [["reported fee", money(p.fee)]] : []),
  ];
  $("panel-body").innerHTML = `
    <div class="sub">${seasonLabel(p.season)} · ${p.initials} · ${p.club ?? ""}</div>
    <div class="who">${p.photo ? avatar(p, "panel-") : ""}<h2>${p.name}</h2></div>
    ${photoCredit(p)}
    <div class="player-actions"><button class="compare-btn" id="compare-btn">compare with… →</button>
      <button class="compare-btn" id="watch-player" aria-pressed="false">☆ watch player</button></div>
    <section class="vs">
      <div><div class="label">predicted${p.explanation ? ` <button class="why" id="why" aria-expanded="false">why ↓</button>` : ""}</div>
        <div class="big ${p.predicted == null ? "pending" : ""}" ${p.predicted != null ? `data-value="${p.predicted}"` : ""}>${money(p.predicted)}</div>
        <div class="note">${predictionNote(p)}</div>
        ${weekMove(p) != null ? `<div class="note week">${signedMoney(weekMove(p))} since gw ${p.last_gw.gameweek} · ${weekStory(p).split(": ")[1]}</div>` : ""}
        ${lowConfidence(p) ? `<div class="note caution">limited playing time: ${p.minutes} minutes${liveSeason(p) ? " so far" : ""}</div>` : ""}
        ${p.prev.minutes == null ? '<div class="note caution">previous-season stats unavailable</div>' : ""}</div>
      <div><div class="label">season-start value</div><div class="big" ${p.values[2] != null ? `data-value="${p.values[2]}"` : ""}>${money(p.values[2])}</div>
        <div class="note">${actualNote(p)}</div>${stale}</div>
    </section>
    ${reliabilityHtml(p)}
    ${breakoutHtml(p)}
    ${p.latest_valuation ? `<div class="latest-valuation"><span class="label">latest recorded valuation</span>
      <span>${money(p.latest_valuation.value)} · ${shortDate(p.latest_valuation.date)} ${p.latest_valuation.date.slice(0, 4)}</span></div>` : ""}
    ${p.explanation ? `<div class="explain" id="explain" hidden>${p.why_ai
      ? `<p>${p.why_ai}</p><p class="details"><span class="tag">details</span> ${p.explanation}</p>`
      : `<p>${p.explanation}</p>`}</div>` : ""}
    <section>
      <div class="label">performance score${p.score != null && state.data.score_formula ? ` <button class="why" id="how" aria-expanded="false">how ↓</button>` : ""}</div>
      <div class="vs"><div class="big">${p.score ?? "—"}</div><div class="big">${p.score_rank ?? "—"}<span class="sub">/${p.group_size}</span></div></div>
      <div class="note">rank among ${p.group_size} ${GROUP_NAMES[p.group]} in ${seasonLabel(p.season)}</div>
      ${p.score != null && state.data.score_formula ? `<div class="explain calc" id="calc" hidden>${scoreBreakdown(p)}</div>` : ""}
    </section>
    <section class="trend"><div class="label">value trend</div>${trendSvg(p)}${seasonUpdates(p)}</section>
    ${forecastHistoryHtml(p)}
    ${precedentsHtml(p)}
    <section><div class="label">season</div>
      <div class="stats">${stats.map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("")}</div>
    </section>
    <section><div class="label">factors</div>${factorsHtml(p)}</section>`;
  const how = $("how");
  if (how) {
    how.addEventListener("click", () => {
      const open = $("calc").hidden;
      $("calc").hidden = !open;
      how.setAttribute("aria-expanded", String(open));
      how.textContent = open ? "how ↑" : "how ↓";
    });
  }
  const why = $("why");
  if (why) {
    // the predicted value (and its "why" button) toggles the explanation
    const toggle = () => {
      const open = $("explain").hidden;
      $("explain").hidden = !open;
      why.setAttribute("aria-expanded", String(open));
      why.textContent = open ? "why ↑" : "why ↓";
    };
    const value = why.closest(".label").parentElement.querySelector(".big");
    why.addEventListener("click", toggle);
    value.addEventListener("click", toggle);
    value.classList.add("clickable");
  }
  $("factors-record").addEventListener("click", openAccuracy);
  $("compare-btn").addEventListener("click", () => startCompare(p));
  setWatchPlayerText(p);
  $("watch-player").addEventListener("click", () => toggleWatchPlayer(p));
  $("panel-body").querySelectorAll(".vs .big[data-value]").forEach(countUp);
  state.current = p;
  setHash(playerHash(p));
  updateSteps();
  showPanel();
}

function showPanel(wide = false) {
  $("panel").classList.toggle("wide", wide);
  const wasOpen = $("panel").classList.contains("open");
  $("panel").classList.add("open");
  $("panel").setAttribute("aria-hidden", "false");
  document.documentElement.classList.add("locked");  // scrolling the panel never moves the grid behind
  $("scrim").hidden = false;
  if (!wasOpen) $("panel-close").focus();
  $("panel").scrollTop = 0;
}

// previous/next player in the grid's current order (also ← → keys)
function updateSteps() {
  const i = state.current ? state.list.indexOf(state.current) : -1;
  $("panel-prev").disabled = i <= 0;
  $("panel-next").disabled = i < 0 || i >= state.list.length - 1;
}

function step(dir) {
  const i = state.list.indexOf(state.current);
  if (i < 0) return;
  const next = state.list[i + dir];
  if (next) openPanel(next);
}

// money values count up from zero when the panel opens (skipped for reduced motion)
const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function countUp(el) {
  const target = Number(el.dataset.value);
  if (!target || reduceMotion()) return;
  const start = performance.now(), duration = 520;
  const frame = (now) => {
    const t = Math.min((now - start) / duration, 1);
    el.textContent = money(target * (1 - Math.pow(1 - t, 3)));  // ease-out
    if (t < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}


// --- compare two players side by side --------------------------------------
// pick mode: the first player is held while you choose the second from the grid
function startCompare(p) {
  state.comparing = p;
  $("pick-name").textContent = p.name;
  $("pick-bar").hidden = false;
  closePanel();
  renderGrid();
  $("search-input").focus();
}
function cancelCompare() {
  state.comparing = null;
  $("pick-bar").hidden = true;
  renderGrid();
}
function pickToCompare(p) {
  if (p === state.comparing) return;
  const first = state.comparing;
  state.comparing = null;
  $("pick-bar").hidden = true;
  setQuery("");
  renderGrid();
  openCompare(first, p);
}

const per90 = (p) => (p.minutes ? ((p.goals + p.assists) / p.minutes) * 90 : null);
// each row: label, value getter, how to show it, which way is better (1 higher, -1 lower, 0 neither)
const COMPARE_ROWS = [
  ["predicted", (p) => p.predicted, money, 1],
  ["season-start value", (p) => p.values[2], money, 1],
  ["forecast change", change, (c) => (c == null ? "—" : `${arrow(c)} ${Math.abs(Math.round(c * 100))}%`), 1],
  ["since last gameweek", weekMove, signedMoney, 1],
  ["score in position", (p) => p.score_pct, (v) => (v == null ? "—" : `top ${Math.max(1, 100 - v)}%`), 1],
  ["age", (p) => p.age, (v) => (v == null ? "—" : Math.floor(v)), 0],
  ["apps", (p) => p.apps, (v) => v, 1],
  ["minutes", (p) => p.minutes, (v) => v, 1],
  ["goals", (p) => p.goals, (v) => v, 1],
  ["assists", (p) => p.assists, (v) => v, 1],
  ["goals + assists per 90", per90, (v) => (v == null ? "—" : v.toFixed(2)), 1],
  ["clean sheets", (p) => p.clean_sheets, (v) => v, 1],
  ["cards", (p) => p.yellows + 2 * p.reds, (v, p) => `${p.yellows}y ${p.reds}r`, -1],
  ["club position", (p) => p.league_position, (v) => v ?? "—", -1],
];

function compareRow([label, get, show, better], a, b) {
  const va = get(a), vb = get(b);
  let win = "";
  if (better && va != null && vb != null && va !== vb) win = (va > vb) === (better > 0) ? "a" : "b";
  // a split bar for amounts both players can have (not for change, age or positions)
  const bar = better === 1 && va >= 0 && vb >= 0 && va + vb > 0 && label !== "forecast change" && label !== "since last gameweek"
    ? `<span class="split"><i style="width:${(va / (va + vb)) * 100}%"></i></span>` : `<span class="split none"></span>`;
  return `<div class="cmp-row">
    <span class="cmp-v ${win === "a" ? "win" : ""}">${show(va, a)}</span>
    <span class="cmp-mid"><span class="cmp-label">${label}</span>${bar}</span>
    <span class="cmp-v right ${win === "b" ? "win" : ""}">${show(vb, b)}</span>
  </div>`;
}

function topReasons(p) {
  if (!p.factors.length) return `<p class="note">no forecast</p>`;
  return p.factors.slice(0, 3).map((f) =>
    `<p class="reason"><span class="${f.effect > 0 ? "up" : "down"}">${f.effect > 0 ? "+" : "−"}${Math.round(Math.abs(f.effect) * 100)}%</span> ${f.name}</p>`).join("");
}


// newest transfermarkt valuation in the data: labels say how old the solid lines are
function latestValuation() {
  let latest = "";
  for (const rows of Object.values(state.data.valuations ?? {})) {
    const last = rows.at(-1)?.[0];
    if (last > latest) latest = last;
  }
  return latest ? `${MONTHS[+latest.slice(5, 7) - 1]} ${latest.slice(0, 4)}` : "";
}
const forecastDate = (season) => `30 jun ${season + 1}`;

// both players' values on one time axis, from 30 jun two years before the season to the
// forecast at its end. null when either player has too little history to draw
function compareSeries(a, b) {
  const day = (iso) => Date.parse(iso) / 864e5;
  const t0 = day(`${a.season - 2}-06-30`), t1 = day(`${a.season + 1}-06-30`), seasonStart = day(`${a.season}-06-30`);
  const series = [a, b].map((p) => {
    const snaps = p.values.slice(0, 3).map((v, i) => ({ v, t: day(`${p.season - 2 + i}-06-30`) })).filter((d) => d.v != null);
    const updates = (state.data.valuations?.[p.id] ?? [])
      .map(([date, v]) => ({ v, t: day(date), date }))
      .filter((d) => d.t > t0 && d.t < seasonStart);
    const points = [...snaps, ...updates].sort((x, y) => x.t - y.t);
    const start = p.values[2] != null ? { v: p.values[2], t: seasonStart } : null;
    const forecast = start && p.predicted != null ? { v: p.predicted, t: t1 } : null;
    return { p, points, start, forecast };
  });
  if (series.some((s) => !s.points.length || s.points.length + (s.forecast ? 1 : 0) < 2)) return null;
  const max = Math.max(...series.flatMap((s) => [...s.points, ...(s.forecast ? [s.forecast] : [])]).map((d) => d.v)) * 1.05;
  // value gridlines at round numbers
  const stepM = [1, 2, 5, 10, 20, 25, 50, 100].find((st) => (max / 1e6) / st <= 4) ?? 100;
  const ticks = [];
  for (let v = 0; v <= max; v += stepM * 1e6) ticks.push(v);
  const years = [a.season - 2, a.season - 1, a.season, a.season + 1].map((yr) => ({ label: `jun ${String(yr).slice(2)}`, t: day(`${yr}-06-30`) }));
  return { series, t0, t1, seasonStart, max, ticks, years };
}

// right-edge labels (forecast, else last value), nudged apart if they'd overlap
function endLabels(series, y, gap) {
  const ends = series.map((s) => { const v = s.forecast?.v ?? s.points.at(-1).v; return { v, y: y(v) }; });
  if (Math.abs(ends[0].y - ends[1].y) < gap) {
    const [hi, lo] = ends[0].y < ends[1].y ? ends : [ends[1], ends[0]];
    const mid = (hi.y + lo.y) / 2;
    hi.y = mid - gap / 2; lo.y = mid + gap / 2;
  }
  return ends;
}

// blue = left player, red = right player; solid = transfermarkt valuations, dashed = forecast
function compareTrendSvg(a, b) {
  const data = compareSeries(a, b);
  if (!data) return `<div class="note">not enough history to chart</div>`;
  const { series, t0, t1, seasonStart, max, ticks, years } = data;
  // narrower drawing on phones so the text stays readable once scaled down
  const W = window.innerWidth < 600 ? 380 : 560, H = 190, left = 44, right = 58, top = 14, bottom = 156;
  const x = (t) => left + ((t - t0) / (t1 - t0)) * (W - left - right);
  const y = (v) => bottom - (v / max) * (bottom - top);
  const ends = endLabels(series, y, 13);
  const lines = series.map((s, i) => `
    <g class="p${i + 1}">
      <polyline class="line" points="${s.points.map((d) => `${x(d.t)},${y(d.v)}`).join(" ")}"/>
      ${s.forecast ? `<line class="forecast" x1="${x(s.start.t)}" y1="${y(s.start.v)}" x2="${x(s.forecast.t)}" y2="${y(s.forecast.v)}"/>` : ""}
      ${s.points.map((d) => `<circle class="dot" cx="${x(d.t)}" cy="${y(d.v)}" r="2.4"><title>${s.p.name} · ${d.date ? `${shortDate(d.date)} ${d.date.slice(0, 4)}` : "30 jun"} · ${money(d.v)}</title></circle>`).join("")}
      ${s.forecast ? `<circle class="dot hollow" cx="${x(s.forecast.t)}" cy="${y(s.forecast.v)}" r="3"><title>${s.p.name} · forecast · ${money(s.forecast.v)}</title></circle>` : ""}
      <text class="end" x="${x(t1) + 8}" y="${ends[i].y + 3.5}">${money(ends[i].v)}</text>
    </g>`).join("");
  return `<svg class="cmp-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="market value history of ${a.name} and ${b.name}">
    <rect class="season" x="${x(seasonStart)}" y="${top}" width="${x(t1) - x(seasonStart)}" height="${bottom - top}"/>
    ${ticks.map((v) => `<line class="grid" x1="${left}" x2="${x(t1)}" y1="${y(v)}" y2="${y(v)}"/>
      <text class="axis" x="${left - 8}" y="${y(v) + 3.5}" text-anchor="end">${v ? money(v) : "€0"}</text>`).join("")}
    ${lines}
    ${years.map((yr) => `<text class="axis" x="${x(yr.t)}" y="${bottom + 18}" text-anchor="middle">${yr.label}</text>`).join("")}
    <text class="axis" x="${(x(seasonStart) + x(t1)) / 2}" y="${bottom - 6}" text-anchor="middle">this season</text>
  </svg>
  <div class="legend cmp-legend">
    <span class="item"><span class="key p1"></span>${a.name}</span> <span class="item"><span class="key p2"></span>${b.name}</span>
  </div>
  <div class="legend cmp-legend">
    <span class="item"><span class="key solid"></span>transfermarkt valuations (latest ${latestValuation()})</span>
    <span class="item"><span class="key dashed"></span>forecast for ${forecastDate(a.season)}${state.data.live ? `, after gw ${state.data.live.gameweek}` : ""}</span>
  </div>`;
}

// --- sharing a comparison: image, summary text, link ------------------------------
const compareLink = (a, b) => `${location.origin}${location.pathname}#${playerHash(a)}-vs-${playerHash(b)}`;
const lastName = (p) => p.name.split(" ").at(-1);

// plain text to paste into a post (keeps the players' capitalisation)
function compareSummary(a, b) {
  const live = state.data.live;
  const both = (f) => `${f(a)} vs ${f(b)}`;
  const pct = (p) => (change(p) == null ? "—" : `${change(p) >= 0 ? "+" : "−"}${Math.abs(Math.round(change(p) * 100))}%`);
  const lines = [
    `${a.name} vs ${b.name} · Premier League ${seasonLabel(a.season)}${live ? `, after GW${live.gameweek}` : ""}`,
    `Forecast value for ${forecastDate(a.season).replace("jun", "Jun")}: ${both((p) => money(p.predicted))}`,
    `Season-start value (Transfermarkt): ${both((p) => money(p.values[2]))}`,
    `Forecast change this season: ${both(pct)}`,
  ];
  if (weekMove(a) != null && weekMove(b) != null) {
    lines.push(`Since GW${a.last_gw.gameweek}: ${both((p) => signedMoney(weekMove(p)))}`);
  }
  lines.push(`Goals / assists: ${both((p) => `${p.goals} / ${p.assists}`)} (${both((p) => `${p.minutes}`)} min)`);
  lines.push("Forecasts are transfer fc model estimates, not Transfermarkt values or transfer fees.");
  lines.push(compareLink(a, b));
  return lines.join("\n");
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {  // older browsers / non-https: fall back to a hidden textarea
    const area = Object.assign(document.createElement("textarea"), { value: text });
    area.style.cssText = "position:fixed;opacity:0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

// a 1080×1350 post-ready image (4:5 suits most feeds), drawn in the site's current theme
async function compareImage(a, b) {
  const data = compareSeries(a, b);
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();
  const C = { bg: color("--bg"), fg: color("--fg"), muted: color("--muted"), dim: color("--dim"), line: color("--line"),
    p: [color("--p1"), color("--p2")] };
  const font = (size, weight = 400) => `${weight} ${size}px "IBM Plex Mono", ui-monospace, Menlo, monospace`;
  await Promise.all([300, 400, 500].map((w) => document.fonts.load(font(32, w))));
  const W = 1080, H = 1350, M = 72;
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const g = canvas.getContext("2d");
  const text = (str, x, y, { size = 26, weight = 400, fill = C.fg, align = "left" } = {}) => {
    g.font = font(size, weight); g.fillStyle = fill; g.textAlign = align; g.fillText(String(str).toLowerCase(), x, y);
  };
  g.fillStyle = C.bg; g.fillRect(0, 0, W, H);

  const live = state.data.live;
  text("transfer fc", M, 96, { fill: C.muted });
  text(`premier league ${seasonLabel(a.season)}${live ? ` · after gw ${live.gameweek}` : ""}`, W - M, 96, { fill: C.muted, align: "right" });

  // players: position letters in their line colour, then name and club
  [a, b].forEach((p, i) => {
    const x = i ? W - M : M, align = i ? "right" : "left";
    text(p.initials, x, 210, { size: 76, weight: 300, fill: C.p[i], align });
    text(p.name, x, 272, { size: 40, weight: 500, align });
    text(p.club ?? "", x, 312, { size: 24, fill: C.muted, align });
  });
  text("vs", W / 2, 210, { size: 28, fill: C.dim, align: "center" });

  // chart
  const top = 380, bottom = 780, left = M + 92, right = W - M - 120;
  if (data) {
    const { series, t0, t1, seasonStart, max, ticks, years } = data;
    const x = (t) => left + ((t - t0) / (t1 - t0)) * (right - left);
    const y = (v) => bottom - (v / max) * (bottom - top);
    g.fillStyle = C.fg; g.globalAlpha = 0.04; g.fillRect(x(seasonStart), top, x(t1) - x(seasonStart), bottom - top); g.globalAlpha = 1;
    g.lineWidth = 1.5; g.strokeStyle = C.line;
    ticks.forEach((v) => {
      g.beginPath(); g.moveTo(left, y(v)); g.lineTo(x(t1), y(v)); g.stroke();
      text(v ? money(v) : "€0", left - 16, y(v) + 8, { size: 22, fill: C.muted, align: "right" });
    });
    years.forEach((yr) => text(yr.label, x(yr.t), bottom + 42, { size: 22, fill: C.muted, align: "center" }));
    text("this season", (x(seasonStart) + x(t1)) / 2, bottom - 16, { size: 20, fill: C.muted, align: "center" });
    const ends = endLabels(series, y, 30);
    series.forEach((s, i) => {
      g.strokeStyle = g.fillStyle = C.p[i]; g.lineWidth = 4; g.lineJoin = "round"; g.setLineDash([]);
      g.beginPath(); s.points.forEach((d, k) => (k ? g.lineTo(x(d.t), y(d.v)) : g.moveTo(x(d.t), y(d.v)))); g.stroke();
      s.points.forEach((d) => { g.beginPath(); g.arc(x(d.t), y(d.v), 5.5, 0, 7); g.fill(); });
      if (s.forecast) {
        g.lineWidth = 3.5; g.setLineDash([12, 10]);
        g.beginPath(); g.moveTo(x(s.start.t), y(s.start.v)); g.lineTo(x(s.forecast.t), y(s.forecast.v)); g.stroke();
        g.setLineDash([]); g.fillStyle = C.bg; g.lineWidth = 3.5;
        g.beginPath(); g.arc(x(s.forecast.t), y(s.forecast.v), 8, 0, 7); g.fill(); g.stroke();
      }
      text(money(ends[i].v), x(t1) + 20, ends[i].y + 9, { size: 28, weight: 500, fill: C.p[i] });
    });
  } else {
    text("not enough history to chart", W / 2, (top + bottom) / 2, { fill: C.muted, align: "center" });
  }

  // legend: which line is real data and which is the model
  const key = (y, dashed, label) => {
    g.strokeStyle = C.fg; g.lineWidth = 3; g.setLineDash(dashed ? [8, 7] : []);
    g.beginPath(); g.moveTo(M, y - 8); g.lineTo(M + 44, y - 8); g.stroke(); g.setLineDash([]);
    text(label, M + 58, y, { size: 22, fill: C.muted });
  };
  key(870, false, `transfermarkt valuations (latest ${latestValuation()})`);
  key(908, true, `transfer fc forecast for ${forecastDate(a.season)}`);

  // key numbers, the better side brighter, like the compare panel
  const rows = [
    ["forecast", (p) => p.predicted, money, 1],
    ["season start", (p) => p.values[2], money, 1],
    ...COMPARE_ROWS.filter(([label]) => ["forecast change", "since last gameweek"].includes(label)),
    ["goals · assists", (p) => p.goals + p.assists, (v, p) => `${p.goals} · ${p.assists}`, 1],
    ["minutes", (p) => p.minutes, (v) => v, 1],
  ].filter(([label]) => label !== "since last gameweek" || (weekMove(a) != null && weekMove(b) != null));
  let rowY = 990;
  rows.forEach(([label, get, show, better]) => {
    const va = get(a), vb = get(b);
    const win = better && va != null && vb != null && va !== vb ? ((va > vb) === (better > 0) ? 0 : 1) : -1;
    g.strokeStyle = C.line; g.lineWidth = 1.5; g.beginPath(); g.moveTo(M, rowY - 38); g.lineTo(W - M, rowY - 38); g.stroke();
    text(label === "since last gameweek" ? `since gw ${a.last_gw.gameweek}` : label, W / 2, rowY, { size: 22, fill: C.muted, align: "center" });
    text(show(va, a), M, rowY, { size: 28, weight: win === 0 ? 500 : 400, fill: win === 0 ? C.fg : C.muted });
    text(show(vb, b), W - M, rowY, { size: 28, weight: win === 1 ? 500 : 400, fill: win === 1 ? C.fg : C.muted, align: "right" });
    rowY += 52;
  });

  // the site's address for credit, once it's hosted (not on a local preview)
  if (!["localhost", "127.0.0.1", ""].includes(location.hostname)) {
    text(`${location.host}${location.pathname}`.replace(/\/(index\.html)?$/, ""), M, H - 88, { size: 22, weight: 500, fill: C.fg });
  }
  text("forecasts are a model's estimate, not transfermarkt values or transfer fees.", M, H - 52, { size: 20, fill: C.muted });
  return canvas;
}

async function downloadCompareImage(a, b) {
  const canvas = await compareImage(a, b);
  const blob = await new Promise((done) => canvas.toBlob(done, "image/png"));
  const name = `${slug(lastName(a))}-vs-${slug(lastName(b))}${state.data.live ? `-gw${state.data.live.gameweek}` : ""}.png`;
  const file = new File([blob], name, { type: "image/png" });
  // phones: the share sheet saves to photos or posts directly; elsewhere a normal download
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: `${a.name} vs ${b.name}` }); return "shared"; }
    catch (e) { if (e.name === "AbortError") return null; }
  }
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return "downloaded";
}

// a share button shows what happened for a moment, then goes back to its label
function flash(button, message) {
  const label = button.dataset.label ?? (button.dataset.label = button.textContent);
  button.textContent = message;
  clearTimeout(button._timer);
  button._timer = setTimeout(() => { button.textContent = label; }, 1600);
}

function openCompare(a, b) {
  const head = (p, side) => `<div class="cmp-head ${side}">
      ${avatar(p, "cmp-")}
      <button class="cmp-name" data-open="${side}">${p.name}</button>
      <span class="sub">${p.club ?? ""}</span>
      <button class="compare-btn small" data-change="${side}">change</button>
    </div>`;
  const samePos = a.group === b.group;
  $("panel-body").innerHTML = `
    <div class="sub">compare · ${seasonLabel(a.season)}</div>
    <div class="cmp-heads">${head(a, "a")}<span class="cmp-vs">vs</span>${head(b, "b")}</div>
    <div class="share" role="group" aria-label="share this comparison">
      <button id="share-image">download image</button>
      <button id="share-summary">copy summary</button>
      <button id="share-link">copy link</button>
    </div>
    <section class="trend cmp-trend"><div class="label">market value</div>${compareTrendSvg(a, b)}</section>
    <section class="cmp">${COMPARE_ROWS
      .filter(([label]) => label !== "clean sheets" || ["def", "gk"].includes(a.group) || ["def", "gk"].includes(b.group))
      .map((r) => compareRow(r, a, b)).join("")}
    </section>
    <p class="note cmp-note">brighter = better on that line. ${samePos ? "" : `different positions (${GROUP_NAMES[a.group]} vs ${GROUP_NAMES[b.group]}),
      so the score is compared as a percentile within each position. `}age isn't scored either way.</p>
    <section><div class="label">biggest reasons for each forecast</div>
      <div class="vs"><div>${topReasons(a)}</div><div class="cmp-right">${topReasons(b)}</div></div>
    </section>
    ${a.photo || b.photo ? `<div class="credit">photos via wikimedia commons: ${[a, b].filter((p) => p.photo)
      .map((p) => `${lastName(p)} by ${creditHtml(p.photo)}`).join(" · ")}</div>` : ""}`;
  const players = { a, b };
  $("panel-body").querySelectorAll("[data-open]").forEach((el) =>
    el.addEventListener("click", () => openPanel(players[el.dataset.open])));
  // "change" keeps the other player and goes back to picking
  $("panel-body").querySelectorAll("[data-change]").forEach((el) =>
    el.addEventListener("click", () => startCompare(players[el.dataset.change === "a" ? "b" : "a"])));
  $("share-image").addEventListener("click", async (e) => {
    const button = e.currentTarget;
    flash(button, "making image…");
    try {
      const result = await downloadCompareImage(a, b);
      if (result) flash(button, result === "shared" ? "shared ✓" : "downloaded ✓");
      else flash(button, button.dataset.label);
    } catch (err) {
      flash(button, "couldn't make image");
    }
  });
  $("share-summary").addEventListener("click", async (e) =>
    flash(e.currentTarget, (await copyText(compareSummary(a, b))) ? "copied ✓" : "couldn't copy"));
  $("share-link").addEventListener("click", async (e) =>
    flash(e.currentTarget, (await copyText(compareLink(a, b))) ? "copied ✓" : "couldn't copy"));
  state.current = null;
  setHash(`${playerHash(a)}-vs-${playerHash(b)}`);
  updateSteps();
  showPanel(true);
}

// --- about -------------------------------------------------------------
// --- the beginner's guide: what football, positions, values and clubs mean ----------
const POSITIONS = [
  ["attack", "fwd", "forwards score the goals", [
    ["st", "striker", "plays furthest forward. their main job is scoring."],
    ["lw", "left winger", "attacks down the left edge of the pitch, beats defenders, crosses or shoots."],
    ["rw", "right winger", "the same, down the right edge."],
  ]],
  ["midfield", "mid", "midfielders link defence to attack and do a bit of everything", [
    ["cam", "attacking midfielder", "plays just behind the strikers and creates chances (lots of assists)."],
    ["cm", "central midfielder", "runs the middle of the pitch, passing, tackling and joining attacks."],
    ["cdm", "defensive midfielder", "sits in front of the defence and breaks up the other team's attacks."],
    ["lm", "left midfielder", "covers the left side, both attacking and defending."],
    ["rm", "right midfielder", "the same, on the right."],
  ]],
  ["defence", "def", "defenders stop the other team scoring", [
    ["cb", "centre-back", "the last line in the middle. tackles, blocks and heads the ball away."],
    ["lb", "left-back", "defends the left side and often runs forward to help attack."],
    ["rb", "right-back", "the same, on the right."],
  ]],
  ["goal", "gk", "the only player allowed to use their hands", [
    ["gk", "goalkeeper", "guards the goal. judged mostly on saves and clean sheets."],
  ]],
];

// a plain fact about each club: where it's from and its nickname
const CLUBS = {
  "Arsenal": "north london · “the gunners”",
  "Aston Villa": "birmingham · “the villans”",
  "AFC Bournemouth": "south coast · “the cherries”",
  "Brentford": "west london · “the bees”",
  "Brighton & Hove Albion": "south coast · “the seagulls”",
  "Chelsea": "west london · “the blues”",
  "Coventry City": "coventry, midlands · “the sky blues”",
  "Crystal Palace": "south london · “the eagles”",
  "Everton": "liverpool · “the toffees”",
  "Fulham": "west london · “the cottagers”",
  "Hull City": "hull, yorkshire · “the tigers”",
  "Ipswich Town": "ipswich, suffolk · “the tractor boys”",
  "Leeds United": "leeds, yorkshire · “the whites”",
  "Liverpool": "liverpool · “the reds”",
  "Manchester City": "manchester · “the citizens”",
  "Manchester United": "manchester · “the red devils”",
  "Newcastle United": "north-east england · “the magpies”",
  "Nottingham Forest": "nottingham, midlands · “forest”",
  "Sunderland": "north-east england · “the black cats”",
  "Tottenham Hotspur": "north london · “spurs”",
};

function clubList() {
  const latest = state.data.seasons[state.data.seasons.length - 1];
  const clubs = new Map();
  for (const p of state.data.players) {
    if (p.season !== latest || !p.club) continue;
    const c = clubs.get(p.club) ?? { name: p.club, pos: p.league_position, ucl: p.ucl_stage > 0, promoted: p.promoted, players: 0 };
    c.players += 1;
    clubs.set(p.club, c);
  }
  return [...clubs.values()].sort((a, b) => (a.pos ?? 99) - (b.pos ?? 99));
}

function guideHtml() {
  const live = state.data.live;
  const positions = POSITIONS.map(([title, , blurb, rows]) => `
    <p class="pos-group"><span class="muted">${title}</span> — ${blurb}</p>
    <table class="guide-table">${rows.map(([code, name, what]) => `
      <tr><td class="code">${code}</td><td><span class="term">${name}</span> ${what}</td></tr>`).join("")}
    </table>`).join("");
  const clubs = clubList().map((c) => `
    <tr><td class="code">${c.pos ?? "—"}</td>
      <td><button class="club-link" data-club="${c.name}">${c.name.toLowerCase()}</button>
        <span class="muted club-note">${CLUBS[c.name] ?? ""}</span>
        ${c.ucl ? `<span class="tag">champions league</span>` : ""}${c.promoted ? `<span class="tag">just promoted</span>` : ""}
      </td></tr>`).join("");
  return `
    <details class="guide" open>
      <summary>the game in one minute</summary>
      <p>football (“soccer” in the us) is two teams of 11 trying to kick the ball into the other team's goal.
        a match lasts 90 minutes and the team with more goals wins. a win earns 3 points, a draw 1, a loss 0.</p>
      <p>the <span class="term">premier league</span> is england's top league and the richest in the world. 20 clubs each play
        38 matches between august and may, and whoever has the most points at the end is champion.
        a <span class="term">gameweek</span> is one round of matches${live ? ` — we're after gameweek ${live.gameweek} of 38` : ""}.</p>
      <p>the top few clubs earn a place in the <span class="term">champions league</span>, a competition between europe's best clubs
        that brings money and attention. the bottom 3 are <span class="term">relegated</span> to the league below (the championship),
        and 3 clubs from there are <span class="term">promoted</span> up to replace them.</p>
    </details>

    <details class="guide">
      <summary>positions — what the letters on each card mean</summary>
      <p>every player card shows a short code for where they play. you can filter by these groups with the <span class="term">+</span> at the top left.</p>
      ${positions}
    </details>

    <details class="guide">
      <summary>market value — what the € numbers are</summary>
      <p>a player's <span class="term">market value</span> is roughly what a club would have to pay to buy them right now.
        clubs buy and sell players to each other, and those payments (“transfer fees”) can be huge.</p>
      <p>the values here come from <span class="term">transfermarkt</span>, a website that's become the standard public estimate.
        it's an estimate, not a price tag: actual fees depend on contracts and negotiation. it's also not a salary.</p>
      <p><span class="term">€80m</span> means 80 million euros. <span class="term">€500k</span> means 500 thousand.</p>
      <p>values usually go <span class="muted">up</span> when a player is young, plays a lot, scores or creates goals, and
        plays for a successful club. they usually go <span class="muted">down</span> as players pass their late 20s,
        sit on the bench, or get injured.</p>
      <p><span class="term">season-start value</span> is the value at the start of this season and <span class="term">predicted</span>
        is this site's forecast for the end of it. the arrow shows which way, and the glow is warm for a rise, cool for a fall.</p>
    </details>

    <details class="guide">
      <summary>the stats — goals, assists and the rest</summary>
      <p>these are the labels you'll see when you open a player.</p>
      <table class="guide-table wide">
        <tr><td class="code">apps</td><td>appearances: matches the player got onto the pitch in.</td></tr>
        <tr><td class="code">minutes</td><td>total time played. a full match is 90, so this shows who actually plays.</td></tr>
        <tr><td class="code">goals</td><td>times they scored.</td></tr>
        <tr><td class="code">assists</td><td>the last pass before a teammate scored.</td></tr>
        <tr><td class="code">clean sheets</td><td>matches where their team let in no goals. shown for goalkeepers and defenders.</td></tr>
        <tr><td class="code">cards</td><td>punishments from the referee: “2y 0r” means 2 yellow cards, 0 red. a red card means being sent off.</td></tr>
        <tr><td class="code">per 90</td><td>a stat divided by full matches played, so part-timers and regulars can be compared fairly.</td></tr>
      </table>
      <p>the <span class="term">score</span> sort ranks players on these stats, weighted by position (goals count most for forwards,
        clean sheets for goalkeepers). open any player and tap <span class="term">how</span> under their score to see the full sum.</p>
    </details>

    <details class="guide">
      <summary>the 20 clubs — where they stand</summary>
      <p>numbers are each club's place in the league table right now. tap a club to see its players.</p>
      <table class="guide-table">${clubs}</table>
    </details>

    <details class="guide">
      <summary>photos — where they come from</summary>
      ${photoCredits()}
    </details>`;
}

// every photo's credit in one place, as the free licences ask
function photoCredits() {
  const seen = new Map();
  for (const p of state.data.players) if (p.photo && !seen.has(p.id)) seen.set(p.id, p);
  const rows = [...seen.values()].sort((a, b) => a.name.localeCompare(b.name));
  return `<p>player photos come from <a href="https://commons.wikimedia.org" target="_blank" rel="noopener">wikimedia commons</a>,
      taken by volunteer photographers and shared under free licences (creative commons or public domain).
      they're cropped to a square, and each one's credit is under it on the player's page.
      ${rows.length} players have one; the rest show their initials. a photo doesn't mean the player endorses this site.</p>
    <table class="guide-table wide credits">${rows.map((p) => `
      <tr><td class="code">${p.name.toLowerCase()}</td><td>${creditHtml(p.photo)}</td></tr>`).join("")}
    </table>`;
}

function openAccuracy() {
  const report = state.data.forecast_evaluation;
  const season = report?.test_season;
  const error = (method, checkpoint = "all", group = "all", year = season) => report.results.find((r) =>
    r.season === year && r.group === group && r.checkpoint === checkpoint && r.method === method);
  const ours = (checkpoint, group) => error(report.model_version, checkpoint, group);
  const GROUPS = { under_21: "under 21", age_29_plus: "29 or older", signed_for_known_fee: "signed for a known fee", promoted: "at a promoted club",
    missing_prev_stats: "no stats last season", under_quarter_of_minutes: "rarely playing", start_under_5m: "worth under €5m", start_40m_plus: "worth €40m or more" };
  const row = (label, a, others) => `<tr><td>${label}</td><td>${a.n}</td><td>${money(a.mae_eur)}</td>${others.map((o) => `<td>${money(o?.mae_eur)}</td>`).join("")}</tr>`;
  const weak = (g) => report.coverage_by_group.find((c) => c.season === season && c.group === g);
  const hits = report?.breakout.filter((r) => r.season === season) ?? [];
  $("panel-body").innerHTML = `<div class="sub">forecast record</div><h2>how the forecasts hold up</h2>
    ${report ? `<p>we replayed ${seasonLabel(season)} as if it were live: at each point the model saw only earlier seasons and matches already played.
        nothing about the model was tuned on that season.</p>
      <section class="accuracy-table"><table><caption>average miss in euros · lower is better</caption>
      <thead><tr><th>around gw</th><th>players</th><th>our model</th><th>our previous model</th><th>value unchanged</th><th>latest transfermarkt value</th></tr></thead>
      <tbody>${hits.map(({ checkpoint: c }) => row(c, ours(c), [error("legacy_ridge", c), error("value_1y_ago", c), error("latest_value", c)])).join("")}</tbody></table></section>
      <p class="note">from around gw 20, transfermarkt's own latest update was closer than our model. our source has been paused since june 2026,
        so the live forecasts can't use those updates.</p>
      <section class="accuracy-table"><table><caption>by type of player, all stages together</caption>
      <thead><tr><th>players</th><th>forecasts</th><th>our model</th><th>our previous model</th><th>value unchanged</th></tr></thead>
      <tbody>${Object.entries(GROUPS).map(([g, label]) => row(label, ours("all", g), [error("legacy_ridge", "all", g), error("value_1y_ago", "all", g)])).join("")}</tbody></table></section>
      <section><h3>likely ranges</h3><p>built to contain the real value 80% of the time. in ${seasonLabel(season)} they did for
        ${report.intervals.map((r) => `${Math.round(r.test_coverage * 100)}% around gw ${r.checkpoint}`).join(" · ")}.</p>
        <p>they were too narrow for players worth under €5m (${Math.round(weak("start_under_5m").coverage * 100)}%) and at promoted clubs (${Math.round(weak("promoted").coverage * 100)}%).</p></section>
      <section class="accuracy-table"><h3>breakouts</h3><p>${BREAKOUT}, for players 23 or under worth up to €40m.</p><table>
      <thead><tr><th>around gw</th><th>players</th><th>all who did it</th><th>model's top 20</th><th>20 with most minutes</th></tr></thead>
      <tbody>${hits.map((r) => `<tr><td>${r.checkpoint}</td><td>${r.candidates}</td>${[r.base_rate, r.top20_hit_rate, r.top20_by_minutes].map((v) => `<td>${Math.round(v * 100)}%</td>`).join("")}</tr>`).join("")}</tbody></table></section>
      <details><summary>what this test cannot establish</summary><ul>${report.limitations.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></details>`
      : `<p>there is no in-season backtest for this model yet.</p>`}`;
  state.current = null; setHash("accuracy"); updateSteps(); showPanel(true);
}

function openAbout() {
  const live = state.data.live, report = state.data.forecast_evaluation;
  const miss = (method) => money(report.results.find((r) => r.season === report.test_season && r.group === "all" && r.checkpoint === "all" && r.method === method).mae_eur);
  const accuracy = report ? `replaying ${seasonLabel(report.test_season)} as if live, the average miss was ${miss(report.model_version)}, against ${miss("value_1y_ago")} for assuming values never change.` : "";
  $("panel-body").innerHTML = `
    <div class="sub">about</div>
    <h2>transfer fc</h2>
    <section class="about">
      <p>where premier league players' market values are heading, from how they're playing. a model reads each player's
        minutes, goals, assists, age, club form and value history, and forecasts their transfermarkt value at the end of the season.</p>
      <h3>new to football? start here</h3>
      ${guideHtml()}
      <h3>reading a player</h3>
      <p><span class="muted">predicted</span> — the forecast for the end of the season (30 june).<br>
        <span class="muted">season-start value</span> — the last recorded value on or before 30 june before the season.<br>
        <span class="muted">↑ ↓</span> — the forecast change between the two. the glow is warm for risers, cool for fallers.<br>
        <span class="muted">why</span> — the factors that pushed the forecast up or down, straight from the model.
        where there's a plain-english version, gemini wrote it from those factors only (and it's checked against them);
        <span class="muted">details</span> underneath shows the exact factors.</p>
      ${live ? `<h3>this season</h3>
      <p>${seasonLabel(live.season)} updates after every gameweek (now after gameweek ${live.gameweek}).
        the model learned from how values moved in europe's five biggest leagues since 2013/14, at the same stage of each season.
        the forecast record shows how estimates performed at different points in earlier seasons.</p>` : ""}
      <h3>how good is it</h3>
      <p>${accuracy} it forecasts market values, not transfer fees. it knows the stats above, a player's
        standing in the squad and any reported fee — not injuries, contracts or rumours.</p>
      <h3>data</h3>
      <p>values and history: transfermarkt, via <a href="https://github.com/dcaribou/transfermarkt-datasets" target="_blank" rel="noopener">transfermarkt-datasets</a>
        (paused at june 2026). this season's stats: the <a href="https://fantasy.premierleague.com" target="_blank" rel="noopener">fantasy premier league</a> feed.
        reported transfer fees: wikipedia's <a href="https://en.wikipedia.org/wiki/List_of_English_football_transfers_summer_2026" target="_blank" rel="noopener">list of english football transfers</a>
        (cc by-sa 4.0). not affiliated with any of them. headlines in the news section come from the bbc sport, guardian and sky sports
        feeds and link to the original articles; the forecasts shown beside them are this site's own.</p>
    </section>`;
  $("panel-body").querySelectorAll(".club-link").forEach((b) =>
    b.addEventListener("click", () => { closePanel(); setQuery(b.dataset.club); }));
  state.current = null;
  setHash("");
  updateSteps();
  showPanel();
}

function closePanel() {
  const last = state.current;
  $("panel").classList.remove("open");
  $("panel").setAttribute("aria-hidden", "true");
  $("scrim").hidden = true;
  document.documentElement.classList.remove("locked");
  state.current = null;
  setHash("");
  // after stepping through players with ← →, land on the last one viewed in the grid
  const tile = last && document.querySelector(`.tile[data-id="${last.id}"]`);
  if (tile) {
    const box = tile.getBoundingClientRect();
    if (box.top < $("top").offsetHeight || box.bottom > innerHeight) tile.scrollIntoView({ block: "center" });
    tile.focus({ preventScroll: true });
  }
}

// back up to the search box from anywhere on the page
function goToSearch() {
  $("search-input").focus({ preventScroll: true });
  scrollTo({ top: 0, behavior: reduceMotion() ? "auto" : "smooth" });
}

// --- links to a player: #erling-haaland (current season) or #erling-haaland-25-26 --------
const slug = (name) => fold(name).replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
// every player's link, worked out once when the data loads (both directions)
function buildLinks() {
  const latest = state.data.seasons[state.data.seasons.length - 1];
  const counts = new Map();
  for (const p of state.data.players) {
    const k = `${p.season}|${slug(p.name)}`;
    counts.set(k, (counts.get(k) ?? 0) + 1);
  }
  state.links = new Map();
  state.byLink = new Map();
  for (const p of state.data.players) {
    const base = slug(p.name);
    // two players with the same name in one season: add the id to tell them apart
    const name = counts.get(`${p.season}|${base}`) > 1 ? `${base}-${p.id}` : base;
    const link = p.season === latest ? name : `${name}-${seasonLabel(p.season).replace("/", "-")}`;
    state.links.set(p, link);
    state.byLink.set(link, p);
  }
}
const playerHash = (p) => state.links.get(p);
function setHash(hash) {
  const url = hash ? `#${hash}` : location.pathname + location.search;
  if (location.hash !== (hash ? `#${hash}` : "")) history.replaceState(null, "", url);
}
function playerFromHash() {
  const hash = decodeURIComponent(location.hash.slice(1));
  if (!hash) return null;
  return state.byLink.get(hash) ?? null;
}
function openFromHash() {
  const hash = decodeURIComponent(location.hash.slice(1));
  if (hash === "accuracy") { openAccuracy(); return; }
  if (hash === "news") { if (state.news?.items.length) openNews(); return; }
  const pair = !state.byLink.has(hash) && hash.split("-vs-");
  if (pair && pair.length === 2 && state.byLink.has(pair[0]) && state.byLink.has(pair[1])) {
    openCompare(state.byLink.get(pair[0]), state.byLink.get(pair[1]));
    return;
  }
  const p = playerFromHash();
  if (!p) {  // unknown or empty link: don't leave another player's panel showing
    if ($("panel").classList.contains("open") && state.current) closePanel();
    return;
  }
  if (p.season !== state.season) { state.season = p.season; renderSeasons(); renderGrid(); }
  openPanel(p);
}

// --- start -------------------------------------------------------------
function setQuery(text) {
  $("search-input").value = text;
  $("search-clear").hidden = !text;
  const query = fold(text.trim());
  if (query !== state.query) { state.query = query; renderGrid(); }
}

async function main() {
  loadTheme();
  $("theme-toggle").addEventListener("click", toggleTheme);
  $("menu-toggle").addEventListener("click", () => {
    const open = $("filters").hidden;
    $("filters").hidden = !open;
    $("menu-toggle").setAttribute("aria-expanded", String(open));
  });
  $("panel-close").addEventListener("click", closePanel);
  $("scrim").addEventListener("click", closePanel);
  document.addEventListener("keydown", (e) => {
    const panelOpen = $("panel").getAttribute("aria-hidden") === "false";
    if (panelOpen && state.current && (e.key === "ArrowLeft" || e.key === "ArrowRight") && e.target.tagName !== "INPUT") {
      e.preventDefault();
      step(e.key === "ArrowLeft" ? -1 : 1);
      return;
    }
    // "/" jumps to the search box, like most sites
    if (e.key === "/" && !panelOpen && e.target.tagName !== "INPUT") {
      e.preventDefault();
      goToSearch();
      return;
    }
    if (e.key !== "Escape") return;
    if (panelOpen) closePanel();
    else if (state.comparing) cancelCompare();
    else if (document.activeElement === $("search-input")) { setQuery(""); $("search-input").blur(); }
  });
  $("panel-prev").addEventListener("click", () => step(-1));
  $("panel-next").addEventListener("click", () => step(1));
  $("about-toggle").addEventListener("click", openAbout);
  $("guide-link").addEventListener("click", openAbout);
  $("accuracy-link").addEventListener("click", openAccuracy);
  $("pick-cancel").addEventListener("click", cancelCompare);
  $("bar-search").addEventListener("click", goToSearch);
  // once the search box scrolls away: a hairline under the header and a search button in it
  new IntersectionObserver(([e]) => {
    $("top").classList.toggle("scrolled", !e.isIntersecting);
    $("bar-search").tabIndex = e.isIntersecting ? -1 : 0;
  }, { rootMargin: "-80px 0px 0px 0px" }).observe($("search"));
  $("search-input").addEventListener("input", (e) => setQuery(e.target.value));
  $("search-clear").addEventListener("click", () => { setQuery(""); $("search-input").focus(); });
  bindToggleGroup("positions", "group", "group");
  bindToggleGroup("sorts", "sort", "sort");

  // news is optional: if it's missing or fails, the page works without it
  const news = fetch("data/news.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  try {
    const response = await fetch("data/players.json");
    if (!response.ok) throw new Error(response.status);
    state.data = await response.json();
  } catch (e) {
    $("grid").innerHTML = `<p class="empty">couldn't load the data. try refreshing.</p>`;
    return;
  }
  state.season = state.data.seasons[state.data.seasons.length - 1];
  initScouting();
  renderDataStatus();
  buildLinks();
  state.currentById = new Map(state.data.players.filter((p) => p.season === latestSeason()).map((p) => [p.id, p]));
  renderSeasons();
  renderGrid();
  openFromHash();
  window.addEventListener("hashchange", openFromHash);
  state.news = await news;
  renderNews();
  if (location.hash === "#news") openFromHash();
}

main();
