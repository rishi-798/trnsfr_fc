/* Pure scouting rules, shared by the page and the regression checks. */
const Scouting = (() => {
  const WATCH_KEY = "transfer-fc.watchlist.v1";
  const SEARCH_KEY = "transfer-fc.search.v1";
  const defaults = () => ({ maxAge: "", maxValue: "", minMinutes: "", club: "", role: "" });
  function readWatchlist(storage) {
    try {
      const ids = JSON.parse(storage.getItem(WATCH_KEY) || "[]");
      return new Set(Array.isArray(ids) ? ids.filter((id) => Number.isSafeInteger(id) && id > 0) : []);
    } catch { return new Set(); }
  }
  const recordedValue = (player) => player.latest_valuation?.value ?? player.values[2];
  function matches(player, filters) {
    const value = recordedValue(player);
    return (!filters.maxAge || (player.age != null && player.age <= Number(filters.maxAge)))
      && (!filters.maxValue || (value != null && value <= Number(filters.maxValue) * 1e6))
      && (!filters.minMinutes || player.minutes >= Number(filters.minMinutes))
      && (!filters.club || player.club === filters.club)
      && (!filters.role || player.initials === filters.role);
  }
  function readSearch(storage) {
    try {
      const saved = JSON.parse(storage.getItem(SEARCH_KEY));
      if (!saved || typeof saved !== "object") return null;
      const filters = defaults();
      const allowed = { maxAge: ["", "21", "23", "25", "30"], maxValue: ["", "5", "10", "20", "40"],
                        minMinutes: ["", "270", "450", "900", "1800"] };
      for (const key of Object.keys(filters)) {
        if (typeof saved.filters?.[key] !== "string") continue;
        if (!allowed[key] || allowed[key].includes(saved.filters[key])) filters[key] = saved.filters[key];
      }
      return { filters, query: typeof saved.query === "string" ? saved.query.slice(0, 200) : "",
               group: ["all", "fwd", "mid", "def", "gk"].includes(saved.group) ? saved.group : "all" };
    } catch { return null; }
  }
  return { WATCH_KEY, SEARCH_KEY, defaults, readWatchlist, recordedValue, matches, readSearch };
})();
if (typeof module !== "undefined") module.exports = Scouting;
