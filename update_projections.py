#!/usr/bin/env python3
"""NBA PJ Model - daily pipeline.

Each run:
  1. Ingests finished games (box scores) from ESPN into data/player_log.json
  2. Settles yesterday's predictions: updates residuals, record and settled bets
  3. Projects today's/tomorrow's games and player props
  4. Writes projections_data.json, which index.html loads

Learning loop: every prediction is frozen before tip-off in data/pending.json.
When the game ends, (actual - model) becomes a residual that nudges future
projections for that player/stat, with a weight (alpha) that fades over time.

Env vars: ODDS_API_KEY (optional, enables player props from DraftKings via
the-odds-api.com), MAX_PROP_EVENTS (default 30, i.e. every game).
"""
import json, math, os, re, sys, time, unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "projections_data.json"
LOG_PATH = ROOT / "data" / "player_log.json"
PENDING_PATH = ROOT / "data" / "pending.json"
POTD_LOG = ROOT / "data" / "potd_log.json"      # permanent record of every Pick of the Day
LADDER_PATH = ROOT / "data" / "ladder.json"     # ladder challenge: every step, every attempt
ALT_LOG = ROOT / "data" / "alt_log.json"         # every suggested alt-line ladder, graded after the game
ALT_LADDER_PATH = ROOT / "data" / "alt_ladder.json"  # Alt Parlay ladder: same challenge as the ladder, built from alt lines
RECORDS_DIR = ROOT / "data" / "records"         # permanent bet ledger: one file per month + a summary
LADDER_START = float(os.environ.get("LADDER_START", "10") or 10)
LADDER_GOAL = float(os.environ.get("LADDER_GOAL", "1000") or 1000)
ALT_MARKETS = {"player_points_alternate": "PTS", "player_rebounds_alternate": "REB",
               "player_assists_alternate": "AST", "player_threes_alternate": "3PM"}
ALT_GAMES = int(os.environ.get("ALT_LADDER_GAMES", "3") or 3)   # games per day that get alt-line ladders

SEASON = "2026-27"
SEASON_START = date(2026, 10, 20)
ET = ZoneInfo("America/New_York")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ODDS = "https://api.the-odds-api.com/v4/sports/basketball_nba"
ODDS_KEY = os.environ.get("ODDS_API_KEY", "").strip()
# Free tip-off checks (7-10 PM ET): no Odds API calls at all. Injuries and box scores come from ESPN (free) and
# the lines saved at the last paid run are reused, so a pick whose player is ruled out can be swapped for free.
TIP_CHECK = os.environ.get("NO_PAID_CALLS", "") == "1"
# One-time manual runs can be kept off today's daily cap. Their credits still count toward the month.
OFF_DAILY_CAP = os.environ.get("OFF_DAILY_CAP", "") == "1"
MAX_PROP_EVENTS = int(os.environ.get("MAX_PROP_EVENTS", "30"))
DAILY_CREDIT_LIMIT = int(os.environ.get("DAILY_CREDIT_LIMIT", "250") or 250)   # hard cap per ET day (unused credits roll forward)
MONTHLY_CREDIT_LIMIT = int(os.environ.get("MONTHLY_CREDIT_LIMIT", "5500") or 5500)  # this site's share of the plan
# Up to 10 sportsbooks bill as ONE region on The Odds API, so these cost the same as DraftKings alone.
# DraftKings stays the line the model is compared and graded against; the others supply the best price.
BOOKS = ["draftkings", "fanduel", "betmgm", "williamhill_us", "espnbet", "fanatics", "betrivers", "hardrockbet", "ballybet", "betparx"]
BOOK_NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars", "espnbet": "ESPN BET",
              "fanatics": "Fanatics", "betrivers": "BetRivers", "hardrockbet": "Hard Rock", "ballybet": "Bally Bet", "betparx": "betPARX"}
ODDS_RESET_DAY = int(os.environ.get("ODDS_RESET_DAY", "1") or 1)               # day of month the plan resets
CREDITS_PATH = Path(__file__).resolve().parent / "data" / "credits.json"

PROP_MARKETS = {
    "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
    "player_threes": "3PM",
    "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR",
    "player_points_assists": "PA", "player_rebounds_assists": "RA",
}
ABBR_FIX = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "WSH": "WAS", "UTAH": "UTA"}
NAME_FIX = {"Los Angeles Clippers": "LA Clippers"}
TEAM_NAMES = {"ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"}

HFA = 2.3            # home-court advantage, points
SHRINK_K = 8         # pseudo-games of league-average shrinkage for team ratings
GAME_SD = 12.0       # NBA single-game margin standard deviation
RES_BETA = 0.30      # how fast residuals adapt
BET_EDGE_GAME = 1.0  # min edge to count a game bet
BET_EDGE_PROP = 0.8  # min edge to count a prop bet (points), plus the share-of-line rules below
BET_EDGE_PCT_OVER = 0.08   # Over: edge must be 8%+ of the line (0.8 on a 30.5 PRA line is noise)
BET_EDGE_PCT_UNDER = 0.12  # Under: 12%+, since small-edge Unders have lost the most
BET_EDGE_PCT_MAX = 0.35    # an edge past 35% of the line usually means the model is missing news: skip it
WIN_UNITS = 0.91     # +1 unit risked at -110


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- helpers
S = requests.Session()
S.headers["User-Agent"] = "pj-model/1.0 (github pages project)"


def get(url, **params):
    for i in range(3):
        try:
            r = S.get(url, params=params or None, timeout=25)
            if r.status_code == 200:
                return r.json()
            log(f"HTTP {r.status_code} for {url}")
            if r.status_code in (401, 402, 403, 404, 422, 429):
                return None
        except (requests.RequestException, ValueError) as e:
            log(f"request error {url}: {e}")
        time.sleep(2 * (i + 1))
    return None


class Credits:
    """Hard daily budget for The Odds API. Every paid call goes through spend()."""

    def __init__(self, now):
        self.now = now
        self.day = now.date().isoformat()
        st = load(CREDITS_PATH, {})
        self.state = st if st.get("date") == self.day else {"date": self.day, "used_today": 0, "calls": [],
                                                              "remaining": st.get("remaining"), "history": st.get("history", []),
                                                              "adjust": st.get("adjust")}
        self.state["limit"] = DAILY_CREDIT_LIMIT
        self.skipped = []
        self.run_off_cap = 0            # credits this run has spent off the daily cap

    def days_to_reset(self):
        d = self.now.date()
        nxt = d.replace(day=min(ODDS_RESET_DAY, 28))
        if nxt <= d:
            nxt = (nxt.replace(day=1) + timedelta(days=32)).replace(day=min(ODDS_RESET_DAY, 28))
        return max(1, (nxt - d).days)

    def cycle_start(self):
        d = self.now.date()
        start = d.replace(day=min(ODDS_RESET_DAY, 28))
        if start > d:
            start = (start.replace(day=1) - timedelta(days=1)).replace(day=min(ODDS_RESET_DAY, 28))
        return start.isoformat()

    def month_used(self):
        """Credits THIS site has used since the plan last reset (the key may be shared with other sites)."""
        cs = self.cycle_start()
        adj = self.state.get("adjust") or {}
        extra = adj.get("used", 0) if adj.get("cycle") == cs else 0       # credits used before tracking existed
        return sum(h["used"] for h in self.state.get("history", []) if cs <= h["date"] < self.day) + self.state["used_today"] + extra

    def allowance(self):
        """What is still allowed today: the daily cap, and never more than an even share of what is left in the plan."""
        u = self.state["used_today"] - self.state.get("off_cap", 0)     # credits that count against today's cap
        if OFF_DAILY_CAP:
            # One-time run by hand that is kept off today's cap: the daily cap and the even daily share don't apply,
            # but it still counts toward the month, never goes past this site's monthly budget or the plan's balance,
            # and one such run can spend at most one day's cap.
            left = min(MONTHLY_CREDIT_LIMIT - self.month_used(), DAILY_CREDIT_LIMIT - self.run_off_cap)
            if self.state.get("remaining") is not None:
                left = min(left, int(self.state["remaining"]))
            return max(0, left)
        left_today = DAILY_CREDIT_LIMIT - u
        # this site's monthly budget, spread evenly over the days left in the cycle
        month_left = MONTHLY_CREDIT_LIMIT - self.month_used()
        site_share = (month_left + u) // self.days_to_reset() - u
        left_today = min(left_today, site_share, month_left)
        rem = self.state.get("remaining")
        if rem is not None:
            # even share of the plan: what was left at the start of today, split over the days until it resets
            share = (int(rem) + u) // self.days_to_reset() - u
            left_today = min(left_today, share, int(rem))
        return max(0, left_today)

    def spend(self, url, est, label, **params):
        if not ODDS_KEY or TIP_CHECK:
            return None
        if est > self.allowance():
            self.skipped.append(label)
            log(f"credits: skipped {label} (needs ~{est}, {self.allowance()} left today)")
            return None
        try:
            r = S.get(url, params={**params, "apiKey": ODDS_KEY}, timeout=25)
        except requests.RequestException as e:
            log(f"odds request error {label}: {e}")
            return None
        cost = int(num(r.headers.get("x-requests-last", est)))
        rem = r.headers.get("x-requests-remaining")
        self.state["used_today"] += cost
        if OFF_DAILY_CAP:
            self.state["off_cap"] = self.state.get("off_cap", 0) + cost
            self.run_off_cap += cost
        if rem is not None:
            self.state["remaining"] = int(num(rem))
        self.state["calls"].append({"time": datetime.now(ET).strftime("%I:%M %p"), "call": label + (" (off daily cap)" if OFF_DAILY_CAP and cost else ""), "cost": cost})
        if r.status_code != 200:
            log(f"odds HTTP {r.status_code} for {label}")
            return None
        try:
            return r.json()
        except ValueError:
            return None

    def save(self):
        st = self.state
        st["calls"] = st["calls"][-80:]
        hist = [h for h in st.get("history", []) if h["date"] != self.day]
        hist.insert(0, {"date": self.day, "used": st["used_today"], "limit": DAILY_CREDIT_LIMIT})
        st["history"] = hist[:60]
        st["days_to_reset"] = self.days_to_reset()
        st["month_used"] = self.month_used()
        st["month_limit"] = MONTHLY_CREDIT_LIMIT
        save(CREDITS_PATH, st, indent=1)


CREDITS = None


def load(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(path, obj, indent=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, separators=None if indent else (",", ":")), encoding="utf-8")
    tmp.replace(path)


def abbr(a):
    a = (a or "").upper()
    return ABBR_FIX.get(a, a)


def norm(name):
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def made(v):  # "3-7" -> 3
    try:
        return float(str(v).split("-")[0])
    except ValueError:
        return 0.0


def att(v):  # "3-7" -> 7
    try:
        return float(str(v).split("-")[1])
    except (ValueError, IndexError):
        return 0.0


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def rnd(x, n=1):
    return round(x + 0.0, n)


def sgn(x):
    return f"+{x:g}" if x > 0 else f"{x:g}"


# --------------------------------------------------------------- ESPN data
def scoreboard(d):
    j = get(f"{ESPN}/scoreboard", dates=d.strftime("%Y%m%d"), limit=50)
    return (j or {}).get("events") if j is not None else None


def parse_lines(comp, home):
    o = (comp.get("odds") or [None])[0]
    if not o:
        return None
    details = (o.get("details") or "").strip()
    spread = None
    if details.upper() in ("EVEN", "PK", "PICK"):
        spread = 0.0
    else:
        m = re.match(r"([A-Za-z]{2,4})\s+([+-]?\d+(?:\.\d+)?)", details)
        if m:
            val = float(m.group(2))
            spread = val if abbr(m.group(1)) == home else -val
    total = o.get("overUnder")
    if spread is None or total is None:
        return None

    def ml(side):
        v = ((o.get(side) or {}).get("moneyLine"))
        if v is None:   # newer ESPN shape: odds.moneyline.home.close.odds
            mk = (o.get("moneyline") or {}).get("home" if side == "homeTeamOdds" else "away") or {}
            v = (mk.get("close") or {}).get("odds") or (mk.get("open") or {}).get("odds")
        if v is None:
            return "N/A"
        v = str(v)
        return v if v.startswith(("+", "-")) or v == "EVEN" else (f"+{v}" if num(v) > 0 else v)
    return {"spread": sgn(spread), "total": float(total),
            "ml_away": ml("awayTeamOdds"), "ml_home": ml("homeTeamOdds"),
            "provider": (o.get("provider") or {}).get("name", "")}


def parse_event(ev):
    comp = ev["competitions"][0]
    t = {c["homeAway"]: c for c in comp["competitors"]}
    away, home = abbr(t["away"]["team"]["abbreviation"]), abbr(t["home"]["team"]["abbreviation"])
    state = ev["status"]["type"].get("state")
    status = {"post": "Final", "in": "Live"}.get(state, "Upcoming")
    dt = datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(ET)
    g = {"id": f"{away}@{home}", "event_id": str(ev["id"]), "date": dt.date().isoformat(),
         "time": dt.strftime("%I:%M %p ET").lstrip("0"), "away": away, "home": home,
         "status": status, "names": {away: t["away"]["team"].get("displayName", ""),
                                     home: t["home"]["team"].get("displayName", "")}}
    if status != "Upcoming":
        g["score"] = {"away": int(num(t["away"].get("score"))), "home": int(num(t["home"].get("score")))}
    g["_lines"] = parse_lines(comp, home)
    return g


def parse_box(summary):
    rows = []
    for tm in (summary.get("boxscore") or {}).get("players", []):
        team = abbr(tm["team"].get("abbreviation"))
        for blk in tm.get("statistics", []):
            labels = blk.get("labels") or blk.get("names") or []
            for a in blk.get("athletes", []):
                vals = a.get("stats") or []
                if a.get("didNotPlay") or len(vals) != len(labels):
                    continue
                r = dict(zip(labels, vals))
                mins = num(r.get("MIN"))
                if mins <= 0:
                    continue
                rows.append({"n": a["athlete"]["displayName"], "t": team, "min": mins, "st": bool(a.get("starter")),
                             "pos": ((a["athlete"].get("position") or {}).get("abbreviation") or "")[:1],
                             "pts": num(r.get("PTS")), "reb": num(r.get("REB")), "ast": num(r.get("AST")),
                             "tpm": made(r.get("3PT")), "stl": num(r.get("STL")), "blk": num(r.get("BLK")),
                             "fgm": made(r.get("FG")), "fga": att(r.get("FG")), "tpa": att(r.get("3PT")),
                             "ftm": made(r.get("FT")), "fta": att(r.get("FT")), "to": num(r.get("TO")),
                             "oreb": num(r.get("OREB")), "dreb": num(r.get("DREB")), "pf": num(r.get("PF")),
                             "pm": num(str(r.get("+/-", 0)).replace("+", ""))})
    return rows


def ingest(plog, today):
    """Pull any finished games we have not logged yet."""
    start = SEASON_START
    if plog.get("through"):
        start = max(SEASON_START, date.fromisoformat(plog["through"]) - timedelta(days=2))
    d, new = start, 0
    while d <= today:
        evs = scoreboard(d)
        if evs is None:
            log(f"scoreboard failed for {d}; will retry next run")
            break
        for ev in evs:
            g = parse_event(ev)
            if g["status"] != "Final" or g["event_id"] in plog["games"]:
                continue
            box = get(f"{ESPN}/summary", event=g["event_id"])
            players = parse_box(box) if box else []
            if not players:
                continue
            plog["games"][g["event_id"]] = {
                "date": g["date"], "away": g["away"], "home": g["home"],
                "away_pts": g["score"]["away"], "home_pts": g["score"]["home"], "players": players}
            new += 1
        plog["through"] = d.isoformat()
        d += timedelta(days=1)
    log(f"ingested {new} new finished games; log holds {len(plog['games'])}")
    # Games logged before starters were saved: re-read their box scores (free ESPN calls), up to 120 per run,
    # newest first, so starter / bench roles are known for every game within a few runs.
    todo = sorted((e for e, g in plog["games"].items() if g["players"] and "st" not in g["players"][0]),
                  key=lambda e: plog["games"][e]["date"], reverse=True)[:120]
    fixed = 0
    for eid in todo:
        box = get(f"{ESPN}/summary", event=eid)
        st = {(norm(r["n"]), r["t"]): r["st"] for r in (parse_box(box) if box else [])}
        if not st:
            continue
        for r in plog["games"][eid]["players"]:
            r["st"] = st.get((norm(r["n"]), r["t"]), False)
        fixed += 1
    if todo:
        log(f"starter roles: backfilled {fixed} of {len(todo)} older games this run")


# ------------------------------------------------------------------- model
def team_ratings(plog):
    """Shrunk offense/defense per team from finished games."""
    rows = {}
    allpts = []
    for g in sorted(plog["games"].values(), key=lambda x: x["date"]):
        rows.setdefault(g["home"], []).append((g["home_pts"], g["away_pts"]))
        rows.setdefault(g["away"], []).append((g["away_pts"], g["home_pts"]))
        allpts += [g["home_pts"], g["away_pts"]]
    lg = sum(allpts) / len(allpts) if allpts else 114.0
    out = {}
    for t, r in rows.items():
        n = len(r)
        out[t] = {"off": (sum(a for a, _ in r) + SHRINK_K * lg) / (n + SHRINK_K),
                  "def": (sum(b for _, b in r) + SHRINK_K * lg) / (n + SHRINK_K), "n": n}
    return out, lg


def model_game(g, ratings, lg):
    h = ratings.get(g["home"], {"off": lg, "def": lg})
    a = ratings.get(g["away"], {"off": lg, "def": lg})
    home_pts = (h["off"] + a["def"]) / 2 + HFA / 2
    away_pts = (a["off"] + h["def"]) / 2 - HFA / 2
    margin = home_pts - away_pts                      # home perspective
    p_home = phi(margin / GAME_SD)
    return {"spread": rnd(-margin), "total": rnd(home_pts + away_pts),
            "ml_home": rnd(p_home, 2), "ml_away": rnd(1 - p_home, 2)}


def _plays(r):
    """Plays a player used: shots, trips to the line and turnovers."""
    return r.get("fga", 0) + 0.44 * r.get("fta", 0) + r.get("to", 0)


def player_index(plog):
    """Every player's games, oldest first. Each row also gets usg: usage rate, the share of his team's plays he
    used while he was on the floor (FGA + 0.44 FTA + TO), the standard box-score usage formula."""
    idx = {}
    for g in sorted(plog["games"].values(), key=lambda x: x["date"]):
        tot = {}
        for p in g["players"]:
            t = tot.setdefault(p["t"], {"min": 0.0, "plays": 0.0, "miss": 0.0, "fgm": 0.0})
            t["min"] += p["min"]; t["plays"] += _plays(p)
            t["miss"] += p.get("fga", 0) - p.get("fgm", 0) + 0.25 * (p.get("fta", 0) - p.get("ftm", 0))
            t["fgm"] += p.get("fgm", 0)
        for p in g["players"]:
            home = p["t"] == g["home"]
            T = tot[p["t"]]
            O = next((v for k, v in tot.items() if k != p["t"]), {"miss": 0.0})
            share = p["min"] / (T["min"] / 5) if T["min"] > 0 else 0.0          # share of the game he was on the floor
            usg = rnd(100 * _plays(p) / (share * T["plays"]), 1) if share > 0 and T["plays"] > 0 else 0.0
            # chances from the box score: rebounds available while he was on the floor (both teams' misses) and
            # teammates' made shots while he was on the floor (each one a possible assist)
            rch = rnd((T["miss"] + O["miss"]) * share, 1)
            ach = rnd(max(0.0, T["fgm"] - p.get("fgm", 0)) * share, 1)
            idx.setdefault(norm(p["n"]), []).append({**p, "date": g["date"], "home": home, "usg": usg, "rch": rch, "ach": ach,
                                                     "opp": g["away"] if home else g["home"]})
    return idx


def box_chances(games):
    """Rebound and assist chances from box scores (works anywhere, unlike the NBA's tracking site).
    Per-minute rate = his chances per minute (last 10, newest weighted most) x how often he converts them
    (last 15, pulled toward his season so a hot or cold week doesn't swing it). Returns ({"reb","ast"}, notes, trends)."""
    rs = [g for g in games if g["min"] >= 5 and g.get("rch") is not None][::-1]
    if len(rs) < 8:
        return {}, [], {}
    out, notes, trend = {}, [], {}
    for k, ch, lbl in (("reb", "rch", "rebound chances"), ("ast", "ach", "assist chances")):
        tot_ch = sum(r[ch] for r in rs)
        if tot_ch <= 0:
            continue
        season = sum(r[k] for r in rs) / tot_ch
        c15 = sum(r[ch] for r in rs[:15])
        conv = (sum(r[k] for r in rs[:15]) + 60 * season) / (c15 + 60)
        per_min = wmean([r[ch] / r["min"] for r in rs[:10]], 0.85)
        out[k] = per_min * conv
        l10 = sum(r[ch] for r in rs[:10]) / len(rs[:10]); szn = tot_ch / len(rs)
        trend[k] = rnd((l10 - szn) / szn, 3) if szn else 0.0
        notes.append(f"{l10:.1f} {lbl} a game over his last 10 (season {szn:.1f}); turns {conv * 100:.0f}% into {'rebounds' if k == 'reb' else 'assists'}")
    return out, notes, trend


def role_shift(rs):
    """+1 = moved into the starting lineup (started his last game, came off the bench in most before it),
    -1 = moved to the bench, 0 = no change or unknown. rs is newest first."""
    if not rs or "st" not in rs[0]:
        return 0
    prev = [r["st"] for r in rs[1:11] if "st" in r]
    if len(prev) < 3:
        return 0
    share = sum(prev) / len(prev)
    return 1 if rs[0]["st"] and share < 0.5 else -1 if not rs[0]["st"] and share >= 0.5 else 0


def usage_trend(rs):
    """Usage over his last 5 games minus his last 15, in tens of points (+0.3 = 3 points more usage lately)."""
    u = [r.get("usg", 0) for r in rs if r.get("min", 0) >= 10]
    if len(u) < 6:
        return 0.0
    return rnd((sum(u[:5]) / 5 - sum(u[:15]) / len(u[:15])) / 10, 3)


def wmean(vals, decay):
    w = [decay ** i for i in range(len(vals))]
    return sum(v * x for v, x in zip(vals, w)) / sum(w)


DEF_STATS = ("pts", "reb", "ast", "tpm", "stl", "blk")
DEF_CAP = 0.10       # opponent defense can move a stat by at most +/-10%
PACE_CAP = 0.05      # expected game pace can move a stat by at most +/-5%
MATCHUP_CAP = 0.12   # combined matchup cap (tonight's opponent and the defenses already faced, together)
POS_SHRINK_K = 20    # position-level defense is noisier than team-level, so it is pulled harder toward average
STAT_KEY = {"PTS": "pts", "REB": "reb", "AST": "ast", "3PM": "tpm", "BLK": "blk", "STL": "stl"}


def _poss(rows):
    return sum(r.get("fga", 0) - r.get("oreb", 0) + r.get("to", 0) + 0.44 * r.get("fta", 0) for r in rows)


def _clamp(x, cap):
    return min(1 + cap, max(1 - cap, x))


POS_PATH = ROOT / "data" / "positions.json"
ESPN_TEAM = {"GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh"}
USAGE_KEEP = 0.5     # share of a missing teammate's leftover production that the rest of the roster picks up
INJ_CAP = 0.20       # injury boost can raise a stat by at most +20%


def refresh_positions(today):
    """G/F/C for every player from ESPN team rosters (free, no Odds API). Once a day; keeps the old map on failure."""
    cur = load(POS_PATH, {"pos": {}})
    if cur.get("updated") == today.isoformat() and cur.get("pos") and cur.get("ids"):
        return cur["pos"]
    pos, ids, ok = dict(cur.get("pos", {})), dict(cur.get("ids", {})), 0
    for t in TEAM_NAMES:
        j = get(f"{ESPN}/teams/{ESPN_TEAM.get(t, t.lower())}/roster")
        if not j:
            continue
        ok += 1
        for a in j.get("athletes", []):
            if a.get("id") and a.get("displayName"):
                ids[a["displayName"]] = str(a["id"])          # ESPN athlete id, for head-to-head game logs
            p = ((a.get("position") or {}).get("abbreviation") or "")[:1]
            if p in ("G", "F", "C"):
                pos[a["displayName"]] = p
    if ok:
        save(POS_PATH, {"note": "Player positions (G/F/C) from ESPN team rosters. Refreshed automatically each day.",
                        "updated": today.isoformat(), "pos": dict(sorted(pos.items())), "ids": dict(sorted(ids.items()))}, indent=0)
    log(f"positions: {len(pos)} players ({ok}/30 rosters refreshed)")
    return pos


H2H_PATH = ROOT / "data" / "h2h.json"
ESPN_ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
H2H_GAMES = 8


def h2h_games(name, opp, ids, cache, today):
    """A player's last H2H_GAMES games against `opp`, this season and up to three before it, from ESPN game logs
    (free, no Odds API). Cached per player and opponent for the day."""
    key = f"{name}|{opp}"
    hit = cache.get(key)
    if hit and hit.get("date") == today.isoformat():
        return hit["games"]
    aid = ids.get(name)
    if not aid:
        return (hit or {}).get("games")        # no ESPN id for this name: unknown, not "never played them"
    end_year = int(SEASON[:4]) + 1
    games = []
    for yr in range(end_year, end_year - 4, -1):
        j = get(f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{aid}/gamelog", season=yr)
        if not j:
            continue
        labels, ev = j.get("labels") or [], j.get("events") or {}
        col = lambda st, lab: st[labels.index(lab)] if lab in labels and labels.index(lab) < len(st) else None
        rows = []
        for stype in j.get("seasonTypes") or []:
            if "Preseason" in (stype.get("displayName") or ""):
                continue
            for cat in stype.get("categories") or []:
                for e in cat.get("events") or []:
                    meta = ev.get(str(e.get("eventId"))) or {}
                    o = (meta.get("opponent") or {}).get("abbreviation", "")
                    if ESPN_ABBR.get(o, o) != opp:
                        continue
                    st = e.get("stats") or []
                    try:
                        three = col(st, "3PT")
                        gd = meta.get("gameDate") or ""
                        try:
                            gd = datetime.fromisoformat(gd.replace("Z", "+00:00")).astimezone(ET).date().isoformat()
                        except ValueError:
                            gd = gd[:10]
                        rows.append({"date": gd, "season": stype.get("displayName", ""),
                                     "home": meta.get("atVs") == "vs", "min": num(col(st, "MIN")),
                                     "pts": num(col(st, "PTS")), "reb": num(col(st, "REB")), "ast": num(col(st, "AST")),
                                     "stl": num(col(st, "STL")), "blk": num(col(st, "BLK")),
                                     "tpm": num(three.split("-")[0]) if three else 0.0})
                    except (ValueError, TypeError, AttributeError):
                        continue
        games += sorted(rows, key=lambda r: r["date"], reverse=True)
        if len(games) >= H2H_GAMES:
            break
    games = [g for g in games if g["min"] and g["min"] > 0][:H2H_GAMES]
    cache[key] = {"date": today.isoformat(), "games": games}
    return games


def build_h2h(picks, today):
    """Head-to-head history for every player in today's Pick of the Day, ladder step and alt-line ladders."""
    ids = load(POS_PATH, {}).get("ids", {})
    cache = load(H2H_PATH, {})
    out = {}
    for name, opp in picks:
        if name and opp and f"{name}|{opp}" not in out:
            res = h2h_games(name, opp, ids, cache, today)
            if res is not None:
                out[f"{name}|{opp}"] = res
    keep = {k: v for k, v in cache.items() if v.get("date", "") >= (today - timedelta(days=7)).isoformat()}
    save(H2H_PATH, keep, indent=0)
    log(f"head-to-head: {len(out)} player matchups, {sum(1 for v in out.values() if v)} with past games")
    return out


def team_defense(plog, pos=None):
    """What each team allows in every prop stat, from ESPN box scores already saved in data/player_log.json
    (no API calls). Team level: per 100 possessions. By position (G/F/C): per minute played by opposing
    players at that position, with the team's pace taken out so it is not counted twice. Everything is shrunk
    toward league average (SHRINK_K pseudo-games) so a few odd games cannot swing it."""
    P = {norm(k): v for k, v in (pos or {}).items()}
    agg, lg, lg_poss, n = {}, {k: 0.0 for k in DEF_STATS}, 0.0, 0
    lgp = {q: {"min": 0.0, **{k: 0.0 for k in DEF_STATS}} for q in "GFC"}
    for g in plog["games"].values():
        h, a = g["home"], g["away"]
        by = {t: [p for p in g["players"] if p["t"] == t] for t in (h, a)}
        if not by[h] or not by[a]:
            continue
        gp = (_poss(by[h]) + _poss(by[a])) / 2
        if gp <= 50:
            continue
        for t, o in ((h, a), (a, h)):
            r = agg.setdefault(t, {"n": 0, "poss": 0.0, **{k: 0.0 for k in DEF_STATS},
                                   "bypos": {q: {"min": 0.0, **{k: 0.0 for k in DEF_STATS}} for q in "GFC"}})
            r["n"] += 1
            r["poss"] += gp
            for k in DEF_STATS:
                v = sum(p.get(k, 0) for p in by[o])
                r[k] += v
                lg[k] += v
            for p in by[o]:
                q = P.get(norm(p["n"]))
                if not q:
                    continue
                for tgt in (r["bypos"][q], lgp[q]):
                    tgt["min"] += p["min"]
                    for k in DEF_STATS:
                        tgt[k] += p.get(k, 0)
        lg_poss += 2 * gp
        n += 2
    if not n:
        return {"teams": {}, "pace": 100.0}
    lg_pace = lg_poss / n
    rate = {k: lg[k] / lg_poss for k in DEF_STATS}            # league stat per possession
    out = {}
    for t, r in agg.items():
        poss = r["poss"] + SHRINK_K * lg_pace
        pace = (r["poss"] + SHRINK_K * lg_pace) / (r["n"] + SHRINK_K)
        row = {"n": r["n"], "pace": pace,
               **{k: ((r[k] + SHRINK_K * lg_pace * rate[k]) / poss) / rate[k] if rate[k] else 1.0 for k in DEF_STATS}}
        row["pos"] = {}
        for q in "GFC":
            L, R = lgp[q], r["bypos"][q]
            if not L["min"]:
                continue
            shr = POS_SHRINK_K * L["min"] / n                    # pseudo-minutes: K games of a typical team
            row["pos"][q] = {k: (((R[k] + shr * L[k] / L["min"]) / (R["min"] + shr)) / (L[k] / L["min"]) / (pace / lg_pace))
                             if L[k] else 1.0 for k in DEF_STATS}
        out[t] = row
    return {"teams": out, "pace": lg_pace, "positions": P}


def matchup_factors(dfn, team, opp, name=None):
    """{stat_key: multiplier} for a player on `team` facing `opp`: opponent defense (vs his position when known)
    x expected game pace."""
    T = dfn.get("teams", {})
    lg_pace = dfn.get("pace", 100.0)
    if opp not in T:
        return {k: 1.0 for k in DEF_STATS}
    tp = T.get(team, {}).get("pace", lg_pace)
    pace_f = _clamp((tp + T[opp]["pace"] - lg_pace) / tp, PACE_CAP)   # player's own rate already reflects his team's pace
    q = dfn.get("positions", {}).get(norm(name)) if name else None
    d = T[opp]["pos"].get(q) if q and T[opp].get("pos") else None
    return {k: _clamp(_clamp((d or T[opp])[k], DEF_CAP) * pace_f, MATCHUP_CAP) for k in DEF_STATS}


def injury_boosts(idx, injuries, pos=None):
    """Teammate injury boost. For every rotation player listed OUT, hand his minutes to healthy teammates
    (same position first), then hand USAGE_KEEP of whatever production those extra minutes do not replace
    (shots, rebounds, assists) to teammates in proportion to how much of that stat they already produce.
    Each boost is scaled by how often the injured player actually played in the teammate's recent games, so an
    absence that is already baked into the recent numbers is not counted twice. Uses saved box scores only."""
    P = {norm(k): v for k, v in (pos or {}).items()}
    out_by_team = {}
    for i in injuries:
        if i.get("status", "").lower() == "out":
            out_by_team.setdefault(i["team"], set()).add(norm(i["player"]))
    boosts = {}
    for team, outs in out_by_team.items():
        # team's recent games, newest first
        dates = sorted({r["date"] for rows in idx.values() for r in rows if r["t"] == team}, reverse=True)[:10]
        if len(dates) < 3:
            continue
        roster = {}
        for key, rows in idx.items():
            mine = [r for r in rows if r["t"] == team and r["date"] in dates and r["min"] >= 5]
            if mine:
                roster[key] = mine
        missing = []
        for o in outs:
            rows = roster.get(o)
            if not rows or len(rows) < 2:
                continue
            m = sum(r["min"] for r in rows) / len(rows)
            if m < 12:
                continue
            missing.append({"key": o, "name": rows[-1]["n"], "min": m, "dates": {r["date"] for r in rows},
                            "pg": {k: sum(r[k] for r in rows) / len(rows) for k in DEF_STATS}, "pos": P.get(o)})
        if not missing:
            continue
        active = {}
        for key, rows in roster.items():
            if key in outs or not any(r["date"] in dates[:5] for r in rows):
                continue
            m = sum(r["min"] for r in rows) / len(rows)
            if m < 10:
                continue
            tm = sum(r["min"] for r in rows)
            active[key] = {"min": m, "rate": {k: sum(r[k] for r in rows) / tm for k in DEF_STATS},
                           "pg": {k: sum(r[k] for r in rows) / len(rows) for k in DEF_STATS}, "pos": P.get(key),
                           "dates": [r["date"] for r in rows][-10:]}
        if not active:
            continue
        for O in missing:
            w = {b: a["min"] * (2.0 if O["pos"] and a["pos"] == O["pos"] else 1.0) for b, a in active.items()}
            W = sum(w.values())
            xmin = {b: O["min"] * w[b] / W for b in active}
            for b in active:                                       # nobody goes past 38 minutes or +8
                xmin[b] = max(0.0, min(xmin[b], 8.0, 38.0 - active[b]["min"]))
            for k in DEF_STATS:
                gap = max(0.0, O["pg"][k] - sum(xmin[b] * active[b]["rate"][k] for b in active)) * USAGE_KEEP
                tot = sum(a["pg"][k] for a in active.values())
                for b, a in active.items():
                    avail = sum(1 for d in a["dates"] if d in O["dates"]) / len(a["dates"])   # how often they shared the floor
                    if avail <= 0:
                        continue
                    B = boosts.setdefault(b, {"min": 0.0, "add": {x: 0.0 for x in DEF_STATS}, "out": []})
                    if k == DEF_STATS[0]:
                        B["min"] += xmin[b] * avail
                        B["out"].append(O["name"])
                    if tot:
                        B["add"][k] += gap * a["pg"][k] / tot * avail
    return boosts


SCHED_CAP = 0.05     # blowout risk + rest together can move a projection by at most +/-5%


def schedule_factor(mins, spread, rest, opp_rest):
    """Small, capped nudge for game script and fatigue. Returns (multiplier, [notes]).
    Blowout risk: past an 8-point spread, heavy-minute starters lose a little playing time (up to -4% at a
    16+ point spread) and deep bench players gain a little (up to +3%). Rest: own team on a back-to-back -3%,
    3+ days off +1%; opponent on a back-to-back +1.5% (tired defense)."""
    f, notes = 1.0, []
    if spread is not None:
        excess = max(0.0, abs(spread) - 8.0)
        if excess and mins >= 28:
            d = min(4.0, excess * 0.5)
            f *= 1 - d / 100
            notes.append(f"blowout risk ({abs(spread):g}-pt spread) -{d:g}%")
        elif excess and mins < 22:
            d = min(3.0, excess * 0.4)
            f *= 1 + d / 100
            notes.append(f"blowout minutes ({abs(spread):g}-pt spread) +{d:g}%")
    if rest == 0:
        f *= 0.97
        notes.append("back-to-back -3%")
    elif rest is not None and rest >= 3:
        f *= 1.01
        notes.append(f"{rest} days rest +1%")
    if opp_rest == 0:
        f *= 1.015
        notes.append("opponent on a back-to-back +1.5%")
    return _clamp(f, SCHED_CAP), notes


def project_player(games, dfn=None, opp=None, boost=None, sched=None):
    """games: chronological list of box-score rows. Returns {stat: projection} or None.

    Base = recent per-minute rate x projected minutes. With `dfn` (team_defense) and `opp`, the base rate is
    first neutralised for the defenses the player already faced, then scaled to tonight's opponent (by his
    position when known) and the expected pace of this game. `boost` (injury_boosts) adds minutes and usage
    when teammates are out. `sched` = {"spread", "rest", "opp_rest"} applies schedule_factor (blowout risk, rest).
    `_matchup` / `_injury` / `_sched` hold the % change from each."""
    recent = [g for g in games if g["min"] >= 5][-10:][::-1]   # newest first
    if len(recent) < 3:
        return None
    mins = wmean([g["min"] for g in recent[:8]], 0.85)
    # Starter shift: if he just moved into (or out of) the starting lineup, his minutes follow his new role. Use
    # his minutes in games in that role (or his last game if it's his first), half and half with the usual average.
    shift = role_shift(recent)
    role_note = None
    if shift:
        same = [g["min"] for g in recent if g.get("st") == recent[0]["st"]]
        role_min = wmean(same[:8], 0.85) if len(same) >= 2 else recent[0]["min"]
        new = 0.5 * mins + 0.5 * role_min
        role_note = (f"{'Moved into the starting lineup' if shift > 0 else 'Moved to the bench'} last game: "
                     f"projected {new:.0f} minutes (was averaging {mins:.0f})")
        mins = new
    if mins < 12:
        return None
    tot_min = sum(g["min"] for g in recent)
    rate = {k: sum(g[k] for g in recent) / tot_min for k in DEF_STATS}
    # Usage: points per minute = plays used per minute (his usage, newest games weighted most) x points per play
    # (his efficiency over the last 10, steadier). Catches a usage jump or drop before it fully shows in his scoring.
    plays_pm = wmean([_plays(g) / g["min"] for g in recent[:8]], 0.85)
    tot_plays = sum(_plays(g) for g in recent)
    if tot_plays > 0 and plays_pm > 0:
        usage_pts = plays_pm * sum(g["pts"] for g in recent) / tot_plays
        rate["pts"] = min(rate["pts"] * 1.12, max(rate["pts"] * 0.88, 0.5 * rate["pts"] + 0.5 * usage_pts))
    usg_note = None
    u = [g.get("usg") for g in recent if g.get("usg")]
    if len(u) >= 5:
        usg_note = f"Usage {sum(u[:5]) / 5:.0f}% over the last 5 ({sum(u) / len(u):.0f}% over the last {len(u)})"
    # Tracking: blend in the assists and rebounds his chances (potential assists, rebound chances) point to.
    trk, trk_notes = tracking_rates(recent[0]["n"])
    if not trk:
        trk, trk_notes, _ = box_chances(games)
    for k in ("ast", "reb"):
        if k in trk and rate[k] > 0:
            rate[k] = min(rate[k] * (1 + TRACK_CAP), max(rate[k] * (1 - TRACK_CAP), (1 - TRACK_BLEND) * rate[k] + TRACK_BLEND * trk[k]))
    mx = {k: 1.0 for k in DEF_STATS}
    name = recent[0]["n"]
    if dfn and opp:
        team = recent[0]["t"]
        mx = matchup_factors(dfn, team, opp, name)
        faced = {k: sum(g["min"] * matchup_factors(dfn, g["t"], g.get("opp"), name)[k] for g in recent) / tot_min
                 for k in DEF_STATS}
        # the whole matchup move (tonight vs the defenses already faced) stays within MATCHUP_CAP
        net = {k: _clamp(mx[k] / (faced[k] or 1), MATCHUP_CAP) for k in DEF_STATS}
        mx = {k: net[k] for k in DEF_STATS}
    xm = min((boost or {}).get("min", 0.0), max(0.0, 38.0 - mins))
    add = (boost or {}).get("add", {})
    base = {k: rate[k] * mins for k in DEF_STATS}
    inj = {k: min(xm * rate[k] + add.get(k, 0.0), base[k] * INJ_CAP) for k in DEF_STATS}
    raw = {s: rate[k] * mins for s, k in STAT_KEY.items()}           # before matchup (so _matchup is matchup only)
    mid = {s: base[k] * mx[k] for s, k in STAT_KEY.items()}           # matchup only
    sf, snotes = schedule_factor(mins, sched.get("spread"), sched.get("rest"), sched.get("opp_rest")) if sched else (1.0, [])
    p = {s: (base[k] + inj[k]) * mx[k] * sf for s, k in STAT_KEY.items()}  # matchup + injuries + schedule
    for combo, parts in (("PRA", ("PTS", "REB", "AST")), ("PR", ("PTS", "REB")), ("PA", ("PTS", "AST")), ("RA", ("REB", "AST"))):
        for d in (p, raw, mid):
            d[combo] = sum(d[x] for x in parts)
    out = {k: rnd(v) for k, v in p.items()}
    out["_matchup"] = {k: rnd((mid[k] / raw[k] - 1) * 100, 1) if raw[k] else 0.0 for k in p}
    out["_injury"] = {k: rnd(((p[k] / sf) / mid[k] - 1) * 100, 1) if mid[k] else 0.0 for k in p}
    out["_sched"] = rnd((sf - 1) * 100, 1)
    out["_sched_notes"] = snotes
    out["_role"] = role_note
    out["_usage"] = usg_note
    out["_tracking"] = trk_notes
    return out


def project_player_classic(games, dfn=None, opp=None, boost=None, sched=None):
    """The projection exactly as it was before usage, tracking and starter shifts were added. Used only to
    build the alt-line chances the Alt Parlay picks from, so the Alt Parlay keeps picking exactly as before.

    games: chronological list of box-score rows. Returns {stat: projection} or None.

    Base = recent per-minute rate x projected minutes. With `dfn` (team_defense) and `opp`, the base rate is
    first neutralised for the defenses the player already faced, then scaled to tonight's opponent (by his
    position when known) and the expected pace of this game. `boost` (injury_boosts) adds minutes and usage
    when teammates are out. `sched` = {"spread", "rest", "opp_rest"} applies schedule_factor (blowout risk, rest).
    `_matchup` / `_injury` / `_sched` hold the % change from each."""
    recent = [g for g in games if g["min"] >= 5][-10:][::-1]   # newest first
    if len(recent) < 3:
        return None
    mins = wmean([g["min"] for g in recent[:8]], 0.85)
    if mins < 12:
        return None
    tot_min = sum(g["min"] for g in recent)
    rate = {k: sum(g[k] for g in recent) / tot_min for k in DEF_STATS}
    mx = {k: 1.0 for k in DEF_STATS}
    name = recent[0]["n"]
    if dfn and opp:
        team = recent[0]["t"]
        mx = matchup_factors(dfn, team, opp, name)
        faced = {k: sum(g["min"] * matchup_factors(dfn, g["t"], g.get("opp"), name)[k] for g in recent) / tot_min
                 for k in DEF_STATS}
        # the whole matchup move (tonight vs the defenses already faced) stays within MATCHUP_CAP
        net = {k: _clamp(mx[k] / (faced[k] or 1), MATCHUP_CAP) for k in DEF_STATS}
        mx = {k: net[k] for k in DEF_STATS}
    xm = min((boost or {}).get("min", 0.0), max(0.0, 38.0 - mins))
    add = (boost or {}).get("add", {})
    base = {k: rate[k] * mins for k in DEF_STATS}
    inj = {k: min(xm * rate[k] + add.get(k, 0.0), base[k] * INJ_CAP) for k in DEF_STATS}
    raw = {s: sum(g[k] for g in recent) / tot_min * mins for s, k in STAT_KEY.items()}
    mid = {s: base[k] * mx[k] for s, k in STAT_KEY.items()}           # matchup only
    sf, snotes = schedule_factor(mins, sched.get("spread"), sched.get("rest"), sched.get("opp_rest")) if sched else (1.0, [])
    p = {s: (base[k] + inj[k]) * mx[k] * sf for s, k in STAT_KEY.items()}  # matchup + injuries + schedule
    for combo, parts in (("PRA", ("PTS", "REB", "AST")), ("PR", ("PTS", "REB")), ("PA", ("PTS", "AST")), ("RA", ("REB", "AST"))):
        for d in (p, raw, mid):
            d[combo] = sum(d[x] for x in parts)
    out = {k: rnd(v) for k, v in p.items()}
    out["_matchup"] = {k: rnd((mid[k] / raw[k] - 1) * 100, 1) if raw[k] else 0.0 for k in p}
    out["_injury"] = {k: rnd(((p[k] / sf) / mid[k] - 1) * 100, 1) if mid[k] else 0.0 for k in p}
    out["_sched"] = rnd((sf - 1) * 100, 1)
    out["_sched_notes"] = snotes
    return out


def odds_props(slate, plog_idx):
    """DraftKings player-prop lines via the-odds-api.com. Returns {event_id: [(player, stat, line)]}."""
    if not ODDS_KEY:
        return {}
    evs = CREDITS.spend(f"{ODDS}/events", 0, "event list")
    if not evs:
        return {}
    name_to_abbr = {}
    for g in slate:
        for ab, nm in g["names"].items():
            name_to_abbr[NAME_FIX.get(nm, nm)] = ab
    by_pair = {}
    for e in evs:
        h, a = name_to_abbr.get(NAME_FIX.get(e["home_team"], e["home_team"])), name_to_abbr.get(NAME_FIX.get(e["away_team"], e["away_team"]))
        if h and a:
            by_pair[(a, h)] = e["id"]
    out, used = {}, 0
    for g in slate:
        oid = by_pair.get((g["away"], g["home"]))
        if not oid or used >= MAX_PROP_EVENTS:
            continue
        used += 1
        j = CREDITS.spend(f"{ODDS}/events/{oid}/odds", len(PROP_MARKETS), f"props {g['away']}@{g['home']}",
                          bookmakers=",".join(BOOKS), markets=",".join(PROP_MARKETS), oddsFormat="american")
        found, others = {}, []
        for bk in (j or {}).get("bookmakers", []):
            for m in bk.get("markets", []):
                stat = PROP_MARKETS.get(m["key"])
                if not stat:
                    continue
                for o in m.get("outcomes", []):
                    if o.get("point") is None or o.get("name") not in ("Over", "Under"):
                        continue
                    if bk.get("key") != "draftkings":
                        others.append((bk.get("key"), (o.get("description", ""), stat), float(o["point"]), o["name"], o.get("price")))
                        continue
                    key = (o.get("description", ""), stat)
                    row = found.setdefault(key, {"line": float(o["point"]), "over": None, "under": None})
                    if float(o["point"]) != row["line"]:
                        continue                      # keep the main (first) line only
                    row["over" if o["name"] == "Over" else "under"] = o.get("price")
        # best price across books, at DraftKings' line only (a different line is a different bet)
        for book, key, pt, side, px in others:
            row = found.get(key)
            if not row or pt != row["line"] or px is None:
                continue
            row.setdefault("books", {}).setdefault(book, [None, None])[0 if side == "Over" else 1] = px
            k = "best_over" if side == "Over" else "best_under"
            cur = row.get(k) or ([row["over" if side == "Over" else "under"], "draftkings"] if row["over" if side == "Over" else "under"] is not None else None)
            if cur is None or px > cur[0]:
                row[k] = [px, book]
        out[g["event_id"]] = [(pl, st, r["line"], r["over"], r["under"],
                               {**{k: r[k] for k in ("best_over", "best_under") if r.get(k) and r[k][1] != "draftkings"},
                                "books": {**(r.get("books") or {}), "draftkings": [r["over"], r["under"]]}})
                              for (pl, st), r in found.items() if r["over"] is not None or r["under"] is not None]
    return out


def odds_game_lines():
    """DraftKings spread/total/moneyline for every NBA game in one call. {(away_name, home_name): lines}"""
    if not ODDS_KEY:
        return {}
    j = CREDITS.spend(f"{ODDS}/odds", 3, "game lines", bookmakers="draftkings",
                      markets="h2h,spreads,totals", oddsFormat="american")
    out = {}
    for e in j or []:
        h, a = NAME_FIX.get(e["home_team"], e["home_team"]), NAME_FIX.get(e["away_team"], e["away_team"])
        row = {}
        for bk in e.get("bookmakers", []):
            for m in bk.get("markets", []):
                oc = {o.get("name"): o for o in m.get("outcomes", [])}
                if m["key"] == "spreads" and e["home_team"] in oc and oc[e["home_team"]].get("point") is not None:
                    row["spread"] = sgn(float(oc[e["home_team"]]["point"]))
                    row["spread_px_home"] = oc[e["home_team"]].get("price")
                    row["spread_px_away"] = (oc.get(e["away_team"]) or {}).get("price")
                elif m["key"] == "totals" and "Over" in oc and oc["Over"].get("point") is not None:
                    row["total"] = float(oc["Over"]["point"])
                    row["over_px"] = oc["Over"].get("price")
                    row["under_px"] = (oc.get("Under") or {}).get("price")
                elif m["key"] == "h2h":
                    fmt = lambda v: "N/A" if v is None else (f"+{v}" if v > 0 else str(v))
                    row["ml_home"] = fmt((oc.get(e["home_team"]) or {}).get("price"))
                    row["ml_away"] = fmt((oc.get(e["away_team"]) or {}).get("price"))
        if "spread" in row and "total" in row:
            row.setdefault("ml_home", "N/A"); row.setdefault("ml_away", "N/A")
            out[(a, h)] = row
    return out


def fetch_standings():
    j = get("https://site.api.espn.com/apis/v2/sports/basketball/nba/standings")
    if not j:
        return None
    confs = []
    for c in j.get("children", []):
        rows = []
        for e in (c.get("standings") or {}).get("entries", []):
            st = {s.get("name"): s for s in e.get("stats", [])}
            dv = lambda k: (st.get(k) or {}).get("displayValue", "")
            rows.append({"team": abbr(e["team"].get("abbreviation")), "name": e["team"].get("displayName", ""),
                         "w": int(num((st.get("wins") or {}).get("value"))), "l": int(num((st.get("losses") or {}).get("value"))),
                         "pct": dv("winPercent"), "gb": dv("gamesBehind"), "seed": int(num((st.get("playoffSeed") or {}).get("value"))),
                         "streak": dv("streak"), "l10": dv("Last Ten Games"), "home": dv("Home"), "road": dv("Road"),
                         "ppg": dv("avgPointsFor"), "opp": dv("avgPointsAgainst"), "diff": dv("differential")})
        rows.sort(key=lambda r: (r["seed"] or 99, -r["w"]))
        confs.append({"name": c.get("name", ""), "teams": rows})
    return confs or None


def fetch_futures():
    """NBA championship odds. DraftKings when it is listed, otherwise the first US book."""
    if not ODDS_KEY:
        return None
    j = CREDITS.spend("https://api.the-odds-api.com/v4/sports/basketball_nba_championship_winner/odds", 1,
                      "championship odds", regions="us", markets="outrights", oddsFormat="american")
    books = [bk for e in (j or []) for bk in e.get("bookmakers", [])]
    log(f"futures: {len(books)} books ({', '.join(b.get('key', '') for b in books[:6])})")
    if not books:
        return None
    bk = next((b for b in books if b.get("key") == "draftkings"), books[0])
    rows = []
    for m in bk.get("markets", []):
        for o in m.get("outcomes", []):
            nm = NAME_FIX.get(o.get("name"), o.get("name"))
            ab = next((k for k, v in TEAM_NAMES.items() if v == nm), "")
            price = o.get("price")
            if price is None:
                continue
            implied = 100 / (price + 100) if price > 0 else -price / (-price + 100)
            rows.append({"team": ab, "name": nm, "odds": f"+{price}" if price > 0 else str(price), "implied": rnd(implied * 100, 1)})
    rows.sort(key=lambda r: -r["implied"])
    if rows:
        rows[0]["book"] = bk.get("title", bk.get("key", ""))
    return rows or None


def team_rest(plog, slate):
    """Days of rest before each slate game, from the finished-game log."""
    played = {}
    for g in plog["games"].values():
        for t in (g["home"], g["away"]):
            played.setdefault(t, set()).add(g["date"])
    out = {}
    for g in slate:
        d = date.fromisoformat(g["date"])
        rest = {}
        for side in ("away", "home"):
            prior = [x for x in played.get(g[side], ()) if x < g["date"]]
            rest[side] = (d - date.fromisoformat(max(prior))).days - 1 if prior else None
        out[g["event_id"]] = rest
    return out


GL_COLS = ["date", "opp", "home", "min", "pts", "reb", "ast", "tpm", "stl", "blk", "fgm", "fga",
           "tpa", "ftm", "fta", "to", "oreb", "dreb", "pf", "pm", "st", "usg"]


# ------------------------------------------------------------------ player tracking (NBA stats site, free)
# Touches, potential assists and rebound chances from the NBA's own tracking cameras. These show what a box score
# can't: a player who made 9 passes that should have been assists but only got 4 is likely to get more, and one who
# had 15 rebound chances but grabbed 6 is in the same spot. Pulled once a day (free, no Odds API credits) for the
# last 10 games and the season. The NBA's site sometimes refuses requests from cloud servers; when it does, the run
# keeps the last saved numbers (up to 3 days old) and otherwise just projects without them. Nothing breaks.
TRACK_PATH = ROOT / "data" / "tracking.json"
TRACK = {}                   # norm(name) -> {"l10": {...}, "szn": {...}}
TRACK_LG = {}                # league rates: ast per potential assist, rebounds per rebound chance
TRACK_BLEND = 0.5            # share of the assist / rebound rate that comes from tracking when it is available
TRACK_CAP = 0.15             # tracking can move an assist or rebound projection by at most +/-15%
NBA_STATS = "https://stats.nba.com/stats/leaguedashptstats"
NBA_HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
           "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com", "Accept": "application/json, text/plain, */*",
           "x-nba-stats-origin": "stats", "x-nba-stats-token": "true"}
TRACK_FIELDS = {"Passing": ["POTENTIAL_AST", "AST", "PASSES_MADE", "AST_POINTS_CREATED"],
                "Rebounding": ["REB", "REB_CHANCES", "REB_CHANCE_PCT"],
                "Possessions": ["TOUCHES", "TIME_OF_POSS"]}


def _nba_tracking(measure, last_n):
    params = {"College": "", "Conference": "", "Country": "", "DateFrom": "", "DateTo": "", "Division": "",
              "DraftPick": "", "DraftYear": "", "GameScope": "", "Height": "", "LastNGames": last_n, "LeagueID": "00",
              "Location": "", "Month": 0, "OpponentTeamID": 0, "Outcome": "", "PORound": 0, "PerMode": "PerGame",
              "PlayerExperience": "", "PlayerOrTeam": "Player", "PlayerPosition": "", "PtMeasureType": measure,
              "Season": SEASON, "SeasonSegment": "", "SeasonType": "Regular Season", "StarterBench": "", "TeamID": 0,
              "VsConference": "", "VsDivision": "", "Weight": ""}
    r = requests.get(NBA_STATS, params=params, headers=NBA_HDR, timeout=15)
    r.raise_for_status()
    rs = r.json()["resultSets"][0]
    h = rs["headers"]
    return [dict(zip(h, row)) for row in rs["rowSet"]]


def load_tracking(today, refresh):
    """Fill TRACK from data/tracking.json, re-pulling from the NBA stats site once a day when refresh is True."""
    global TRACK, TRACK_LG
    cache = load(TRACK_PATH, {})
    if refresh and cache.get("date") != today.isoformat():
        players = {}
        try:
            for measure, fields in TRACK_FIELDS.items():
                for key, last_n in (("l10", 10), ("szn", 0)):
                    for row in _nba_tracking(measure, last_n):
                        d = players.setdefault(norm(row["PLAYER_NAME"]), {"name": row["PLAYER_NAME"], "l10": {}, "szn": {}})
                        d[key].update({"gp": row.get("GP"), "min": row.get("MIN")})
                        d[key].update({f: row.get(f) for f in fields})
                    time.sleep(1)
            cache = {"date": today.isoformat(), "pulled": datetime.now(ET).strftime("%Y-%m-%d %I:%M %p ET"), "players": players}
            save(TRACK_PATH, cache)
            log(f"tracking: pulled touches, potential assists and rebound chances for {len(players)} players")
        except Exception as e:
            log(f"tracking: NBA stats site unavailable this run ({type(e).__name__}); using saved numbers if recent")
    fresh = cache.get("date") and (today - date.fromisoformat(cache["date"])).days <= 3
    TRACK = cache.get("players", {}) if fresh else {}
    if TRACK:
        s = [d["szn"] for d in TRACK.values() if d.get("szn")]
        pa = sum(x.get("POTENTIAL_AST") or 0 for x in s); a = sum(x.get("AST") or 0 for x in s)
        rc = sum(x.get("REB_CHANCES") or 0 for x in s); rb = sum(x.get("REB") or 0 for x in s)
        TRACK_LG = {"ast_per_pot": a / pa if pa else 0.55, "reb_per_ch": rb / rc if rc else 0.6}
        log(f"tracking: {len(TRACK)} players from {cache.get('pulled')}; league converts {TRACK_LG['ast_per_pot'] * 100:.0f}% "
            f"of potential assists and {TRACK_LG['reb_per_ch'] * 100:.0f}% of rebound chances")
    else:
        TRACK_LG = {}


def tracking_rates(name):
    """Per-minute assists and rebounds expected from tracking (chances x the player's own conversion, pulled toward
    league average), from his last 10 games. Returns ({"ast": x, "reb": y}, notes) or ({}, [])."""
    d = TRACK.get(norm(name))
    if not d or not TRACK_LG:
        return {}, []
    l, z = d.get("l10") or {}, d.get("szn") or {}
    if not l.get("min") or (l.get("gp") or 0) < 3:
        return {}, []
    out, notes = {}, []
    gp_z = z.get("gp") or 0
    if l.get("POTENTIAL_AST") is not None:
        k = 40.0                                               # potential assists of evidence behind the league rate
        n_pot = (z.get("POTENTIAL_AST") or 0) * gp_z
        conv = ((z.get("AST") or 0) * gp_z + k * TRACK_LG["ast_per_pot"]) / (n_pot + k)
        out["ast"] = l["POTENTIAL_AST"] * conv / l["min"]
        notes.append(f"{l['POTENTIAL_AST']:.1f} potential assists a game over his last 10 ({l.get('AST', 0):.1f} actual assists)")
    if l.get("REB_CHANCES") is not None:
        k = 60.0
        n_ch = (z.get("REB_CHANCES") or 0) * gp_z
        conv = ((z.get("REB") or 0) * gp_z + k * TRACK_LG["reb_per_ch"]) / (n_ch + k)
        out["reb"] = l["REB_CHANCES"] * conv / l["min"]
        notes.append(f"{l['REB_CHANCES']:.1f} rebound chances a game over his last 10 ({l.get('REB', 0):.1f} actual rebounds)")
    if l.get("TOUCHES") is not None and z.get("TOUCHES"):
        notes.append(f"{l['TOUCHES']:.0f} touches a game over his last 10 (season {z['TOUCHES']:.0f})")
    return out, notes


# ------------------------------------------------------------------ Best Bets: market edges (no extra credits)
# Every prop update already brings prices from ~10 sportsbooks. Each book's two prices (over and under) are
# turned into a fair chance with its cut removed, and the books are averaged into the market's fair price,
# weighted by how SHARP each book has been: after every game, each book's fair chances are graded against what
# happened, and books whose prices predicted better count more. A bet is a Best Bet when some book's price beats
# that fair price (plus what the pick brain has learned on top of the market). Four kinds:
#   Stale line:   the market moved toward this side since the morning, but this book's price hasn't caught up
#   News:         a teammate was ruled out after the lines were posted (found on the free evening checks)
#   Market value: this book's price simply beats the market's fair price
#   Alt value:    a DraftKings alt line priced better than the market's main line implies
# Every Best Bet is saved, graded, and checked against the closing line (did the market move our way by tip-off?).
MARKET_LOG = ROOT / "data" / "market_log.json"
BESTBETS_LOG = ROOT / "data" / "bestbets_log.json"
BOOK_W = {}                  # book -> weight in the fair price (learned; 1.0 until a book has a record)
BOOK_PRIOR_N = 300           # graded props before a book's own record outweighs the equal-weight start
BB_MIN_EV = 2.0              # % expected value at the best price vs our fair chance
BB_MIN_BOOKS = 4             # OTHER books with both sides at the same line, needed for a fair price
BB_TOP = 10
BB_BANKROLL_CAP = 2.0        # never suggest more than 2% of the bankroll on one bet
BB_KELLY = 0.25              # quarter Kelly: a quarter of the "mathematically optimal" stake (much safer)
BOOK_NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars", "espnbet": "ESPN BET",
              "fanatics": "Fanatics", "betrivers": "BetRivers", "hardrockbet": "Hard Rock", "ballybet": "Bally Bet", "betparx": "betPARX"}


def novig(over, under):
    """Fair chance of the over from one book's two prices (its cut removed)."""
    if over is None or under is None:
        return None
    a, b = implied(over), implied(under)
    return a / (a + b) if a + b > 0 else None


def market_fair(books, skip=None):
    """Weighted fair chance of the over across books, and how many books went into it."""
    num = den = 0.0
    n = 0
    for bk, (o, u) in (books or {}).items():
        if bk == skip:
            continue
        p = novig(o, u)
        if p is None:
            continue
        w = BOOK_W.get(bk, 1.0)
        num += w * p; den += w; n += 1
    return (rnd(num / den, 4), n) if den else (None, 0)


def learn_books(plog):
    """Grade every book's fair chances on finished games and re-learn the book weights."""
    global BOOK_W
    store = load(MARKET_LOG, {"note": "Each book's fair chances on every prop, graded after the game, to learn which books are sharpest.",
                              "open": {}, "books": {}})
    graded = 0
    for eid in [e for e in store["open"] if e in plog["games"]]:
        snap = store["open"].pop(eid)
        rows = {norm(r["n"]): r for r in plog["games"][eid]["players"]}
        for key, x in snap.get("props", {}).items():
            pl, stat = key.split("|")
            r = rows.get(pl)
            if r is None or stat not in STAT_VAL:
                continue
            v = STAT_VAL[stat](r)
            if v == x["line"]:
                continue
            hit = v > x["line"]
            for bk, (o, u) in x["books"].items():
                p = novig(o, u)
                if p is None:
                    continue
                p = min(0.99, max(0.01, p))
                b = store["books"].setdefault(bk, {"n": 0, "ll": 0.0})
                b["n"] += 1; b["ll"] = rnd(b["ll"] - math.log(p if hit else 1 - p), 3)
            graded += 1
    stats = {bk: b["ll"] / b["n"] for bk, b in store["books"].items() if b["n"] >= 30}
    BOOK_W = {}
    if stats:
        best = min(stats.values())
        for bk, b in store["books"].items():
            if bk in stats:
                raw = math.exp(-(stats[bk] - best) * 40)      # 0.01 worse log loss -> about 2/3 the weight
                BOOK_W[bk] = rnd((b["n"] * raw + BOOK_PRIOR_N) / (b["n"] + BOOK_PRIOR_N), 3)
    store["weights"] = BOOK_W
    save(MARKET_LOG, store)
    if graded:
        log(f"books: graded {graded} props; weights " + ", ".join(f"{BOOK_NAMES.get(k, k)} {v:.2f}" for k, v in sorted(BOOK_W.items(), key=lambda kv: -kv[1])))
    return {"weights": BOOK_W, "books": {k: {"n": v["n"], "ll": rnd(v["ll"] / v["n"], 4) if v["n"] else None} for k, v in store["books"].items()}}


def snapshot_books(props, slate):
    """Save the latest prices of every upcoming game's props (the last save before tip-off = closing prices)."""
    store = load(MARKET_LOG, {"note": "", "open": {}, "books": {}})
    st = {g["event_id"]: g for g in slate}
    by_game = {g["id"]: g["event_id"] for g in slate}
    for p in props:
        eid = by_game.get(p["game"])
        if not eid or (st.get(eid) or {}).get("status") != "Upcoming" or not p.get("books"):
            continue
        g = store["open"].setdefault(eid, {"date": st[eid]["date"], "props": {}})
        g["props"][f"{norm(p['player'])}|{p['stat']}"] = {"line": p["dk"], "books": p["books"]}
    save(MARKET_LOG, store)


def _solve_mean(stat, p_over, line, sd):
    """The average that gives P(over line) = p_over (Poisson for count stats, normal otherwise)."""
    lo, hi = 0.01, max(4.0, line * 3)
    for _ in range(60):
        mid = (lo + hi) / 2
        q = poisson_over(mid, line) if stat in COUNT_STATS else 1 - phi((line - mid) / sd)
        lo, hi = (mid, hi) if q < p_over else (lo, mid)
    return (lo + hi) / 2


def _kelly(p, dec):
    f = (p * dec - 1) / (dec - 1) if dec > 1 else 0
    return rnd(min(BB_BANKROLL_CAP, max(0.0, f * BB_KELLY * 100)), 2)


def build_best_bets(props, alt_ladders, slate, idx, injuries, t_iso, hotcold=None, taken=()):
    """taken: (player, stat, side) of today's Pick of the Day and ladder legs; never recommend the other side of those."""
    taken = {(norm(a), b, c) for a, b, c in taken}
    st = {g["id"]: g for g in slate}
    tags = {(norm(p["player"]), k): v for p in (hotcold or {}).get("players", []) for k, v in p.get("stats", {}).items()}
    out_now = {norm(i["player"]) for i in injuries if i.get("status", "").lower() == "out"}
    cands = []
    for p in props:
        g = st.get(p["game"])
        if not g or g["status"] != "Upcoming" or g["date"] != t_iso or not p.get("books") or norm(p["player"]) in out_now:
            continue
        fair_o, nb = market_fair(p["books"])
        if fair_o is None or nb < BB_MIN_BOOKS:
            continue
        hist = [r for r in idx.get(norm(p["player"]), []) if r["min"] >= 5][::-1]
        if len(hist) < 8:
            continue
        vals = [STAT_VAL[p["stat"]](r) for r in hist]
        mh = p.get("mkt_hist") or []
        first = mh[0] if mh else None
        for side in ("Over", "Under"):
            i = 0 if side == "Over" else 1
            if (norm(p["player"]), p["stat"], "Under" if side == "Over" else "Over") in taken:
                continue
            prices = [(px[i], bk) for bk, px in p["books"].items() if px[i] is not None]
            if not prices:
                continue
            px, bk = max(prices)
            if not (-250 <= px <= 200):
                continue
            # fair price from the OTHER books: a book's own price shouldn't count in the number it's judged against
            fo2, n2 = market_fair(p["books"], skip=bk)
            if fo2 is None or n2 < BB_MIN_BOOKS:
                continue
            fair = fo2 if side == "Over" else 1 - fo2
            gap = fair - implied(px)
            if gap > 0.12:
                continue                                    # this far off every other book is almost always a different line or an error
            pm = (p.get("p_over") or 0.5) if side == "Over" else 1 - (p.get("p_over") or 0.5)
            hr = sum(1 for v in vals[:10] if (v > p["dk"] if side == "Over" else v < p["dk"])) / len(vals[:10])
            sg = p.get("sig") or {}
            pe, adj = learned_chance("main", px, fair, pm, hr, side == "Under", p["stat"] in ("PR", "PA", "RA", "PRA"),
                                     sg.get("mt", 0), sg.get("usg_tr", 0), sg.get("role", 0), sg.get("ch_tr", 0))
            nb = n2
            dec = decimal(px)
            ev = (pe * dec - 1) * 100
            kind, why_kind = "Market value", None
            if first and first.get("fair") is not None and first.get("books") and len(mh) > 1:
                f0 = first["fair"] if side == "Over" else 1 - first["fair"]
                old_px = (first["books"].get(bk) or [None, None])[i]
                moved = fair - f0
                if first.get("line") == p["dk"] and moved >= 0.03 and old_px is not None and abs(implied(px) - implied(old_px)) < 0.01:
                    kind = "Stale line"
                    why_kind = (f"The market moved toward the {side.lower()} since {first['t']} (fair {f0 * 100:.0f}% -> {fair * 100:.0f}%), "
                                f"but {BOOK_NAMES.get(bk, bk)} is still at {fmt_px(px)}")
            new_out = sorted(set(p.get("inj_out") or []) - set(p.get("inj_at_line") or []))
            if new_out and "inj_at_line" in p and side == "Over" and (p.get("injury") or 0) >= 4:
                kind = "News"
                why_kind = (f"{', '.join(new_out)} ruled out after these lines were posted: +{p['injury']:g}% to his projection. "
                            f"Prices shown are from the last update, so check they're still there")
            if ev < BB_MIN_EV:
                continue
            tg = tags.get((norm(p["player"]), p["stat"])) or {}
            check = gap > 0.08
            reasons = ([why_kind] if why_kind else []) + ([f"Check the line: {BOOK_NAMES.get(bk, bk)} is far from every other book, which sometimes means a different line or a mistake that gets fixed fast"] if check else []) + [
                f"Fair price from the other {nb} books (sharper books count more): {side} {fair * 100:.1f}% ({fmt_px(american(1 / fair))})",
                f"Best price: {BOOK_NAMES.get(bk, bk)} {fmt_px(px)} -> {ev:+.1f}% expected value"]
            if abs(adj) >= 0.005:
                reasons.append(f"Learned from past results: {adj * 100:+.1f} points on top of the market")
            reasons += [x for x in [p.get("role_note"), p.get("usage_note")] if x]
            reasons += [t for t in (p.get("trk_notes") or [])][:2]
            fits = {"Over": ("Real role change", "Buy low"), "Under": ("Shooting luck", "Real drop")}[side]
            if tg.get("tag") in fits:
                reasons.append(f"Hot & Cold: {tg['tag']}" + (f" ({tg['why'][0]})" if tg.get("why") else ""))
            cands.append({"kind": kind, "player": p["player"], "team": p["team"], "opp": p.get("opp"), "game": p["game"], "eid": g["event_id"],
                          "time": g["time"], "stat": p["stat"], "side": side, "line": p["dk"], "book": bk, "book_name": BOOK_NAMES.get(bk, bk),
                          "price": px, "dk_price": p.get(side.lower()), "fair": rnd(fair * 100, 1), "p_est": rnd(pe * 100, 1), "ev": rnd(ev, 1),
                          "stake": _kelly(pe, dec), "books_n": nb, "check": check, "model": p.get("model"), "label": f"{p['player']} {side} {p['dk']:g} {p['stat']}",
                          "move": [[x["t"], x.get("fair")] for x in mh], "reasons": reasons, "tag": tg.get("tag")})
    # Alt value: DraftKings alt lines vs the market's main-line fair price
    main = {(norm(p["player"]), p["stat"]): p for p in props if p.get("books")}
    for a in alt_ladders or []:
        p = main.get((norm(a["player"]), a["stat"]))
        g = st.get(a.get("game"))
        if not p or not g or g["status"] != "Upcoming" or norm(a["player"]) in out_now:
            continue
        fair_o, nb = market_fair(p["books"])
        if fair_o is None or nb < BB_MIN_BOOKS:
            continue
        hist = [r for r in idx.get(norm(a["player"]), []) if r["min"] >= 5][::-1]
        vals = [STAT_VAL[a["stat"]](r) for r in hist[:15]]
        if len(vals) < 8:
            continue
        m = sum(vals) / len(vals)
        sd = max(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)), 0.25 * m, 2.0)
        mu = _solve_mean(a["stat"], fair_o, p["dk"], sd)
        for r in a.get("rungs", []):
            if r["line"] == p["dk"] or not (-400 <= r["price"] <= 300):
                continue
            pf = poisson_over(mu, r["line"]) if a["stat"] in COUNT_STATS else 1 - phi((r["line"] - mu) / sd)
            pf = implied(r["price"]) + 0.5 * (pf - implied(r["price"]))      # trust half: the shape of the distribution is an estimate
            ev = (pf * decimal(r["price"]) - 1) * 100
            if ev < BB_MIN_EV + 1:                              # a little stricter: one book, built from the main line
                continue
            need = math.ceil(r["line"])
            cands.append({"kind": "Alt value", "player": a["player"], "team": a.get("team"), "opp": None, "game": a["game"], "eid": g["event_id"],
                          "time": g["time"], "stat": a["stat"], "side": "Over", "line": r["line"], "book": "draftkings", "book_name": "DraftKings",
                          "price": r["price"], "dk_price": r["price"], "fair": rnd(pf * 100, 1), "p_est": rnd(pf * 100, 1), "ev": rnd(ev, 1),
                          "stake": _kelly(pf, decimal(r["price"])), "books_n": nb, "model": a.get("model"), "label": f"{a['player']} {need}+ {a['stat']}",
                          "move": [], "tag": None,
                          "reasons": [f"The market's main line ({p['dk']:g}, {nb} books) implies an average of {mu:.1f} {a['stat']}, "
                                      f"which gives {need}+ a {pf * 100:.1f}% chance ({fmt_px(american(1 / pf))} fair)",
                                      f"DraftKings alt price {fmt_px(r['price'])} -> {ev:+.1f}% expected value",
                                      f"Cleared {need}+ in {r['hit'][0]} of his last {r['hit'][1]} games"]})
    order = {"News": 0, "Stale line": 1, "Market value": 2, "Alt value": 3}
    cands.sort(key=lambda c: (-c["ev"], order[c["kind"]]))
    seen, top = set(), []
    for c in cands:                      # one bet per player: PR, PRA and RA on the same player all win or lose together
        if norm(c["player"]) in seen:
            continue
        seen.add(norm(c["player"])); top.append(c)
        if len(top) == BB_TOP:
            break
    return {"date": t_iso, "bets": top, "found": len(cands), "kinds": {k: sum(1 for c in cands if c["kind"] == k) for k in order}}


def track_best_bets(bb, props, slate, plog):
    """Save each day's Best Bets (they can change until their game tips, then lock), keep each one's closing
    fair price for the closing-line check, and grade them after the game."""
    store = load(BESTBETS_LOG, {"note": "Every Best Bet as of tip-off, graded, with its closing-line value.", "bets": []})
    L = store["bets"]
    status = {g["event_id"]: g["status"] for g in slate}
    live = lambda x: status.get(x.get("eid"), "Final") == "Upcoming"
    today = (bb or {}).get("date")
    if today:
        keep = [x for x in L if not (x["date"] == today and live(x))]       # upcoming ones are replaced by the current board
        locked = {x["id"] for x in keep}
        for b in bb.get("bets", []):
            bid = f"{today}|{b['player']}|{b['stat']}|{b['side']}|{b['line']}|{b['book']}"
            if bid in locked:
                continue
            keep.append({**{k: b[k] for k in ("kind", "player", "team", "game", "eid", "stat", "side", "line", "book", "book_name", "price",
                                               "fair", "ev", "stake", "label")}, "id": bid, "date": today, "close": b["fair"]})
        L[:] = keep
    # closing fair price = the latest market fair price before tip-off
    by = {(norm(p["player"]), p["stat"]): p for p in props}
    for x in L:
        if x.get("result") or not live(x) or x["kind"] == "Alt value":
            continue
        p = by.get((norm(x["player"]), x["stat"]))
        if p and p.get("books") and p.get("dk") == x["line"]:
            f, n = market_fair(p["books"])
            if f is not None:
                x["close"] = rnd((f if x["side"] == "Over" else 1 - f) * 100, 1)
    for x in L:
        if x.get("result") or x.get("eid") not in plog["games"]:
            continue
        r = next((r for r in plog["games"][x["eid"]]["players"] if norm(r["n"]) == norm(x["player"])), None)
        if r is None:
            x.update(result="P", actual="Did not play", units=0.0)
            continue
        v = STAT_VAL[x["stat"]](r)
        x["actual"] = f"{v:g} {x['stat']}"
        x["result"] = "P" if v == x["line"] else ("W" if (v > x["line"]) == (x["side"] == "Over") else "L")
        x["units"] = units_for(x["result"], x["price"])
        x["clv"] = rnd(x["close"] - x["fair"], 1) if x.get("close") is not None else None
    save(BESTBETS_LOG, store)
    rec = {}
    for x in L:
        if x.get("result") not in ("W", "L", "P"):
            continue
        for k in (x["kind"], "All"):
            r = rec.setdefault(k, {"w": 0, "l": 0, "p": 0, "units": 0.0, "clv_n": 0, "clv_sum": 0.0, "beat": 0})
            r[{"W": "w", "L": "l", "P": "p"}[x["result"]]] += 1
            r["units"] = rnd(r["units"] + (x.get("units") or 0), 2)
            if x.get("clv") is not None:
                r["clv_n"] += 1; r["clv_sum"] = rnd(r["clv_sum"] + x["clv"], 1); r["beat"] += x["clv"] > 0
    recent = sorted([x for x in L if x.get("result")], key=lambda x: x["date"], reverse=True)[:50]
    return {"record": rec, "recent": recent, "total": len(L)}


def news_alerts(bb, t_iso):
    """Discord alert for each new News bet (a teammate ruled out after the lines were posted). Once each."""
    news = [b for b in (bb or {}).get("bets", []) if b["kind"] == "News"]
    if not news or not DISCORD_WEBHOOK:
        return
    st = load(ALERTS_PATH, {})
    sent = set(st.get("news_sent", []))
    new = [b for b in news if f"{t_iso}|{b['label']}" not in sent]
    if not new:
        return
    embeds = [{"title": f"Late news: {b['label']} ({fmt_px(b['price'])} at {b['book_name']})", "url": SITE_URL, "color": 0xF5C451,
               "description": "\n".join(f"- {r}" for r in b["reasons"][:4])[:3900]} for b in new[:5]]
    if discord_post({"username": "PJ MODEL", "content": "Lines may be stale after late injury news:", "embeds": embeds}):
        st["news_sent"] = (st.get("news_sent", []) + [f"{t_iso}|{b['label']}" for b in new])[-200:]
        save(ALERTS_PATH, st, indent=1)


# ------------------------------------------------------------------ Parlays (built from real edges)
# A parlay multiplies the books' cut, so it only makes sense when the legs themselves have an edge. Legs here come
# from the market's fair prices (Best Bets) plus the pick brain's learned chances, priced at every book. A parlay
# must be placed at ONE book, so combined prices are worked out book by book. Legs from the same game can move
# together (a player's points and his teammate's points fight over the same shots); how much is measured from
# our own box scores and used for the combined chance. Suggested parlays are saved and graded like everything else.
PARLAY_LOG = ROOT / "data" / "parlay_log.json"
PL_LEGS_MAX = 60
PL_STAKE_CAP = 1.0           # % of bankroll, never more on one parlay


def _corr(xs, ys):
    n = len(xs)
    if n < 8:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs)); sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if not sx or not sy:
        return None
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)
    return max(-0.6, min(0.6, r * n / (n + 10)))                 # shrink small samples toward 0


def leg_pool(props, alt_ladders, slate, idx, injuries, t_iso):
    st = {g["id"]: g for g in slate}
    out_now = {norm(i["player"]) for i in injuries if i.get("status", "").lower() == "out"}
    legs = []
    for p in props:
        g = st.get(p["game"])
        if not g or g["status"] != "Upcoming" or g["date"] != t_iso or norm(p["player"]) in out_now:
            continue
        fair_o, nb = market_fair(p.get("books"))
        for side in ("Over", "Under"):
            i = 0 if side == "Over" else 1
            books = {bk: px[i] for bk, px in (p.get("books") or {"draftkings": [p.get("over"), p.get("under")]}).items() if px[i] is not None}
            if not books:
                continue
            if fair_o is not None and nb >= 3:
                fair, src = (fair_o if side == "Over" else 1 - fair_o), f"market fair from {nb} books"
            elif p.get(side.lower()) is not None and p.get("over") is not None and p.get("under") is not None:
                fair, src = novig(p[side.lower()], p["under" if side == "Over" else "over"]), "DraftKings price, cut removed"
            else:
                continue
            bk = max(books, key=books.get)
            sg = p.get("sig") or {}
            pe, adj = learned_chance("main", books[bk], fair, (p.get("p_over") or 0.5) if side == "Over" else 1 - (p.get("p_over") or 0.5),
                                     None, side == "Under", p["stat"] in ("PR", "PA", "RA", "PRA"), sg.get("mt", 0), sg.get("usg_tr", 0),
                                     sg.get("role", 0), sg.get("ch_tr", 0))
            if abs(adj) >= 0.005:
                src += f", {adj * 100:+.1f} learned"
            ev = (pe * decimal(books[bk]) - 1) * 100
            if not (-250 <= books[bk] <= 200):
                continue
            legs.append({"id": f"{norm(p['player'])}|{p['stat']}|{side}|{p['dk']}", "player": p["player"], "team": p["team"], "game": p["game"],
                         "eid": g["event_id"], "time": g["time"], "stat": p["stat"], "side": side, "line": p["dk"], "alt": False,
                         "label": f"{p['player']} {side} {p['dk']:g} {p['stat']}", "p": rnd(pe * 100, 1), "src": src,
                         "books": books, "best": bk, "ev": rnd(ev, 1)})
    for a in alt_ladders or []:
        g = st.get(a.get("game"))
        if not g or g["status"] != "Upcoming" or norm(a["player"]) in out_now:
            continue
        mk = alt_market(a, props, idx)
        for r in a.get("rungs", []):
            if not (-400 <= r["price"] <= 250):
                continue
            if mk is not None:
                pe, src = alt_fair(a["stat"], r["line"], r["price"], mk), f"market fair from the main line ({mk['n']} books), half trusted"
            else:
                q = alt_calibrate(r["p"] / 100) or r["p"] / 100
                pe, src = implied(r["price"]) + 0.5 * (q - implied(r["price"])), "our alt-line chance, half trusted"
            need = math.ceil(r["line"])
            legs.append({"id": f"{norm(a['player'])}|{a['stat']}|Over|{r['line']}", "player": a["player"], "team": a.get("team"), "game": a["game"],
                         "eid": g["event_id"], "time": g["time"], "stat": a["stat"], "side": "Over", "line": r["line"], "alt": True,
                         "label": f"{a['player']} {need}+ {a['stat']}", "p": rnd(pe * 100, 1), "src": src, "mkt": mk is not None,
                         "books": {"draftkings": r["price"]}, "best": "draftkings", "ev": rnd((pe * decimal(r["price"]) - 1) * 100, 1)})
    # keep the legs worth looking at: every edge leg, then the most likely to hit
    seen = {}
    for l in legs:
        if l["id"] not in seen or l["ev"] > seen[l["id"]]["ev"]:
            seen[l["id"]] = l
    legs = list(seen.values())
    for l in legs:                                  # an alt line only counts as an edge when the market backs its chance
        l["edge"] = l["ev"] >= 1 and (not l["alt"] or l.get("mkt", False))
    per, trimmed = {}, []
    for l in sorted(legs, key=lambda l: (-l["edge"], -l["ev"])):
        k = (norm(l["player"]), l["stat"])
        per[k] = per.get(k, 0) + 1
        if per[k] <= 2:                              # at most 2 lines per player and stat, so one player can't flood the list
            trimmed.append(l)
    legs = trimmed
    edge = sorted([l for l in legs if l["edge"]], key=lambda l: -l["ev"])
    rest = sorted([l for l in legs if not l["edge"] and l["p"] >= 55], key=lambda l: (-l["p"], -l["ev"]))
    pool = (edge + rest)[:PL_LEGS_MAX]
    have = {l["id"] for l in pool}
    pool += sorted([l for l in legs if l["alt"] and l["id"] not in have and l["p"] >= 60], key=lambda l: (-l["p"], -l["ev"]))[:20]
    for l in pool:
        if l["alt"] and not l.get("mkt"):
            l["src"] += " (no market to check it against)"
    # how same-game legs move together, from our own box scores (games where both players played)
    corr = {}
    by_game = {}
    for i, l in enumerate(pool):
        by_game.setdefault(l["eid"], []).append(i)
    for ids in by_game.values():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = pool[ids[x]], pool[ids[y]]
                if norm(a["player"]) == norm(b["player"]):
                    continue                                       # same player: blocked in the slip
                ga = {r["date"]: STAT_VAL[a["stat"]](r) for r in idx.get(norm(a["player"]), []) if r["min"] >= 5}
                gb = {r["date"]: STAT_VAL[b["stat"]](r) for r in idx.get(norm(b["player"]), []) if r["min"] >= 5}
                common = sorted(set(ga) & set(gb))[-30:]
                rho = _corr([ga[d] for d in common], [gb[d] for d in common])
                if rho is not None and abs(rho) >= 0.05:
                    sgn_ = (1 if a["side"] == "Over" else -1) * (1 if b["side"] == "Over" else -1)
                    corr[f"{a['id']}~{b['id']}"] = rnd(rho * sgn_, 2)
    return pool, corr


def _joint(legs, corr):
    """Chance all legs hit: product of chances, adjusted pair by pair for legs that move together."""
    p = math.prod(l["p"] / 100 for l in legs)
    for x in range(len(legs)):
        for y in range(x + 1, len(legs)):
            r = corr.get(f"{legs[x]['id']}~{legs[y]['id']}") or corr.get(f"{legs[y]['id']}~{legs[x]['id']}")
            if r:
                pa, pb = legs[x]["p"] / 100, legs[y]["p"] / 100
                lift = 1 + r * math.sqrt((1 - pa) * (1 - pb) / (pa * pb))      # phi-coefficient approximation
                p *= max(0.3, min(2.0, lift))
    return min(0.99, p)


def _book_price(legs):
    """Best single book that offers every leg, and its combined decimal price."""
    books = set.intersection(*[set(l["books"]) for l in legs])
    best = None
    for bk in books:
        dec = math.prod(decimal(l["books"][bk]) for l in legs)
        if best is None or dec > best[1]:
            best = (bk, dec)
    return best


def suggest_parlays(pool, corr):
    from itertools import combinations
    edge = [l for l in pool if l.get("edge")]          # every leg must be a good bet on its own (+1% or better, market-backed)
    def options(cands, sizes, lo, hi, cross_game=True):
        for n in sizes:
            for legs in combinations(cands, n):
                if len({norm(l["player"]) for l in legs}) < n or (cross_game and len({l["eid"] for l in legs}) < n):
                    continue
                bp = _book_price(legs)
                if not bp or not (lo <= bp[1] <= hi):
                    continue
                p = _joint(legs, corr)
                yield legs, p, bp[0], bp[1], (p * bp[1] - 1) * 100
    picks, used = [], set()
    def pick(name, why, gen, key, need_ev=True):
        best = None
        for o in gen:
            if need_ev and o[4] <= 0:
                continue
            if frozenset(l["id"] for l in o[0]) in used:
                continue                                    # each suggestion is a different parlay
            if best is None or key(o) > key(best):
                best = o
        if best:
            legs, p, bk, dec, ev = best
            used.add(frozenset(l["id"] for l in legs))
            f = (p * dec - 1) / (dec - 1) if dec > 1 else 0
            picks.append({"type": name, "why": why, "legs": [{k: l[k] for k in ("id", "player", "team", "game", "eid", "time", "stat", "side", "line",
                                                                                    "label", "p", "alt")} | {"price": l["books"][bk]} for l in legs],
                          "book": bk, "book_name": BOOK_NAMES.get(bk, bk), "price": american(dec), "p": rnd(p * 100, 1), "ev": rnd(ev, 1),
                          "fair_price": american(1 / p) if p > 0 else None, "stake": rnd(min(PL_STAKE_CAP, max(0, f * BB_KELLY * 100)), 2)})
    top = sorted(edge, key=lambda l: -l["ev"])[:14]
    pick("Safest", "Highest chance to hit at about even money, every leg with an edge, all from different games",
         options(top, (2, 3), 1.8, 2.6), lambda o: (o[1], o[4]))
    pick("Best value", "The highest expected value 2- or 3-leg combo of edge legs from different games",
         options(top, (2, 3), 1.8, 7.0), lambda o: (o[4], o[1]))
    pick("Long shot", "+400 to +800 built only from edge legs, from different games",
         options(top[:12], (3, 4), 5.0, 9.0), lambda o: (o[4], o[1]))
    alts = sorted([l for l in pool if l["alt"] and -300 <= l["books"]["draftkings"] <= 150], key=lambda l: (-l["p"], -l["ev"]))[:12]
    pick("Alt-line parlay", "The Alt Parlay's approach: the alt lines most likely to hit, from different games, at about even money",
         options(alts, (2, 3), 1.8, 3.0), lambda o: (o[1], o[4]), need_ev=False)
    return picks


def track_parlays(sugg, props, slate, plog, t_iso):
    store = load(PARLAY_LOG, {"note": "Every suggested parlay as of tip-off, graded leg by leg.", "parlays": []})
    L = store["parlays"]
    status = {g["event_id"]: g["status"] for g in slate}
    started = lambda x: any(status.get(l["eid"], "Final") != "Upcoming" for l in x["legs"])
    keep = [x for x in L if not (x["date"] == t_iso and not started(x))]
    have = {x["type"] for x in keep if x["date"] == t_iso}
    for s in sugg or []:
        if s["type"] not in have:
            keep.append({**s, "date": t_iso, "id": f"{t_iso}|{s['type']}"})
    L[:] = keep
    for x in L:
        if x.get("result"):
            continue
        res = []
        for l in x["legs"]:
            if l.get("result") is None and l["eid"] in plog["games"]:
                r = next((r for r in plog["games"][l["eid"]]["players"] if norm(r["n"]) == norm(l["player"])), None)
                if r is None:
                    l["result"] = "P"
                else:
                    v = STAT_VAL[l["stat"]](r)
                    l["actual"] = v
                    l["result"] = "P" if v == l["line"] else ("W" if (v > l["line"]) == (l["side"] == "Over") else "L")
            res.append(l.get("result"))
        if "L" in res:
            x["result"], x["units"] = "L", -1.0
        elif all(res):
            live = [l for l in x["legs"] if l["result"] == "W"]
            if live:
                x["result"] = "W"
                x["units"] = rnd(math.prod(decimal(l["price"]) for l in live) - 1, 2)
            else:
                x["result"], x["units"] = "P", 0.0
    save(PARLAY_LOG, store)
    rec = {}
    for x in L:
        if x.get("result") in ("W", "L", "P"):
            for k in (x["type"], "All"):
                r = rec.setdefault(k, {"w": 0, "l": 0, "p": 0, "units": 0.0})
                r[{"W": "w", "L": "l", "P": "p"}[x["result"]]] += 1
                r["units"] = rnd(r["units"] + x.get("units", 0), 2)
    return {"record": rec, "recent": sorted([x for x in L if x.get("result")], key=lambda x: x["date"], reverse=True)[:30]}


def build_game_logs(idx, slate, stamp):
    """Last 15 games for every rotation player on a team in the active slate."""
    teams = {g["away"] for g in slate if g["status"] != "Final"} | {g["home"] for g in slate if g["status"] != "Final"}
    players = {}
    for games in idx.values():
        if games[-1]["t"] not in teams:
            continue
        played = [g for g in games if g["min"] >= 1]
        last5 = played[-5:]
        if len(played) < 3 or sum(g["min"] for g in last5) / len(last5) < 12:
            continue
        rows = [[(1 if g.get(c) is True else 0 if g.get(c) is False else g.get(c)) for c in GL_COLS] for g in played[-15:][::-1]]
        players[games[-1]["n"]] = {"team": games[-1]["t"], "rows": rows}
        tk = TRACK.get(norm(games[-1]["n"]))
        if tk:
            players[games[-1]["n"]]["trk"] = tk
    return {"updated": stamp, "cols": GL_COLS, "players": players}


def fetch_injuries(slate):
    j = get(f"{ESPN}/injuries")
    if not j:
        return None
    team_game = {}
    for g in slate:
        if g["status"] != "Final":
            for ab, nm in g["names"].items():
                team_game[nm] = (ab, g["id"])
    rows = []
    for t in j.get("injuries", []):
        hit = team_game.get(t.get("displayName"))
        if not hit:
            continue
        for i in t.get("injuries", []):
            det = i.get("details") or {}
            reason = " ".join(x for x in (det.get("side"), det.get("type") or det.get("location")) if x)
            if not reason:
                reason = (i.get("shortComment") or "").strip()[:80]
            rows.append({"player": (i.get("athlete") or {}).get("displayName", ""), "team": hit[0],
                         "status": i.get("status", ""), "reason": reason or "Undisclosed", "game": hit[1]})
    return rows


# -------------------------------------------------------------- settlement
STAT_VAL = {"PTS": lambda r: r["pts"], "REB": lambda r: r["reb"], "AST": lambda r: r["ast"], "3PM": lambda r: r["tpm"],
            "BLK": lambda r: r["blk"], "STL": lambda r: r["stl"], "PRA": lambda r: r["pts"] + r["reb"] + r["ast"],
            "PR": lambda r: r["pts"] + r["reb"], "PA": lambda r: r["pts"] + r["ast"], "RA": lambda r: r["reb"] + r["ast"]}


# ------------------------------------------------------------------ Hot & Cold (streaks, and whether they're real)
# For every rotation player on tonight's slate: last 5 / 10 / 15 averages by stat, plus two kinds of streaks:
#   line streaks:      over (or under) TONIGHT's DraftKings line in N straight games (4+)
#   threshold streaks: a round number (20+ points, 10+ rebounds...) in N straight games (5+)
# Each player gets an "is it real?" read from what's behind the numbers: minutes, usage, starter role and tracking
# chances (a real role change) vs shooting well above his season (likely to cool). Cold players whose minutes,
# usage and chances held steady while their shots stopped falling are tagged Buy low. Every featured streak is
# saved to data/streak_log.json and graded after the game, so each kind of streak builds its own record.
HC_STATS = ["PTS", "REB", "AST", "3PM", "PR", "PA", "RA", "PRA", "MIN"]
HC_VAL = {**STAT_VAL, "MIN": lambda r: r["min"]}
HC_MIN_AVG = {"PTS": 6, "REB": 3, "AST": 2, "3PM": 0.8, "PR": 9, "PA": 8, "RA": 5, "PRA": 12, "MIN": 12}
HC_THRESH = {"PTS": [10, 15, 20, 25, 30, 35], "REB": [5, 6, 8, 10, 12, 15], "AST": [3, 4, 6, 8, 10, 12], "3PM": [2, 3, 4, 5],
             "PR": [15, 20, 25, 30, 35, 40], "PA": [15, 20, 25, 30, 35, 40], "RA": [6, 8, 10, 12, 15, 18],
             "PRA": [20, 25, 30, 35, 40, 45, 50], "MIN": [24, 28, 32, 36]}
HC_LINE_MIN, HC_THRESH_MIN = 4, 5
STREAK_LOG = ROOT / "data" / "streak_log.json"
TRACK_FOR = {"AST": "POTENTIAL_AST", "PA": "POTENTIAL_AST", "RA": "REB_CHANCES", "REB": "REB_CHANCES", "PR": "REB_CHANCES",
             "PTS": "TOUCHES", "PRA": "TOUCHES", "3PM": "TOUCHES"}


def _ts(rows):
    a = sum(r.get("fga", 0) + 0.44 * r.get("fta", 0) for r in rows)
    return 100 * sum(r["pts"] for r in rows) / (2 * a) if a else None


def _avg(rows, f):
    return sum(f(r) for r in rows) / len(rows) if rows else 0.0


def hc_read(rs, stat):
    """Why is he hot or cold? Returns (signals_up, signals_down, luck, notes). rs = his games, newest first."""
    up, down, notes = 0, 0, []
    m5, m15 = _avg(rs[:5], lambda r: r["min"]), _avg(rs[:15], lambda r: r["min"])
    if m5 >= m15 + 3:
        up += 1; notes.append(f"Minutes up: {m5:.0f} last 5 vs {m15:.0f}")
    elif m5 <= m15 - 3:
        down += 1; notes.append(f"Minutes down: {m5:.0f} last 5 vs {m15:.0f}")
    u = [r.get("usg") for r in rs[:15] if r.get("usg") and r["min"] >= 10]
    if len(u) >= 8:
        u5, u15 = sum(u[:5]) / 5, sum(u) / len(u)
        if stat in ("PTS", "PR", "PA", "PRA", "3PM"):
            if u5 >= u15 + 3:
                up += 1; notes.append(f"Usage up: {u5:.0f}% last 5 vs {u15:.0f}%")
            elif u5 <= u15 - 3:
                down += 1; notes.append(f"Usage down: {u5:.0f}% last 5 vs {u15:.0f}%")
    rsft = role_shift(rs)
    if rsft > 0:
        up += 1; notes.append("Moved into the starting lineup")
    elif rsft < 0:
        down += 1; notes.append("Moved to the bench")
    tk, key = TRACK.get(norm(rs[0]["n"])) if rs else None, TRACK_FOR.get(stat)
    if tk and key and (tk.get("l10") or {}).get(key) and (tk.get("szn") or {}).get(key):
        a, b = tk["l10"][key], tk["szn"][key]
        lbl = {"POTENTIAL_AST": "potential assists", "REB_CHANCES": "rebound chances", "TOUCHES": "touches"}[key]
        if a >= b * 1.10:
            up += 1; notes.append(f"More {lbl}: {a:.1f} last 10 vs {b:.1f} season")
        elif a <= b * 0.90:
            down += 1; notes.append(f"Fewer {lbl}: {a:.1f} last 10 vs {b:.1f} season")
        else:
            notes.append(f"{lbl.capitalize()} steady: {a:.1f} last 10 vs {b:.1f} season")
    steady_chances = False
    if not (tk and key):                                   # no NBA tracking: chances from box scores
        _, _, tr = box_chances(rs[::-1])
        rs10, rsz = rs[:10], rs
        for k, ch, lbl, stats_ in (("reb", "rch", "rebound chances", ("REB", "PR", "RA", "PRA")),
                                   ("ast", "ach", "assist chances", ("AST", "PA", "RA", "PRA"))):
            if stat not in stats_ or k not in tr:
                continue
            a = sum(r.get(ch, 0) for r in rs10) / len(rs10); b = sum(r.get(ch, 0) for r in rsz) / len(rsz)
            if tr[k] >= 0.10:
                up += 1; notes.append(f"More {lbl}: {a:.1f} a game last 10 vs {b:.1f} season")
            elif tr[k] <= -0.10:
                down += 1; notes.append(f"Fewer {lbl}: {a:.1f} a game last 10 vs {b:.1f} season")
            else:
                steady_chances = True; notes.append(f"{lbl.capitalize()} steady: {a:.1f} a game last 10 vs {b:.1f} season")
    luck = 0
    if stat in ("PTS", "PR", "PA", "PRA", "3PM"):
        t5, tsz = _ts(rs[:5]), _ts(rs)
        if t5 is not None and tsz is not None:
            if t5 >= tsz + 6:
                luck = 1; notes.append(f"Shooting hot: {t5:.0f}% true shooting last 5 vs {tsz:.0f}% season")
            elif t5 <= tsz - 6:
                luck = -1; notes.append(f"Shooting cold: {t5:.0f}% true shooting last 5 vs {tsz:.0f}% season")
    return up, down, luck if luck else (-2 if steady_chances else 0), notes


def hc_tag(hot, up, down, luck):
    if hot:
        if up >= 1 and up > down:
            return "Real role change"
        if luck > 0:
            return "Shooting luck"
        return "No clear cause"
    if down >= 1 and down > up:
        return "Real drop"
    if down == 0 and luck < 0:                 # -1 = shooting cold, -2 = his chances held steady; role intact either way
        return "Buy low"
    return "No clear cause"


def _streak(vals, ok):
    n = 0
    for v in vals:
        if not ok(v):
            break
        n += 1
    return n


def build_hot_cold(idx, slate, props, t_iso, now):
    teams = {}
    for g in slate:
        if g["status"] == "Upcoming" and g["date"] == t_iso:
            teams[g["home"]] = g; teams[g["away"]] = g
    by_prop = {(norm(p["player"]), p["stat"]): p for p in props if p.get("dk")}
    players, streaks = [], []
    for key, games in idx.items():
        g = teams.get(games[-1]["t"])
        if not g:
            continue
        rs = [r for r in games if r["min"] >= 5][::-1]
        if len(rs) < 8 or _avg(rs[:5], lambda r: r["min"]) < 12:
            continue
        name, team = rs[0]["n"], rs[0]["t"]
        opp = g["away"] if team == g["home"] else g["home"]
        stats = {}
        for st in HC_STATS:
            f = HC_VAL[st]
            vals = [f(r) for r in rs[:15]]
            l5, l10, l15 = _avg(rs[:5], f), _avg(rs[:10], f), _avg(rs[:15], f)
            if l15 < HC_MIN_AVG[st]:
                continue
            up, down, luck, notes = hc_read(rs, st)
            hot = l5 >= l15
            pct = (l5 - l15) / l15 * 100 if l15 else 0.0
            tag_ = hc_tag(hot, up, down, luck) if abs(pct) >= 10 else "No clear cause"
            first = {"Shooting luck": "Shooting hot", "Buy low": ("Shooting cold", "steady"), "Real drop": ("down", "Fewer", "bench"),
                     "Real role change": ("up", "More", "starting")}.get(tag_)
            if first:
                keys = first if isinstance(first, tuple) else (first,)
                notes = sorted(notes, key=lambda n: not any(k in n for k in keys))
            row = {"l5": rnd(l5), "l10": rnd(l10), "l15": rnd(l15), "pct": rnd(pct, 1),
                   "tag": tag_,                                  # under 10% change isn't hot or cold
                   "why": notes}
            pr = by_prop.get((key, st))
            if pr:
                ctx = {"line": pr["dk"], "over": pr.get("over"), "under": pr.get("under"), "tier": (pr.get("tiers") or {}).get("tonight"),
                       "inj_out": pr.get("inj_out") or [], "model": pr.get("model")}
                sg = pr.get("sig") or {}
                for side, i in (("Over", 0), ("Under", 1)):
                    books = pr.get("books") or {"draftkings": [pr.get("over"), pr.get("under")]}
                    offers = {bk: px[i] for bk, px in books.items() if px[i] is not None}
                    if not offers or pr.get("p_over") is None:
                        continue
                    bk = max(offers, key=offers.get); px = offers[bk]
                    ctx["best_" + side.lower()] = [px, BOOK_NAMES.get(bk, bk)]
                    fair = side_fair(pr.get("books"), side) or (novig(pr.get("over"), pr.get("under")) if pr.get("over") and pr.get("under") else None)
                    if fair is not None and side == "Under" and not pr.get("books"):
                        fair = 1 - fair
                    pm = pr["p_over"] if side == "Over" else 1 - pr["p_over"]
                    hr = sum(1 for v in vals[:10] if (v > pr["dk"] if side == "Over" else v < pr["dk"])) / len(vals[:10])
                    b, _ = learned_chance("main", px, fair, pm, hr, side == "Under", st in ("PR", "PA", "RA", "PRA"), sg.get("mt", 0),
                                          sg.get("usg_tr", 0), sg.get("role", 0), sg.get("ch_tr", 0))
                    if b is not None:
                        ctx["win_" + side.lower()] = rnd(b * 100, 1)
                row["tonight"] = ctx
                # line streak vs tonight's line
                ov = _streak(vals, lambda v: v > pr["dk"]); un = _streak(vals, lambda v: v < pr["dk"])
                for side, n in (("Over", ov), ("Under", un)):
                    if n >= HC_LINE_MIN:
                        hit10 = sum(1 for v in vals[:10] if (v > pr["dk"] if side == "Over" else v < pr["dk"]))
                        streaks.append({"player": name, "team": team, "opp": opp, "game": g["id"], "eid": g["event_id"], "time": g["time"],
                                        "stat": st, "kind": "line", "side": side, "line": pr["dk"], "n": n, "hit10": hit10,
                                        "price": (ctx.get("best_" + side.lower()) or [pr.get("over" if side == "Over" else "under")])[0],
                                        "book": (ctx.get("best_" + side.lower()) or [None, "DraftKings"])[1],
                                        "win": ctx.get("win_" + side.lower()), "tag": hc_tag(side == "Over", up, down, luck) if side == "Over"
                                        else ("Real drop" if down > up else "No clear cause"),
                                        "label": f"{side} {pr['dk']:g} {st} in {n} straight"})
            # threshold streak: highest round number reached in HC_THRESH_MIN+ straight games
            best = None
            for th in HC_THRESH[st]:
                if th < 0.85 * l15:                     # only numbers at or above his usual: 10+ points means nothing for a 25-a-game scorer
                    continue
                n = _streak(vals, lambda v: v >= th)
                if n >= HC_THRESH_MIN:
                    best = (th, n)
            if best and not (pr and any(s["player"] == name and s["stat"] == st for s in streaks)):
                th, n = best
                streaks.append({"player": name, "team": team, "opp": opp, "game": g["id"], "eid": g["event_id"], "time": g["time"],
                                "stat": st, "kind": "threshold", "side": "Over", "line": th - 0.5, "n": n,
                                "hit10": sum(1 for v in vals[:10] if v >= th), "price": None, "win": None,
                                "tag": hc_tag(True, up, down, luck), "label": f"{th}+ {'minutes' if st == 'MIN' else st} in {n} straight"})
            stats[st] = row
        if stats:
            players.append({"player": name, "team": team, "opp": opp, "game": g["id"], "time": g["time"],
                            "min5": rnd(_avg(rs[:5], lambda r: r["min"])), "min15": rnd(_avg(rs[:15], lambda r: r["min"])),
                            "usg5": rnd(_avg(rs[:5], lambda r: r.get("usg", 0)), 1), "usg15": rnd(_avg(rs[:15], lambda r: r.get("usg", 0)), 1),
                            "stats": stats})
    for s in streaks:
        s["why"] = next((p["stats"][s["stat"]]["why"] for p in players if p["player"] == s["player"] and s["stat"] in p["stats"]), [])
    streaks.sort(key=lambda s: (s["kind"] != "line", -s["n"], -(s.get("win") or 0)))
    return {"date": t_iso, "players": players, "streaks": streaks}


def track_streaks(hc, slate, plog, now):
    """Save every featured streak (until its game tips) and grade it after the game: did the streak continue?"""
    store = load(STREAK_LOG, {"note": "Every featured Hot & Cold streak, graded after the game (did it continue?).", "streaks": []})
    L = store["streaks"]
    status = {g["event_id"]: g["status"] for g in slate}
    by_id = {x["id"]: x for x in L}
    for s in (hc or {}).get("streaks", []):
        sid = f"{hc['date']}|{s['player']}|{s['stat']}|{s['kind']}|{s['side']}"
        cur = by_id.get(sid)
        if cur and status.get(cur.get("eid"), "Final") != "Upcoming":
            continue                                    # locked at tip-off
        rec = {k: s[k] for k in ("player", "team", "game", "eid", "stat", "kind", "side", "line", "n", "tag", "price", "win")}
        rec.update(id=sid, date=hc["date"])
        if cur:
            cur.update(rec)
        else:
            L.append(rec); by_id[sid] = rec
    for x in L:
        if x.get("result") or x.get("eid") not in plog["games"]:
            continue
        row = next((r for r in plog["games"][x["eid"]]["players"] if norm(r["n"]) == norm(x["player"])), None)
        if row is None or row["min"] <= 0:
            x["result"], x["actual"] = "P", "Did not play"
            continue
        v = HC_VAL[x["stat"]](row)
        x["actual"] = v
        x["result"] = "P" if v == x["line"] else ("W" if (v > x["line"]) == (x["side"] == "Over") else "L")
    save(STREAK_LOG, store)
    rec = {}
    for x in L:
        if x.get("result") not in ("W", "L"):
            continue
        for k in (f"{x['kind']}|{x['tag']}", f"{x['kind']}|All", f"All|{x['tag']}", "All|All"):
            r = rec.setdefault(k, {"w": 0, "l": 0})
            r["w" if x["result"] == "W" else "l"] += 1
    recent = sorted([x for x in L if x.get("result")], key=lambda x: x["date"], reverse=True)[:60]
    return {"record": rec, "recent": recent, "total": len(L)}


def units_for(res, price):
    if res == "W":
        return rnd(price / 100 if price and price > 0 else 100 / -price if price else WIN_UNITS, 2)
    return -1.0 if res == "L" else 0.0


def implied(price):
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def ml_num(v):
    try:
        return int(str(v).replace("+", ""))
    except (TypeError, ValueError):
        return None


def grade_potd(history, plog):
    """Grade any Pick of the Day whose game has finished (props, spreads, totals and moneylines)."""
    for h in history:
        if h.get("result") or h["eid"] not in plog["games"]:
            continue
        g = plog["games"][h["eid"]]
        kind = h.get("type", "Prop")
        if kind == "Prop":
            row = next((r for r in g["players"] if norm(r["n"]) == norm(h["player"])), None)
            if row is None:
                h["result"], h["actual"], h["units"] = "P", "Did not play (void)", 0.0
                continue
            act = STAT_VAL[h["stat"]](row)
            over = h["side"] == "Over"
            h["result"] = "P" if act == h["line"] else ("W" if (act > h["line"]) == over else "L")
            h["actual"] = f"{act:g} {h['stat']}"
        else:
            pts = {g["home"]: g["home_pts"], g["away"]: g["away_pts"]}
            score = f"{g['away']} {g['away_pts']} - {g['home_pts']} {g['home']}"
            if kind == "Total":
                tot = g["home_pts"] + g["away_pts"]
                h["result"] = "P" if tot == h["line"] else ("W" if (tot > h["line"]) == (h["side"] == "Over") else "L")
                h["actual"] = f"Total {tot} ({score})"
            else:
                t = h["team"]
                opp = g["home"] if t == g["away"] else g["away"]
                margin = pts[t] - pts[opp]
                if kind == "Spread":
                    cover = margin + h["line"]
                    h["result"] = "P" if cover == 0 else ("W" if cover > 0 else "L")
                else:
                    h["result"] = "W" if margin > 0 else "L"
                h["actual"] = score
        h["units"] = units_for(h["result"], h.get("price"))
        h["graded_at"] = datetime.now(ET).strftime("%Y-%m-%d %I:%M %p ET")


def team_log(plog):
    """team -> list of (date, points for, points against), oldest first."""
    out = {}
    for g in sorted(plog["games"].values(), key=lambda x: x["date"]):
        out.setdefault(g["home"], []).append((g["date"], g["home_pts"], g["away_pts"]))
        out.setdefault(g["away"], []).append((g["date"], g["away_pts"], g["home_pts"]))
    return out


def _rate(vals, ok, n):
    sl = vals[:n]
    return (sum(1 for v in sl if ok(v)), len(sl)) if sl else (0, 0)


COMBO_KEYS = {"PTS": ("pts",), "REB": ("reb",), "AST": ("ast",), "3PM": ("tpm",), "BLK": ("blk",), "STL": ("stl",),
              "PRA": ("pts", "reb", "ast"), "PR": ("pts", "reb"), "PA": ("pts", "ast"), "RA": ("reb", "ast")}
TIER_NAME = {"tough": "top-10 defenses", "mid": "middle-10 defenses", "soft": "bottom-10 defenses"}


def defense_tiers(dfn, stat, q):
    """{team: 'tough'|'mid'|'soft'} for one prop stat against position q (team-level when q is unknown).
    Ranked by what each team allows; top 10 stingiest are 'tough', bottom 10 'soft'."""
    T = dfn.get("teams", {})
    keys = COMBO_KEYS.get(stat, ())
    if not T or not keys:
        return {}
    val = {}
    for t, r in T.items():
        src = (r.get("pos") or {}).get(q) if q else None
        src = src or r
        val[t] = sum(src[k] for k in keys) / len(keys)
    order = sorted(val, key=val.get)
    n = len(order)
    return {t: ("tough" if i < n / 3 else "soft" if i >= n - n / 3 else "mid") for i, t in enumerate(order)}


def add_tier_hits(props, idx, dfn):
    """#5 Matchup-aware hit rates: how the player did against defenses like tonight's (same third of the
    league in that stat vs his position), plus vs the toughest and softest thirds. Display + reasons only."""
    cache = {}
    for p in props:
        if p["stat"] not in STAT_VAL or not p.get("opp"):
            continue
        q = dfn.get("positions", {}).get(norm(p["player"]))
        ck = (p["stat"], q)
        if ck not in cache:
            cache[ck] = defense_tiers(dfn, p["stat"], q)
        tiers = cache[ck]
        if p["opp"] not in tiers:
            continue
        rows = [r for r in idx.get(norm(p["player"]), []) if r["min"] >= 5 and r.get("opp") in tiers]
        over = p.get("side", "Over") == "Over"
        res = {"tonight": tiers[p["opp"]]}
        for tier in ("tough", "mid", "soft"):
            vals = [STAT_VAL[p["stat"]](r) for r in rows if tiers[r["opp"]] == tier]
            hit = sum(1 for v in vals if (v > p["dk"] if over else v < p["dk"]))
            res[tier] = [hit, len(vals)]
        p["tiers"] = res


def tier_note(p):
    t = p.get("tiers")
    if not t:
        return None
    a, n = t[t["tonight"]]
    side = "over" if p["edge"] > 0 else "under"
    if not n:
        return f"{p['opp']} ranks among the {TIER_NAME[t['tonight']]} for {p['stat']}; no games against that tier yet"
    return f"{p['opp']} ranks among the {TIER_NAME[t['tonight']]} for {p['stat']}; he went {side} {p['dk']:g} in {a} of {n} games against that tier"


def market_now(bet, games, props):
    """The current DraftKings line and price for a saved bet (from this run's data, no extra API calls)."""
    if bet.get("type") == "Prop":
        p = next((x for x in props if x["game"] == bet["game"] and x["stat"] == bet.get("stat")
                  and norm(x["player"]) == norm(bet.get("player", ""))), None)
        if not p:
            return None
        px = p.get("over") if bet["side"] == "Over" else p.get("under")
        return (p["dk"], px) if px is not None else None
    row = next((r for r in games if r["id"] == bet["game"] and r["date"] == bet["date"]), None)
    dk = (row or {}).get("dk") or {}
    try:
        if bet["type"] == "Spread":
            hs = float(dk["spread"])
            home = bet["team"] == row["home"]
            return (hs if home else -hs, dk.get("spread_px_home" if home else "spread_px_away") or -110)
        if bet["type"] == "Total":
            return (float(dk["total"]), dk.get("over_px" if bet["side"] == "Over" else "under_px") or -110)
        if bet["type"] == "Moneyline":
            px = ml_num(dk.get("ml_home" if bet["team"] == row["home"] else "ml_away"))
            return (0, px) if px is not None else None
    except (KeyError, TypeError, ValueError):
        return None
    return None


def track_clv(entries, games, props, slate, now):
    """#6 Closing line value. While a bet's game has not tipped, keep copying the latest DraftKings line into
    close_line / close_price; once it tips that is the closing number. clv.line > 0 means the line moved our
    way (e.g. our Over 22.5 closed at 23.5); clv.price > 0 means the price got more expensive after we
    took it, in points of implied probability. Beating the close over time is the best sign of real edges."""
    status = {g["event_id"]: g["status"] for g in slate}
    for e in entries:
        if e.get("result"):
            if e.get("clv") and not e["clv"].get("final"):
                e["clv"]["final"] = True              # graded: the last line we saw before tip is the close
            continue
        if not e.get("price"):
            continue
        e.setdefault("open_line", e.get("line"))
        e.setdefault("open_price", e.get("price"))
        if status.get(e.get("eid")) == "Upcoming":
            cur = market_now(e, games, props)
            if cur:
                e["close_line"], e["close_price"] = cur
                e["close_at"] = now.strftime("%Y-%m-%d %I:%M %p ET")
        if e.get("close_price") is None:
            continue
        ol, cl = e.get("open_line") or 0, e.get("close_line") or 0
        if e["type"] == "Moneyline":
            lm = 0.0
        elif e["type"] == "Spread":
            lm = ol - cl                                    # we hold +7.5 and it closes +6.5: beat it by 1
        else:
            lm = (cl - ol) if e["side"] == "Over" else (ol - cl)
        pm = (implied(e["close_price"]) - implied(e["open_price"])) * 100
        e["clv"] = {"line": rnd(lm, 1), "price": rnd(pm, 1), "beat": bool(lm > 0 or (lm == 0 and pm > 0.5)),
                    "final": status.get(e.get("eid")) != "Upcoming"}


def clv_summary(entries):
    done = [e for e in entries if e.get("clv") and e["clv"].get("final")]
    if not done:
        return {"bets": 0}
    return {"bets": len(done), "beat": sum(1 for e in done if e["clv"]["beat"]),
            "avg_line": rnd(sum(e["clv"]["line"] for e in done) / len(done), 2),
            "avg_price": rnd(sum(e["clv"]["price"] for e in done) / len(done), 2)}


def carry_open(new, old):
    """When a re-pick lands on the same bet, keep the first price we posted so CLV is measured from it."""
    if new and old and new.get("label") == old.get("label"):
        for k in ("open_line", "open_price", "first_picked_at"):
            if old.get(k) is not None:
                new[k] = old[k]
        new.setdefault("first_picked_at", old.get("first_picked_at") or old.get("picked_at"))
    return new


def with_residual(state, player, stat, base):
    """Learning loop: nudge a projection by the player's recent miss on that stat (alpha fades as games are
    learned), capped at +/-15% so it can never swing a line drastically. Done here, once, so the page, the picks
    and the grading all use the same number."""
    res = state["residuals"]["player"].get(f"{player}|{stat}", 0.0)
    a = state["residuals"].get("alpha", 0.35)
    if not res or abs(res) <= 0.1:
        return base
    return rnd(base + max(-0.15 * base, min(0.15 * base, a * res)))


def p_over_for(stat, mean, line, hist):
    """Model chance of going over, same distribution the picks use (saved so calibration can grade it)."""
    if stat not in STAT_VAL:
        return None
    vals = [STAT_VAL[stat](r) for r in hist if r["min"] >= 5][-15:]
    return rnd(prob_over(stat, mean, line, vals), 3)


def sched_ctx(row, team):
    """Spread (DraftKings when posted, else the model) and rest days for `team` in this game row."""
    dk = (row or {}).get("dk") or {}
    try:
        spread = float(dk.get("spread"))
    except (TypeError, ValueError):
        spread = (row or {}).get("model", {}).get("spread")
    rest = (row or {}).get("rest") or {}
    side = "home" if team == (row or {}).get("home") else "away"
    return {"spread": spread, "rest": rest.get(side), "opp_rest": rest.get("away" if side == "home" else "home")}


def sched_note(p):
    return "Game script / rest: " + ", ".join(p.get("sched_notes") or []) + f" (net {'+' if p['sched'] > 0 else ''}{p['sched']:g}%)"


def matchup_note(p):
    m, opp = p.get("matchup"), p.get("opp")
    if m is None or not opp:
        return "Matchup: not adjusted"
    if abs(m) < 1:
        return f"Matchup vs {opp}: neutral for {p['stat']} (defense and pace about league average)"
    good = (m > 0) == (p["edge"] > 0)
    return (f"Matchup vs {opp}: {'+' if m > 0 else ''}{m:g}% to his {p['stat']} projection from their defense and pace"
            f" ({'helps' if good else 'works against'} the {'over' if p['edge'] > 0 else 'under'})")


def injury_note(p):
    who = ", ".join(p.get("inj_out") or []) or "teammates"
    m = p["injury"]
    return f"Teammate injury boost: {who} out, {'+' if m > 0 else ''}{m:g}% to his {p['stat']} projection (extra minutes and usage)"


def best_price_note(p, over, price):
    px, book = p["best_over" if over else "best_under"]
    if px is None or price is None or px <= price:
        return None
    return f"Best price: {fmt_px(px)} at {BOOK_NAMES.get(book, book)} (DraftKings {fmt_px(price)}; the record is graded at DraftKings)"


def pick_of_the_day(props, games, slate, idx, plog, injuries, today_iso, paused=None):
    """Rank every bet on today's board (player props, spreads, totals, moneylines). Returns (pick, runners_up).

    Every candidate needs real support from recent results, a sane edge (very large edges usually mean the
    model is missing news) and a playable price. Score = 55% recent hit rate + 45% edge size, on a 0-100 scale.
    """
    ev = {g["id"]: g for g in slate}
    hurt = {norm(i["player"]): i["status"] for i in injuries}
    tl = team_log(plog)
    cands = []

    def base(g, row):
        return {"date": today_iso, "eid": g["event_id"], "game": row["id"], "time": row["time"],
                "home": row["home"], "away": row["away"]}

    def score_of(h5, h10, h15, edge_part):
        return rnd((0.55 * (0.5 * h10 + 0.25 * h5 + 0.25 * h15) + 0.45 * min(edge_part, 1)) * 100, 1)

    # ---- player props
    for p in props:
        g = ev.get(p["game"])
        if not g or g["status"] != "Upcoming" or g["date"] != today_iso or not p["dk"]:
            continue
        if norm(p["player"]) in hurt or p["stat"] not in STAT_VAL or p["stat"] in (paused or {}):
            continue
        over = p["edge"] > 0
        price = p.get("over") if over else p.get("under")
        if price is None or not (-250 <= price <= 150):
            continue
        hist = [r for r in idx.get(norm(p["player"]), []) if r["min"] >= 5]
        if len(hist) < 8:
            continue
        rs = hist[::-1]
        vals = [STAT_VAL[p["stat"]](r) for r in rs]
        ok = (lambda v: v > p["dk"]) if over else (lambda v: v < p["dk"])
        (a5, n5), (a10, n10), (a15, n15) = _rate(vals, ok, 5), _rate(vals, ok, 10), _rate(vals, ok, 15)
        epct = abs(p["edge"]) / p["dk"]
        m5 = sum(r["min"] for r in rs[:5]) / n5
        m15 = sum(r["min"] for r in rs[:15]) / n15
        # Very large edges usually mean the model is missing news. A teammate injury boost IS that news, so the
        # part of the edge it explains does not count against the 40% ceiling.
        inj = (p.get("injury") or 0) / 100 if over else 0.0
        # Loose on purpose: the learned win chance (see the pick brain) decides which of these is best. Hit-rate and
        # edge rules used to do that and picked the bets the model was most wrong about.
        if a10 / n10 < 0.4 or not (0.03 <= epct <= 0.40 + inj) or m5 < 20 or m5 < m15 - 6:
            continue
        side = "Over" if over else "Under"
        row = next(r for r in games if r["id"] == p["game"])
        cands.append({**base(g, row), "type": "Prop", "player": p["player"], "team": p["team"], "stat": p["stat"],
                      "side": side, "line": p["dk"], "price": price, "model": p["model"], "edge": p["edge"],
                      "edge_pct": rnd(epct * 100, 1), "label": f"{p['player']} {side} {p['dk']:g} {p['stat']}", "mt": rnd((m5 - m15) / 10, 3),
                      "role": role_shift(rs), "usg_tr": usage_trend(rs), "books": p.get("books"), "sig": p.get("sig"),
                      "opp_price": p.get("under") if over else p.get("over"),
                      "old_ok": price >= -160 and a10 / n10 >= 0.6 and epct >= 0.06,
                      "best": p.get("best_over" if over else "best_under"),
                      "hits": {"l5": [a5, n5], "l10": [a10, n10], "l15": [a15, n15]},
                      "chart": {"vals": vals[:10][::-1], "line": p["dk"], "side": side, "label": p["stat"],
                                "opps": [r.get("opp") for r in rs[:10]][::-1]},
                      "score": score_of(a5 / n5, a10 / n10, a15 / n15, epct / 0.25),
                      "reasons": [f"Model projects {p['model']:g} {p['stat']} vs a line of {p['dk']:g} ({'+' if p['edge'] > 0 else ''}{p['edge']:g}, {round(epct * 100)}% edge)",
                                  f"Went {side.lower()} the line in {a10} of his last {n10} games ({a5}/{n5} in the last 5)",
                                  f"Averaging {sum(vals[:n5]) / n5:.1f} over the last 5 and {sum(vals[:n15]) / n15:.1f} over the last {n15}",
                                  f"Minutes steady: {m5:.0f} per game over the last 5 ({m15:.0f} over the last {n15})",
                                  *([p["role_note"]] if p.get("role_note") else []),
                                  *([p["usage_note"]] if p.get("usage_note") and p["stat"] in ("PTS", "PR", "PA", "PRA") else []),
                                  *[t for t in (p.get("trk_notes") or []) if ("assist" in t and "A" in p["stat"].replace("PTS", ""))
                                    or ("rebound" in t and "R" in p["stat"]) or ("touches" in t and p["stat"] in ("PTS", "PA", "PRA"))],
                                  matchup_note(p),
                                  *([tier_note(p)] if p.get("tiers") else []),
                                  *([injury_note(p)] if p.get("injury") else []),
                                  *([sched_note(p)] if abs(p.get("sched") or 0) >= 1 else []),
                                  *[x for x in [best_price_note(p, over, price) if p.get("best_over" if over else "best_under") else None] if x],
                                  "Not on the injury report at pick time"]})

    # ---- game bets
    for row in games:
        g = ev.get(row["id"])
        dk = row.get("dk") or {}
        if not g or g["status"] != "Upcoming" or g["date"] != today_iso or dk.get("spread") in (None, "N/A") or not dk.get("total"):
            continue
        H, A = row["home"], row["away"]
        th, ta = tl.get(H, [])[::-1], tl.get(A, [])[::-1]            # newest first
        if len(th) < 6 or len(ta) < 6:
            continue
        rest = row.get("rest") or {}
        rest_txt = []
        for t, side_key in ((A, "away"), (H, "home")):
            d = rest.get(side_key)
            if d == 0:
                rest_txt.append(f"{t} on a back-to-back")
            elif d is not None and d >= 2:
                rest_txt.append(f"{t} on {d} days rest")
        model_margin = -row["model"]["spread"]                       # home perspective
        hs = float(dk["spread"])

        # spread
        se = row.get("spread_edge", 0)
        if 1.5 <= abs(se) <= 6 and "Spread" not in (paused or {}) and dk.get("spread_px_home" if se > 0 else "spread_px_away"):
            home_pick = se > 0
            team, opp = (H, A) if home_pick else (A, H)
            line = hs if home_pick else -hs
            price = dk.get("spread_px_home" if home_pick else "spread_px_away") or -110
            margins = [f - a for _, f, a in (th if home_pick else ta)]
            ok = lambda m: m + line > 0
            (a5, n5), (a10, n10), (a15, n15) = _rate(margins, ok, 5), _rate(margins, ok, 10), _rate(margins, ok, 15)
            if a10 / n10 >= 0.4 and price >= -250:
                mm = model_margin if home_pick else -model_margin
                cands.append({**base(g, row), "type": "Spread", "old_ok": a10 / n10 >= 0.6 and price >= -160,
                              "opp_price": dk.get("spread_px_away" if home_pick else "spread_px_home"), "team": team, "side": "Cover", "line": line, "price": price,
                              "model": rnd(mm), "edge": rnd(abs(se)), "edge_pct": None, "label": f"{team} {sgn(line)}",
                              "hits": {"l5": [a5, n5], "l10": [a10, n10], "l15": [a15, n15]},
                              "chart": {"vals": margins[:10][::-1], "line": -line, "side": "Over", "label": f"{team} margin"},
                              "score": score_of(a5 / n5, a10 / n10, a15 / n15, abs(se) / 4),
                              "reasons": [f"Model has {team} {'winning' if mm > 0 else 'losing'} by {abs(mm):.1f}; the line is {team} {sgn(line)} ({abs(se):g}-point edge)",
                                          f"{team} would have covered {sgn(line)} in {a10} of their last {n10} games ({a5}/{n5} in the last 5)",
                                          f"{team} average margin: {sum(margins[:n5]) / n5:+.1f} over the last 5, {sum(margins[:n15]) / n15:+.1f} over the last {n15}"] + rest_txt})

        # total
        te = row.get("total_edge", 0)
        if 3 <= abs(te) <= 12 and "Total" not in (paused or {}) and dk.get("over_px" if te > 0 else "under_px"):
            over = te > 0
            line = float(dk["total"])
            price = dk.get("over_px" if over else "under_px") or -110
            tot = [f + a for _, f, a in th]
            tot2 = [f + a for _, f, a in ta]
            ok = (lambda v: v > line) if over else (lambda v: v < line)
            def both(n):
                a1, n1 = _rate(tot, ok, n); a2, n2 = _rate(tot2, ok, n)
                return a1 + a2, n1 + n2
            (a5, n5), (a10, n10), (a15, n15) = both(5), both(10), both(15)
            if a10 / n10 >= 0.4 and price >= -250:
                side = "Over" if over else "Under"
                mixed = [round((x + y) / 2, 1) for x, y in zip(tot[:10], tot2[:10])][::-1]
                cands.append({**base(g, row), "type": "Total", "old_ok": a10 / n10 >= 0.6 and price >= -160,
                              "opp_price": dk.get("under_px" if over else "over_px"), "team": H, "side": side, "line": line, "price": price,
                              "model": row["model"]["total"], "edge": rnd(abs(te)), "edge_pct": None, "label": f"{A} @ {H} {side} {line:g}",
                              "hits": {"l5": [a5, n5], "l10": [a10, n10], "l15": [a15, n15]},
                              "chart": {"vals": mixed, "line": line, "side": side, "label": "avg game total, both teams"},
                              "score": score_of(a5 / n5, a10 / n10, a15 / n15, abs(te) / 8),
                              "reasons": [f"Model total {row['model']['total']:g} vs a line of {line:g} ({abs(te):g}-point edge)",
                                          f"{a10} of the two teams' last {n10} games went {side.lower()} {line:g}",
                                          f"{H} games average {sum(tot[:5]) / len(tot[:5]):.1f} total points over the last 5; {A} games {sum(tot2[:5]) / len(tot2[:5]):.1f}"] + rest_txt})

        # moneyline
        for team, opp, p_win, px in ((H, A, row["model"]["ml_home"], ml_num(dk.get("ml_home"))),
                                     (A, H, row["model"]["ml_away"], ml_num(dk.get("ml_away")))):
            if px is None or not (-250 <= px <= 250) or "Moneyline" in (paused or {}):
                continue
            imp = implied(px)
            edge = p_win - imp
            if not (0.04 <= edge <= 0.20):
                continue
            res = th if team == H else ta
            wins = [f - a for _, f, a in res]
            ok = lambda m: m > 0
            (a5, n5), (a10, n10), (a15, n15) = _rate(wins, ok, 5), _rate(wins, ok, 10), _rate(wins, ok, 15)
            if a10 / n10 < 0.5:
                continue
            evu = p_win * (px / 100 if px > 0 else 100 / -px) - (1 - p_win)
            cands.append({**base(g, row), "type": "Moneyline", "old_ok": True,
                          "opp_price": ml_num(dk.get("ml_away" if team == H else "ml_home")), "team": team, "side": "Win", "line": 0, "price": px,
                          "model": rnd(p_win * 100, 1), "edge": rnd(edge * 100, 1), "edge_pct": None, "label": f"{team} ML",
                          "hits": {"l5": [a5, n5], "l10": [a10, n10], "l15": [a15, n15]},
                          "chart": {"vals": wins[:10][::-1], "line": 0, "side": "Over", "label": f"{team} margin"},
                          "score": score_of(a5 / n5, a10 / n10, a15 / n15, edge / 0.10),
                          "reasons": [f"Model gives {team} a {p_win * 100:.0f}% chance to win; {sgn(px)} implies {imp * 100:.0f}% ({edge * 100:.1f}-point edge)",
                                      f"Expected value: {evu * 100:+.1f}% per unit at {sgn(px)}",
                                      f"{team} won {a10} of their last {n10} ({a5}/{n5} in the last 5)"] + rest_txt})

    cands.sort(key=lambda c: -c["score"])
    for c in cands:
        c["candidates_considered"] = len(cands)
    pick = cands[0] if cands else None
    key = lambda c: c.get("player") or c["game"] + c["type"]
    seen, alts = {key(pick) if pick else None}, []
    for c in cands[1:]:
        if key(c) in seen:
            continue
        seen.add(key(c)); alts.append(c)
        if len(alts) == 6:
            break
    return pick, alts, cands


# ------------------------------------------------------------------ win probability
def poisson_over(lam, line):
    """P(X > line) for Poisson(lam); line is a half number like 2.5."""
    k = int(math.floor(line))
    if lam <= 0:
        return 0.0
    term, cdf = math.exp(-lam), math.exp(-lam)
    for i in range(1, k + 1):
        term *= lam / i
        cdf += term
    return max(0.0, min(1.0, 1 - cdf))


COUNT_STATS = {"REB", "AST", "3PM", "BLK", "STL"}


def prob_over(stat, mean, line, vals=None):
    if stat in COUNT_STATS:
        return poisson_over(mean, line)
    sd = 1.0
    if vals and len(vals) >= 3:
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    sd = max(sd, 0.25 * mean, 2.0)            # single-game scoring is noisy; never trust a tiny sample sd
    return 1 - phi((line - mean) / sd)


# ------------------------------------------------------------------ calibration (honest win chances)
# The model's raw win chances run hot: picks it rated 80% have hit far less than that. Every win chance used to
# rank or show a pick goes through this map, built from every graded model lean in data/calibration.json.
# Thin buckets lean on the overall pattern (how much of the claimed edge has really shown up), and the map can
# only go up as the raw chance goes up. It updates itself after every run as more leans are graded.
CAL_K = 30
CAL_MAP = []
CAL_BLEND_MIN = 300   # graded leans on the blended win chance needed before the map switches to them


def blend_record(cal, p, res):
    """Grade the blended win chance (model + recent hit rate, the number picks are ranked on) so the
    calibration map can be built from the exact number it is applied to."""
    if res == "P" or p is None:
        return
    p = max(0.5, min(0.999, p))
    b = str(min(90, int(p * 100) // 5 * 5))
    r = cal.setdefault("blend", {}).setdefault(b, {"n": 0, "w": 0, "p": 0.0})
    r["n"] += 1; r["w"] += res == "W"; r["p"] = rnd(r["p"] + p, 3)


def build_cal_map(cal, market="ALL"):
    rows = [r for _, r in sorted(((cal or {}).get("buckets", {}).get(market) or {}).items(), key=lambda kv: int(kv[0])) if r.get("n", 0) > 0]
    if not rows:
        return []
    # share of the model's claimed edge (over 50%) that has actually shown up, across every lean
    n, w, pp = sum(r["n"] for r in rows), sum(r["w"] for r in rows), sum(r["p"] for r in rows)
    keep = max(0.0, min(1.0, (w - 0.5 * n) / (pp - 0.5 * n))) if pp - 0.5 * n > 1 else 1.0
    pts = []
    for r in rows:
        pavg = r["p"] / r["n"]
        prior = 0.5 + (pavg - 0.5) * keep         # thin buckets lean on the overall pattern, not the raw claim
        pts.append([pavg, (r["w"] + CAL_K * prior) / (r["n"] + CAL_K), r["n"] + CAL_K])
    merged = []                                   # pool adjacent violators: higher raw chance never maps lower
    for x, y, w in pts:
        merged.append([x * w, y * w, w])
        while len(merged) > 1 and merged[-2][1] / merged[-2][2] > merged[-1][1] / merged[-1][2]:
            a = merged.pop()
            merged[-1] = [merged[-1][0] + a[0], merged[-1][1] + a[1], merged[-1][2] + a[2]]
    return [(x / w, y / w) for x, y, w in merged]


def calibrate(p, cmap=None):
    """Raw chance (0-1) -> calibrated chance. Leans under 50% are mirrored."""
    cmap = CAL_MAP if cmap is None else cmap
    if not cmap or p is None:
        return p
    flip = p < 0.5
    q = 1 - p if flip else p
    if q <= cmap[0][0]:
        x0, y0 = cmap[0]
        y = 0.5 + (q - 0.5) * (y0 - 0.5) / (x0 - 0.5) if x0 > 0.5 else y0
    elif q >= cmap[-1][0]:
        y = cmap[-1][1]
    else:
        for (x0, y0), (x1, y1) in zip(cmap, cmap[1:]):
            if x0 <= q <= x1:
                y = y0 + (y1 - y0) * (q - x0) / (x1 - x0) if x1 > x0 else y1
                break
    y = max(0.3, min(0.97, y))
    return 1 - y if flip else y


# ------------------------------------------------------------------ pick trust (learns from its own picks)
# Pick of the Day and both ladder steps are judged by how the model's OWN PICKS have done, not by every lean on
# the board (most of those are bets it would never pick). After every graded pick it re-learns how much of the
# model's edge to trust: picks hitting more than the model said -> more trust, less -> less. Starts from a
# cautious prior worth PICK_TRUST_K picks, so a lucky or unlucky week only nudges it.
PICK_TRUST_PRIOR = 0.35   # share of the model's edge over 50% trusted before any picks are graded
PICK_TRUST_K = 30         # how many picks the prior is worth
PICK_TRUST = {"s": PICK_TRUST_PRIOR, "n": 0, "w": 0, "raw": None}


def _raw_of(b):
    """The blended raw win chance (0-1) a pick was ranked on (rebuilt from model chance + hit rate if not saved)."""
    if b.get("p_win_raw") is not None:
        return b["p_win_raw"] / 100
    if b.get("p_model") is None or not b.get("hits"):
        return None
    h = b["hits"].get("l15" if b.get("type") == "Prop" else "l10") or [0, 0]
    hr = h[0] / h[1] if h[1] else 0.5
    return 0.6 * b["p_model"] / 100 + 0.4 * hr


def learn_pick_trust(potd_hist, ladder_steps):
    graded = []
    for b in list(potd_hist) + [l for s in ladder_steps for l in (s.get("legs") or [s])]:
        raw = _raw_of(b)
        if b.get("result") in ("W", "L") and raw is not None:
            graded.append((max(raw, 1 - raw), b["result"] == "W"))
    n, w = len(graded), sum(1 for _, x in graded if x)
    edge = sum(r - 0.5 for r, _ in graded)
    s = (w - 0.5 * n + PICK_TRUST_K * PICK_TRUST_PRIOR * 0.2) / (edge + PICK_TRUST_K * 0.2)
    PICK_TRUST.update(s=max(0.0, min(1.0, s)), n=n, w=w, raw=rnd(100 * sum(r for r, _ in graded) / n, 1) if n else None)
    log(f"pick trust: {w}-{n - w} on graded picks (model said {PICK_TRUST['raw']}% on average); trusting {PICK_TRUST['s'] * 100:.0f}% of its edge")


def pick_chance(raw):
    flip = raw < 0.5
    q = 0.5 + (max(raw, 1 - raw) - 0.5) * PICK_TRUST["s"]
    return 1 - q if flip else q


def add_win_probs(cands):
    """Attach p_win: 60% model distribution + 40% recent hit rate (shrinks small samples toward the model), then
    scaled by how much of the model's edge its own graded picks have earned (see pick trust). p_win_raw keeps the
    unscaled number and p_honest the all-leans calibrated one (shown for reference)."""
    for c in cands:
        h = c["hits"]["l15"] if c["type"] == "Prop" else c["hits"]["l10"]
        hr = h[0] / h[1] if h[1] else 0.5
        if c["type"] == "Prop":
            po = prob_over(c["stat"], c["model"], c["line"], c["chart"]["vals"])
            pm = po if c["side"] == "Over" else 1 - po
        elif c["type"] == "Spread":
            pm = phi((c["model"] + c["line"]) / GAME_SD)
        elif c["type"] == "Total":
            po = 1 - phi((c["line"] - c["model"]) / 17.0)
            pm = po if c["side"] == "Over" else 1 - po
        else:
            pm = c["model"] / 100
        c["p_model"] = rnd(pm * 100, 1)
        raw = 0.6 * pm + 0.4 * hr
        c["p_win_raw"] = rnd(raw * 100, 1)
        c["p_honest"] = rnd(calibrate(raw) * 100, 1)
        fair = None
        if c["type"] == "Prop" and c.get("books"):
            i = 0 if c["side"] == "Over" else 1
            offers = {bk: px[i] for bk, px in c["books"].items() if px[i] is not None and -250 <= px[i] <= 150}
            if offers:
                bk = max(offers, key=offers.get)
                if offers[bk] > c["price"]:
                    c["dk_price"], c["price"], c["book"] = c["price"], offers[bk], bk
                    c["best"] = None
            fair = side_fair(c["books"], c["side"])
        if fair is None and c.get("opp_price") is not None:
            fair = novig(c["price"] if not c.get("dk_price") else c["dk_price"], c["opp_price"])
        h10 = c["hits"].get("l10") or [0, 0]
        sg = c.get("sig") or {}
        b, adj = learned_chance("game" if c["type"] != "Prop" else "main", c["price"], fair, pm, h10[0] / h10[1] if h10[1] else None,
                                c.get("side") == "Under", c.get("stat") in ("PR", "PA", "RA", "PRA"), c.get("mt") or 0,
                                c.get("usg_tr") or 0, c.get("role") or 0, sg.get("ch_tr", 0.0))
        c["p_fair"] = rnd(fair * 100, 1) if fair is not None else None
        c["p_adj"] = rnd(adj * 100, 1)
        c["p_win"] = rnd((b if b is not None else pick_chance(raw)) * 100, 1)
        c["learned"] = b is not None
        dec = 1 + (c["price"] / 100 if c["price"] > 0 else 100 / -c["price"])
        c["ev"] = rnd((c["p_win"] / 100 * dec - 1) * 100, 1)
        c.setdefault("rank_score", c.get("score", 0))   # the old pick score: only orders which games get alt lines
        c["score"] = c["p_win"]          # confidence = learned win chance (what bets like this have really hit)


def decimal(price):
    return 1 + (price / 100 if price > 0 else 100 / -price)


# ------------------------------------------------------------------ pick brain (learns after every game)
# Every win chance used to choose and show Pick of the Day, the Ladder and the Alt Parlay comes from here.
# Each run it re-learns, from every graded bet on record (thousands of model leans, every graded alt-line rung,
# every graded spread and total), how often bets like each candidate have REALLY won. It starts from the price
# (the book's own odds are the best single guide) and only moves away from it where results have shown a pattern:
# how much of the model's edge has held up, whether recent hit rates matter, overs vs unders, alt lines vs main
# lines, combo stats, minutes trends. Newer results count more (30-day half-life), and with few results it stays
# close to the price. More graded games -> it trusts what it has learned more. Tested walk-forward on Nov 10-Dec 6
# (each day predicted only from earlier days): it beat both the book's prices and the old win chances.
BRAIN_PATH = ROOT / "data" / "brain.json"
BRAIN_FEATS = ["base", "price odds", "model edge (main lines)", "recent hit rate vs price (main lines)", "under",
               "alt line", "combo stat", "minutes trend", "model edge (alt lines)", "recent hit rate vs price (alt lines)",
               "price odds (alt lines)", "game line", "usage trend", "starter shift", "market fair vs price", "chance trend"]
# Before any results: trust the price exactly, and where every book's prices are known, trust the market's fair
# price (with the cut removed) fully; results then move each weight only as far as they justify.
BRAIN_PRIOR = [0.0, 1.0] + [0.0] * (len(BRAIN_FEATS) - 4) + [1.0, 0.0]
BRAIN_RIDGE = 20.0         # how many (recent-weighted) results the prior is worth, per feature
BRAIN_HALF_LIFE = 30.0     # days: a result this old counts half as much as tonight's
BRAIN_MIN_ROWS = 500       # graded bets needed before the brain is used (until then the old pick-trust chances are)
BRAIN = {"w": None, "n": 0}
PICK_EV_FLOOR = -12.0      # never pick a bet the brain rates more than 12% worse than fair at its price


def value_ok(p, dec):
    """Playable price for a pick: the learned chance (0-1) times the payout isn't far below break-even.
    Books are sharp, so almost nothing is truly +EV once chances are honest; requiring that made the pickers
    chase the bets the model was most wrong about. Win chance now decides; this only blocks bad prices."""
    return (p * dec - 1) * 100 >= PICK_EV_FLOOR


def _lg(p):
    p = min(0.98, max(0.02, p))
    return math.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def prop_signals(games, stat):
    """The newer signals, saved with every bet so the brain can learn from real results whether they matter."""
    rs = [r for r in games if r["min"] >= 5][::-1]
    if len(rs) < 6:
        return {}
    _, _, tr = box_chances(games)
    ch = 0.0
    if stat in ("REB", "PR", "RA", "PRA") and "reb" in tr:
        ch += tr["reb"]
    if stat in ("AST", "PA", "RA", "PRA") and "ast" in tr:
        ch += tr["ast"]
    return {"usg_tr": usage_trend(rs), "role": role_shift(rs), "ch_tr": rnd(ch, 3),
            "mt": rnd((_avg(rs[:5], lambda r: r["min"]) - _avg(rs[:15], lambda r: r["min"])) / 10, 3)}


def side_fair(books, side, skip=None):
    """Market fair chance of one side (no-vig, sharper books weighted), or None."""
    f, n = market_fair(books, skip)
    if f is None or n < 3:
        return None
    return f if side == "Over" else 1 - f


def brain_x(kind, imp, pm, hr, under=0, combo=0, mt=0.0, usg_tr=0.0, role=0, fair=None, ch_tr=0.0):
    """kind: 'main' (main-line prop), 'alt' (alt-line rung) or 'game' (spread/total/moneyline).
    imp = book's implied chance of the bet, pm = our model's chance, hr = recent hit rate of this exact bet."""
    li = _lg(imp)
    e = max(-2.0, min(2.0, _lg(pm) - li)) if pm is not None else 0.0
    h = (hr - imp) if hr is not None else 0.0
    a, g = int(kind == "alt"), int(kind == "game")
    m = 1 - a
    sgn_side = -1.0 if under else 1.0                          # usage up / new starter help an over, hurt an under
    mvp = max(-1.0, min(1.0, _lg(fair) - li)) if fair is not None else 0.0     # market's fair price vs the price we'd get
    return [1.0, li, e * m, h * m, float(under), float(a), float(combo), max(-1.0, min(1.0, mt)), e * a, h * a, li * a, float(g),
            sgn_side * max(-1.0, min(1.0, usg_tr or 0.0)), sgn_side * float(role or 0), mvp, sgn_side * max(-1.0, min(1.0, ch_tr or 0.0))]


def brain_prob(x):
    w = BRAIN.get("w")
    return None if not w else _sig(sum(a * b for a, b in zip(w, x)))


def _hist_before(idx, player, d):
    return [r for r in idx.get(norm(player), []) if r["date"] < d and r["min"] >= 5][::-1]


def brain_rows(idx, plog):
    """Every graded bet we can learn from, as (date, features, won)."""
    rows = []
    COMBO = {"PR", "PA", "RA", "PRA"}
    for f in sorted(RECORDS_DIR.glob("bets_*.json")):
        for b in load(f, {}).get("bets", []):
            if b.get("source") != "Model bet" or b.get("result") not in ("W", "L") or b.get("price") is None:
                continue
            imp = implied(b["price"])
            if b.get("type") == "Prop":
                if b.get("stat") not in STAT_VAL or b.get("model") is None or not b.get("line"):
                    continue
                hist = _hist_before(idx, b["player"], b["date"])
                if len(hist) < 5:
                    continue
                vals = [STAT_VAL[b["stat"]](r) for r in hist]
                over = b.get("dir") == "Over"
                po = prob_over(b["stat"], b["model"], b["line"], vals[:15])
                v10 = vals[:10]
                r10 = sum(1 for v in v10 if (v > b["line"] if over else v < b["line"])) / len(v10)
                m5 = sum(r["min"] for r in hist[:5]) / len(hist[:5]); m15 = sum(r["min"] for r in hist[:15]) / len(hist[:15])
                sg = b.get("sig") or {}
                rows.append((b["date"], brain_x("main", imp, po if over else 1 - po, r10, not over, b["stat"] in COMBO, (m5 - m15) / 10,
                                                usage_trend(hist), role_shift(hist), b.get("fair"), sg.get("ch_tr", 0.0)), b["result"] == "W"))
            elif b.get("type") in ("Spread", "Total") and b.get("edge") is not None:
                pm = phi(abs(b["edge"]) / (GAME_SD if b["type"] == "Spread" else 17.0))
                rows.append((b["date"], brain_x("game", imp, pm, None), b["result"] == "W"))
    for a in load(ALT_LOG, {}).get("ladders", []):
        if a.get("value") is None or a.get("stat") not in STAT_VAL:
            continue
        hist = _hist_before(idx, a["player"], a["date"])
        vals = [STAT_VAL[a["stat"]](r) for r in hist][:15]
        for r in a.get("all_rungs") or []:
            line, price, p = r[0], r[1], r[2]
            imp = implied(price)
            if not (0.30 <= imp <= 0.93) or not vals:
                continue
            hr = sum(1 for v in vals if v > line) / len(vals)
            rows.append((a["date"], brain_x("alt", imp, p / 100, hr, 0, a["stat"] in COMBO, 0.0, usage_trend(hist), role_shift(hist)), a["value"] > line))
    return rows


def learn_brain(idx, plog, today):
    """Re-fit the brain on every graded bet so far (recent ones count more). Runs every update, so each newly
    graded game changes tomorrow's chances. Saves what it learned to data/brain.json for the site."""
    rows = brain_rows(idx, plog)
    n = len(rows)
    info = {"n": n, "updated": datetime.now(ET).strftime("%Y-%m-%d %I:%M %p ET"), "active": n >= BRAIN_MIN_ROWS}
    if n < BRAIN_MIN_ROWS:
        BRAIN.update(w=None, n=n)
        log(f"brain: only {n} graded bets, not enough to learn from yet")
        save(BRAIN_PATH, info, indent=1)
        return info
    W = [0.5 ** (max(0, (today - date.fromisoformat(d)).days) / BRAIN_HALF_LIFE) for d, _, _ in rows]
    try:
        import numpy as np
        X = np.array([x for _, x, _ in rows]); Y = np.array([float(y) for _, _, y in rows]); Wt = np.array(W)
        prior = np.array(BRAIN_PRIOR); w = prior.copy()
        for _ in range(25):                                   # Newton steps on ridge logistic regression
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            g = X.T @ (Wt * (p - Y)) + BRAIN_RIDGE * (w - prior)
            H = (X * (Wt * p * (1 - p))[:, None]).T @ X + BRAIN_RIDGE * np.eye(len(w))
            step = np.linalg.solve(H, g)
            w = w - step
            if np.abs(step).max() < 1e-6:
                break
        w = [float(v) for v in w]
    except ImportError:                                       # no numpy: plain gradient descent (slower)
        w = BRAIN_PRIOR[:]
        sw = sum(W)
        for _ in range(300):
            g = [0.0] * len(w)
            for (_, x, y), wt in zip(rows, W):
                e = (_sig(sum(a * b for a, b in zip(w, x))) - y) * wt
                for j, v in enumerate(x):
                    g[j] += e * v
            w = [wj - 2.0 * (gj + BRAIN_RIDGE * (wj - pj)) / sw for wj, gj, pj in zip(w, g, BRAIN_PRIOR)]
    BRAIN.update(w=w, n=n)
    # how it has done lately: last 14 days, brain chance vs actual
    recent = [(brain_prob(x), y) for d, x, y in rows if (today - date.fromisoformat(d)).days <= 14]
    if recent:
        info["recent"] = {"n": len(recent), "said": rnd(100 * sum(p for p, _ in recent) / len(recent), 1),
                          "hit": rnd(100 * sum(1 for _, y in recent if y) / len(recent), 1)}
    info["weights"] = {k: rnd(v, 3) for k, v in zip(BRAIN_FEATS, w)}
    info["by_kind"] = {k: sum(1 for _, x, _ in rows if (x[5] == 1) == (k == "alt") and (x[11] == 1) == (k == "game"))
                       for k in ("main", "alt", "game")}
    log(f"brain: learned from {n} graded bets ({info['by_kind']}); weights " + ", ".join(f"{k} {v:+.2f}" for k, v in info["weights"].items()))
    save(BRAIN_PATH, info, indent=1)
    return info


def learned_chance(kind, price, fair, pm, hr, under=False, combo=False, mt=0.0, usg_tr=0.0, role=0, ch_tr=0.0):
    """Win chance used to pick: the market's fair chance (every book, cut removed) or, without it, DraftKings' price
    with the cut removed, plus what the brain has learned the signals are worth on top of that (at most +/-5 points).
    The brain's own overall level is left out: it was learned from prices with the cut still in."""
    base = fair
    if not BRAIN.get("w"):
        return base, 0.0
    imp = implied(price)
    full = brain_prob(brain_x(kind, imp, pm, hr, under, combo, mt, usg_tr, role, fair, ch_tr))
    plain = brain_prob(brain_x(kind, imp, imp, imp if hr is not None else None, under, combo, 0.0, 0.0, 0, fair, 0.0))
    adj = max(-0.05, min(0.05, full - plain))
    if base is None:
        return full, adj
    return min(0.97, max(0.03, base + adj)), adj


def brain_for(c):
    """Learned win chance (0-1) for a candidate bet, or None when the brain isn't active yet."""
    if not BRAIN.get("w") or c.get("price") is None:
        return None
    imp = implied(c["price"])
    if c.get("kind") == "alt":
        h = c.get("alt_hit") or [0, 0]
        hr = h[0] / h[1] if h[1] else None
        return brain_prob(brain_x("alt", imp, (c.get("p_model") or 50) / 100, hr, 0, c.get("stat") in ("PR", "PA", "RA", "PRA"),
                                  0.0, c.get("usg_tr") or 0, c.get("role") or 0))
    h = (c.get("hits") or {}).get("l10") or [0, 0]
    hr = h[0] / h[1] if h[1] else None
    if c.get("type") == "Prop":
        return brain_prob(brain_x("main", imp, c["p_model"] / 100, hr, c.get("side") == "Under", c.get("stat") in ("PR", "PA", "RA", "PRA"),
                                  c.get("mt") or 0, c.get("usg_tr") or 0, c.get("role") or 0))
    return brain_prob(brain_x("game", imp, c["p_model"] / 100, None))



# ------------------------------------------------------------------ ladder challenge
def bet_key(b):
    """What makes two picks 'the same play': the same player (any stat), or the same game bet type."""
    if not b:
        return None
    return ("P", norm(b["player"])) if b.get("player") else ("G", b.get("game"), b.get("type"))


def step_keys(step):
    """bet_key of every bet in a ladder step (each leg of a parlay step)."""
    if not step:
        return set()
    return {bet_key(l) for l in step.get("legs") or [step]} - {None}


def step_eids(step):
    return [l["eid"] for l in step.get("legs") or [step] if l.get("eid")]


# ------------------------------------------------------------------ keep today's picks steady
# Once today's Pick of the Day or ladder step is posted it stays put until its game tips, unless
#   (a) one of its bets is gone: the player was ruled out, or the bet flipped sides or lost its value, or
#   (b) a new pick clearly beats it on the same measure the picker uses (small shifts between refreshes don't count).
POTD_SWAP_MARGIN = 3.0     # Pick of the Day: percentage points of learned win chance a new pick must win by
STEP_SWAP_PTS = 3.0        # ladder singles and Alt Parlay steps: percentage points of win chance a new step must win by
STEP_SWAP_EFF = 1.05       # ladder steps with a parlay on either side: 5% better ladder efficiency


def same_bet_key(b, with_line=False):
    """The exact bet (player + stat + side, or game + bet type + side), unlike bet_key which is any bet on that player."""
    k = (norm(b["player"]) if b.get("player") else b.get("game"), b.get("type"), b.get("stat"), b.get("side"), b.get("team"))
    return k + (b.get("line"),) if with_line else k


def current_legs(prev, cands, with_line=False, strict=False):
    """Today's earlier pick as it stands on the board now: the current version of each of its bets, or None if any
    of them is gone (player ruled out, game started, bet flipped sides, or it no longer has positive value)."""
    by = {}
    for c in cands:
        by.setdefault(same_bet_key(c, with_line), c)
    cur = [by.get(same_bet_key(l, with_line)) for l in prev.get("legs") or [prev]]
    if not cur or any(c is None or (c.get("ev", -1) <= 0 if strict else c.get("ev", -100) < PICK_EV_FLOOR) for c in cur):
        return None
    return cur


def _step_eff(legs):
    return ladder_efficiency(math.prod(_shrunk(l["p_win"]) for l in legs), math.prod(decimal(l["price"]) for l in legs))


def keep_step(prev, cur, alt):
    """Rebuild today's earlier ladder step from the current versions of its bets (fresh prices and chances), or
    None if it no longer passes that ladder's own rules."""
    dec = math.prod(decimal(c["price"]) for c in cur)
    if alt:
        p_adj = math.prod(_alt_adj(c) for c in cur)
        ok = p_adj >= ALT_LAD_MIN_WIN and p_adj * dec > 1 and (1.5 <= dec <= 2.2 if len(cur) > 1 else -200 <= cur[0]["price"] <= 120)
    elif len(cur) == 1:
        ok = -200 <= cur[0]["price"] <= 120
    else:
        p_s = math.prod(_shrunk(c["p_win"]) for c in cur)
        ok = all(c["p_win"] >= PARLAY_LEG_MIN and -300 <= c["price"] <= 120 for c in cur) and p_s >= PARLAY_MIN_WIN and value_ok(p_s, dec)
    if not ok:
        return None
    if len(cur) == 1:
        return {**cur[0], "why_step": prev.get("why_ladder")}
    p_raw = math.prod(c["p_win"] / 100 for c in cur)
    step = {k: prev[k] for k in ("type", "label", "game", "eid", "time", "home", "away", "side", "line", "reasons", "why_parlay") if k in prev}
    step.update({"legs": [{k: c[k] for k in LEG_KEYS if k in c} for c in cur], "price": american(dec),
                 "p_win": rnd(p_raw * 100, 1), "p_model": rnd(math.prod(c.get("p_model", c["p_win"]) / 100 for c in cur) * 100, 1),
                 "ev": rnd((p_raw * dec - 1) * 100, 1), "score": rnd(min(c.get("score", 0) for c in cur), 1),
                 "why_step": prev.get("why_ladder")})
    return step


def clearly_better(new, kept_legs, alt):
    """Does the new step beat today's earlier one by a clear margin, on the measure that ladder picks by?"""
    new_legs = new.get("legs") or [new]
    if alt:
        return math.prod(_alt_adj(l) for l in new_legs) * 100 >= math.prod(_alt_adj(l) for l in kept_legs) * 100 + STEP_SWAP_PTS
    if len(new_legs) == 1 and len(kept_legs) == 1:
        return new["p_win"] >= kept_legs[0]["p_win"] + STEP_SWAP_PTS
    return _step_eff(new_legs) >= _step_eff(kept_legs) * STEP_SWAP_EFF


def american(dec):
    return int(round((dec - 1) * 100)) if dec >= 2 else int(round(-100 / (dec - 1)))


# Multi-pick ladder steps: allowed, never required. A 2-3 leg parlay (each leg from a different game) replaces the
# single bet only when it gives a better chance of finishing the ladder. Model win chances run hot (see calibration),
# so both options are compared on win chances shrunk toward 50%, which costs parlays more than singles.
PARLAY_SHRINK = 1.0          # win chances are calibrated now (see calibrate), so no extra shrink
PARLAY_MIN_WIN = 0.45        # calibrated chance the whole parlay hits
PARLAY_LEG_MIN = 60          # every leg's own calibrated win chance (%)
PARLAY_MARGIN = 1.05         # must beat the single by 5% to be worth the extra legs


def _shrunk(p_pct):
    return 0.5 + (p_pct / 100 - 0.5) * PARLAY_SHRINK


def ladder_efficiency(p, dec):
    """ln(payout) / -ln(win chance): higher means fewer, safer steps to the goal (better odds of finishing)."""
    return math.log(dec) / -math.log(p) if 0 < p < 1 and dec > 1 else 0.0


def ladder_parlay(cands, avoid, single):
    from itertools import combinations
    best_leg = {}
    for c in cands:
        if c.get("ev", -100) < PICK_EV_FLOOR or c.get("p_win", 0) < PARLAY_LEG_MIN or not (-300 <= c["price"] <= 120) or bet_key(c) in avoid:
            continue
        cur = best_leg.get(c["eid"])
        if cur is None or (c["p_win"], c["ev"]) > (cur["p_win"], cur["ev"]):
            best_leg[c["eid"]] = c                       # one leg per game, so the legs don't move together
    pool = sorted(best_leg.values(), key=lambda c: (-c["p_win"], -c["ev"]))[:8]
    best, best_eff = None, 0.0
    for n in (2, 3):
        for legs in combinations(pool, n):
            p = math.prod(_shrunk(l["p_win"]) for l in legs)
            dec = math.prod(decimal(l["price"]) for l in legs)
            if p < PARLAY_MIN_WIN or not value_ok(p, dec):
                continue
            e = ladder_efficiency(p, dec)
            if e > best_eff:
                best, best_eff = legs, e
    if not best:
        return None
    single_eff = ladder_efficiency(_shrunk(single["p_win"]), decimal(single["price"])) if single else 0.0
    if best_eff <= single_eff * PARLAY_MARGIN:
        return None
    return best, best_eff, single_eff


LEG_KEYS = ("type", "label", "game", "eid", "time", "home", "away", "side", "line", "price", "model", "edge", "edge_pct",
            "hits", "chart", "reasons", "p_win", "p_model", "ev", "score", "player", "team", "stat", "best", "book", "dk_price", "p_fair")


def grade_parlay(st, plog):
    """A parlay step wins only if every leg wins. A pushed or voided leg drops out and the payout shrinks."""
    grade_potd(st["legs"], plog)
    res = [l.get("result") for l in st["legs"]]
    if "L" in res:
        st["result"] = "L"
    elif all(res):
        live = [l for l in st["legs"] if l["result"] == "W"]
        if live:
            st["result"] = "W"
            st["price"] = american(math.prod(decimal(l["price"]) for l in live))
        else:
            st["result"] = "P"
    else:
        return
    st["actual"] = " · ".join(f"{l['label']}: {l.get('actual') or ''} {'✓' if l.get('result') == 'W' else '✗' if l.get('result') == 'L' else '(push)' if l.get('result') == 'P' else '…'}".strip() for l in st["legs"])
    st["graded_at"] = datetime.now(ET).strftime("%Y-%m-%d %I:%M %p ET")


def ladder_pick(cands, avoid=(), avoid_games=()):
    """Safest bet with a real payout: price -200 to +120, at a fair-enough price. Highest learned win chance wins.
    Never the same play as today's Pick of the Day (avoid), and from a different game than the Pick of the Day
    whenever one qualifies (avoid_games), so one bad game can't sink both. Same game only as a fallback."""
    pool = [c for c in cands if -200 <= c["price"] <= 120 and c.get("ev", -100) >= PICK_EV_FLOOR and bet_key(c) not in avoid]
    pool.sort(key=lambda c: (c["ev"] < 0, -c["p_win"], -c["ev"]))      # value at the best price first, then win chance
    other = [c for c in pool if c.get("eid") not in avoid_games]
    return (other or pool or [None])[0]


def run_ladder(lad, plog, cands, slate, t_iso, now, avoid=(), avoid_games=(), choose=None, tag="ladder"):
    lad.setdefault("start", LADDER_START); lad.setdefault("goal", LADDER_GOAL)
    lad.setdefault("attempt", 1); lad.setdefault("bankroll", lad["start"]); lad.setdefault("steps", [])
    lad.setdefault("attempts", []); lad.setdefault("attempt_started", t_iso)
    stamp = now.strftime("%Y-%m-%d %I:%M %p ET")
    # 1. grade finished steps, oldest first, and move the bankroll
    grade_potd([x for x in lad["steps"] if x.get("type") != "Parlay"], plog)
    for x in lad["steps"]:
        if x.get("type") == "Parlay" and not x.get("result"):
            grade_parlay(x, plog)
    stale = (now.date() - timedelta(days=3)).isoformat()
    for st in lad["steps"]:
        if not st.get("result") and st["date"] < stale:           # postponed / never graded: void it
            st.update(result="P", actual="No result (void)", units=0.0)
    for st in sorted(lad["steps"], key=lambda x: x["date"]):
        if not st.get("result") or st.get("applied"):
            continue
        st["applied"] = True
        if st["result"] == "W":
            lad["bankroll"] = rnd(st["stake"] * decimal(st["price"]), 2)
            st["bankroll_after"] = lad["bankroll"]
            if lad["bankroll"] >= lad["goal"]:
                lad["attempts"].insert(0, {"attempt": st["attempt"], "start": lad["attempt_started"], "end": st["date"],
                                           "days": st["day"], "peak": lad["bankroll"], "result": "Completed"})
                lad["attempt"] += 1; lad["bankroll"] = lad["start"]; lad["attempt_started"] = None
        elif st["result"] == "L":
            st["bankroll_after"] = 0
            peak = max([x.get("bankroll_after", 0) for x in lad["steps"] if x["attempt"] == st["attempt"]] + [lad["start"]])
            lad["attempts"].insert(0, {"attempt": st["attempt"], "start": lad["attempt_started"], "end": st["date"],
                                       "days": st["day"], "peak": peak, "result": "Busted"})
            lad["attempt"] += 1; lad["bankroll"] = lad["start"]; lad["attempt_started"] = None
        else:
            lad["bankroll"] = st["stake"]; st["bankroll_after"] = st["stake"]
    # 2. today's step: re-picked until its game tips off, then locked
    today = next((x for x in lad["steps"] if x["date"] == t_iso), None)
    pending_old = any(not x.get("result") for x in lad["steps"] if x["date"] < t_iso)
    if pending_old:
        log("ladder: waiting on an earlier step to be graded")
        return lad
    status = {g["event_id"]: g["status"] for g in slate}
    locked = bool(today) and bool(today.get("result") or any(status.get(e, "Final") != "Upcoming" for e in step_eids(today)))
    if today and locked:
        today.setdefault("locked_at", stamp)
        return lad
    lad["steps"] = [x for x in lad["steps"] if x["date"] != t_iso]
    prev_step = today
    if choose:                                   # the Alt Parlay ladder brings its own picker (alt lines)
        pick, combo = choose(cands, slate), None
    else:
        pick = ladder_pick(cands, avoid, avoid_games)
        combo = ladder_parlay([c for c in cands if c.get("eid") not in avoid_games], avoid, pick)
    if combo:
        legs, eff, eff1 = combo
        legs = sorted(legs, key=lambda l: next((i for i, g in enumerate(slate) if g["event_id"] == l["eid"]), 99))
        dec = math.prod(decimal(l["price"]) for l in legs)
        p_raw = math.prod(l["p_win"] / 100 for l in legs)
        pick = {"type": "Parlay", "label": " + ".join(l["label"] for l in legs), "legs": [{k: l[k] for k in LEG_KEYS if k in l} for l in legs],
                "game": " / ".join(l["game"] for l in legs), "eid": legs[0]["eid"], "time": legs[0]["time"],
                "home": legs[0]["home"], "away": legs[0]["away"], "side": None, "line": None, "price": american(dec),
                "p_win": rnd(p_raw * 100, 1), "p_model": rnd(math.prod(l.get("p_model", l["p_win"]) / 100 for l in legs) * 100, 1),
                "ev": rnd((p_raw * dec - 1) * 100, 1), "score": rnd(min(l.get("score", 0) for l in legs), 1),
                "reasons": [f"Leg {i + 1}: {l['label']} ({fmt_px(l['price'])}): {l['p_win']:g}% to win" + (f". {l['reasons'][0]}" if l.get("reasons") else "")
                            for i, l in enumerate(legs)],
                "why_parlay": f"{len(legs)} picks from different games beat the best single bet for finishing the ladder "
                              f"({eff:.2f} vs {eff1:.2f} on shrunk win chances)"}
    # Keep today's earlier step unless one of its bets is gone or the new step is clearly better.
    if prev_step and (not pick or {same_bet_key(l, bool(choose)) for l in pick.get("legs") or [pick]}
                      != {same_bet_key(l, bool(choose)) for l in prev_step.get("legs") or [prev_step]}):
        cur = current_legs(prev_step, [c for c in cands if bet_key(c) not in avoid], with_line=bool(choose), strict=bool(choose))
        kept = keep_step(prev_step, cur, bool(choose)) if cur else None
        if kept and not (pick and clearly_better(pick, cur, bool(choose))):
            log(f"{tag}: keeping {prev_step['label']}" + (f" (the new best, {pick['label']}, isn't clearly better)" if pick else ""))
            pick = kept
        elif kept:
            log(f"{tag}: swapping {prev_step['label']} for {pick['label']} (clearly better)")
            pick = {**pick, "swap_note": f" Replaced the earlier pick ({prev_step['label']}) because this one is clearly better."}
        else:
            log(f"{tag}: re-picking: {prev_step['label']} is no longer playable (player out, line flipped or no value left)"
                + (f"; new pick {pick['label']}" if pick else ""))
            if pick:
                pick = {**pick, "swap_note": f" Replaced the earlier pick ({prev_step['label']}), which is no longer playable."}
    if pick:
        if not lad.get("attempt_started"):
            lad["attempt_started"] = t_iso
        day = 1 + sum(1 for x in lad["steps"] if x["attempt"] == lad["attempt"])
        stake = lad["bankroll"]
        step = {k: pick[k] for k in ("type", "label", "game", "eid", "time", "home", "away", "side", "line", "price",
                                     "model", "edge", "edge_pct", "hits", "chart", "reasons", "p_win", "p_model", "ev", "score", "legs", "best",
                                     "book", "dk_price", "p_fair")
                if k in pick}
        for k in ("player", "team", "stat"):
            if k in pick:
                step[k] = pick[k]
        step.update({"date": t_iso, "attempt": lad["attempt"], "day": day, "stake": stake,
                     "to_win": rnd(stake * (decimal(pick["price"]) - 1), 2), "picked_at": stamp,
                     "why_ladder": (pick.get("why_step") or (f"Multi-pick step. {pick['why_parlay']}: {pick['p_win']:g}% to win, {pick['ev']:+g}% expected value" if pick.get("legs") else
                                    f"Highest win chance on the board at a ladder-friendly price: {pick['p_win']:g}% to win, {pick['ev']:+g}% expected value"
                                    + (f" (best price: {BOOK_NAMES.get(pick['book'], pick['book'])} {fmt_px(pick['price'])}, DraftKings {fmt_px(pick['dk_price'])})"
                                       if pick.get("book") and pick.get("dk_price") is not None else "")))
                                   + pick.get("swap_note", "")})
        lad["steps"].insert(0, carry_open(step, prev_step))
        log(f"{tag}: attempt {lad['attempt']} day {day}, ${stake:g} on {pick['label']} ({fmt_px(pick['price'])})")
    else:
        log(f"{tag}: no bet cleared the filters today (rest day)")
    return lad


# ------------------------------------------------------------------ Alt Parlay ladder
# The same challenge as the ladder ($10 start, whole bankroll every day, goal $1,000), kept completely separate,
# but every step is built from DraftKings alternate lines: one alt rung, or 2-3 of them from different games
# parlayed together, picked with the ladder's rule (highest chance to hit at -200 to +120 with positive value). Nothing is guaranteed: our
# alt-line chances are estimates, so when choosing we only trust half of our edge over the book.
ALT_LAD_LEG_MIN = 70       # each rung's own chance (%) to be considered
POTD_ALT_MIN = 60          # alt rungs offered to Pick of the Day: learned chance (%) at least this
ALT_LAD_MIN_WIN = 0.55     # chance the whole step hits (after the half-edge shrink)
ALT_LAD_KEEP = 0.5         # share of our edge over the book we trust when choosing


def alt_ladder_cands(alt_ladders, slate):
    """Every alt rung with value and a high chance, as a pickable bet (Over N.5 = N+)."""
    gm = {g["event_id"]: g for g in slate}
    out = []
    for a in alt_ladders or []:
        g = gm.get(a.get("eid")) or next((x for x in slate if x["id"] == a.get("game")), None)
        if not g or g["status"] != "Upcoming":
            continue
        for r in a.get("rungs", []):
            if r["ev"] <= 0 or r["p"] < ALT_LAD_LEG_MIN or not (-600 <= r["price"] <= 150):
                continue
            need = math.ceil(r["line"])
            out.append({"type": "Prop", "player": a["player"], "team": a.get("team"), "stat": a["stat"], "side": "Over",
                        "line": r["line"], "price": r["price"], "p_win": r["p"], "p_model": r["p"], "ev": r["ev"], "score": r["p"],
                        "eid": g["event_id"], "game": g["id"], "time": g["time"], "home": g["home"], "away": g["away"],
                        "model": a.get("model"), "label": f"{a['player']} {need}+ {a['stat']}",
                        "chart": {"vals": a.get("last10", []), "line": r["line"], "side": "Over", "label": a["stat"], "opps": a.get("last10_opps")},
                        "reasons": [f"Alt line {need}+ {a['stat']} at {fmt_px(r['price'])}: our chance {r['p']:g}% vs the book's {r['implied']:g}% ({r['ev']:+g}% expected value)",
                                    f"Cleared {need}+ in {r['hit'][0]} of his last {r['hit'][1]} games",
                                    f"We project {a.get('model')} {a['stat']}" + (f" (DraftKings main line {a['main_line']:g})" if a.get("main_line") is not None else "")]})
    return out


def alt_market(a, props, idx):
    """For one player's alt ladder: the average the market's main line implies (and the spread to use), or None."""
    p = next((x for x in props or [] if norm(x["player"]) == norm(a["player"]) and x["stat"] == a["stat"] and x.get("books")), None)
    if not p:
        return None
    fair_o, nb = market_fair(p["books"])
    vals = [STAT_VAL[a["stat"]](r) for r in [r for r in (idx or {}).get(norm(a["player"]), []) if r["min"] >= 5][::-1][:15]]
    if fair_o is None or nb < BB_MIN_BOOKS or len(vals) < 8:
        return None
    m = sum(vals) / len(vals)
    sd = max(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)), 0.25 * m, 2.0)
    return {"mu": _solve_mean(a["stat"], fair_o, p["dk"], sd), "sd": sd, "n": nb, "main": p["dk"]}


def alt_fair(stat, line, price, mk):
    """Fair chance of an alt rung from the market's main line, trusting half of its gap to the price (the shape of
    the distribution far from the main line is an estimate)."""
    pf = poisson_over(mk["mu"], line) if stat in COUNT_STATS else 1 - phi((line - mk["mu"]) / mk["sd"])
    return implied(price) + 0.5 * (pf - implied(price))


def alt_potd_cands(alt_ladders, slate, idx=None, props=None):
    """Every alt rung with a high chance at a playable price, as a pickable bet (Over N.5 = N+). Chances come from
    the pick brain (learned from every graded alt rung and lean) once it is active."""
    gm = {g["event_id"]: g for g in slate}
    out = []
    mks = {id(a): alt_market(a, props, idx) for a in alt_ladders or []}
    for a in alt_ladders or []:
        g = gm.get(a.get("eid")) or next((x for x in slate if x["id"] == a.get("game")), None)
        if not g or g["status"] != "Upcoming":
            continue
        for r in a.get("rungs", []):
            if not (-600 <= r["price"] <= 150):
                continue
            need = math.ceil(r["line"])
            c = {"type": "Prop", "kind": "alt", "date": g["date"], "player": a["player"], "team": a.get("team"), "stat": a["stat"], "side": "Over",
                 "line": r["line"], "price": r["price"], "p_model": r["p"], "alt_hit": r.get("hit"), "edge_pct": None,
                 **({"usg_tr": usage_trend(h), "role": role_shift(h)} if (h := [x for x in (idx or {}).get(norm(a["player"]), []) if x["min"] >= 5][::-1]) else {}),
                 "eid": g["event_id"], "game": g["id"], "time": g["time"], "home": g["home"], "away": g["away"],
                 "model": a.get("model"), "edge": rnd((a.get("model") or 0) - r["line"]), "label": f"{a['player']} {need}+ {a['stat']}",
                 "hits": {"l15": r.get("hit")} if r.get("hit") else {},
                 "chart": {"vals": a.get("last10", []), "line": r["line"], "side": "Over", "label": a["stat"], "opps": a.get("last10_opps")}}
            mk = mks.get(id(a))
            if mk and BRAIN.get("w"):                   # same scale as main lines: market fair + learned signals
                fair = alt_fair(a["stat"], r["line"], r["price"], mk)
                h = r.get("hit") or [0, 0]
                b, adj = learned_chance("alt", r["price"], fair, r["p"] / 100, h[0] / h[1] if h[1] else None, False,
                                        a["stat"] in ("PR", "PA", "RA", "PRA"), 0.0, c.get("usg_tr") or 0, c.get("role") or 0)
                c.update(p_fair=rnd(fair * 100, 1), p_adj=rnd(adj * 100, 1))
            else:
                b = None
            if b is None:                               # no market for this player: the alt line's own chance, half trusted
                if r["ev"] <= 0 or r["p"] < ALT_LAD_LEG_MIN or BRAIN.get("w"):
                    continue                            # once the brain is on, only market-backed alt lines compete for Pick of the Day
                q = alt_calibrate(r["p"] / 100) or r["p"] / 100
                p, c["learned"] = rnd((implied(r["price"]) + 0.5 * (q - implied(r["price"]))) * 100, 1), False
            else:
                p, c["learned"] = rnd(b * 100, 1), True
            if p < POTD_ALT_MIN:
                continue
            ev = rnd((p / 100 * decimal(r["price"]) - 1) * 100, 1)
            c.update(p_win=p, ev=ev, score=p,
                     reasons=[f"Alt line {need}+ {a['stat']} at {fmt_px(r['price'])}: {p:g}% to hit "
                              + (f"(the market's main line across {mks[id(a)]['n']} books implies {c['p_fair']:g}%, half trusted)" if c.get("p_fair") is not None
                                 else f"(the book's price implies {r['implied']:g}%; our projection alone said {r['p']:g}%)"),
                              f"Cleared {need}+ in {r['hit'][0]} of his last {r['hit'][1]} games",
                              f"We project {a.get('model')} {a['stat']}" + (f" (DraftKings main line {a['main_line']:g})" if a.get("main_line") is not None else "")])
            out.append(c)
    return out


def _alt_adj(c):
    """Win chance used to choose: the (already self-correcting) rung chance, with only part of the edge over the
    book trusted. That part starts at half and grows to all of it as the alt-line map learns (400+ graded rungs)."""
    imp = implied(c["price"])
    keep = ALT_LAD_KEEP + (1 - ALT_LAD_KEEP) * min(1.0, ALT_CAL_N / 400)
    return imp + (c["p_win"] / 100 - imp) * keep


def choose_alt_step(cands, slate):
    """Same rule as the ladder, on alt lines: the highest chance to hit at a ladder-friendly total price
    (-200 to +120) with positive expected value. The step can be one alt rung or a 2-3 leg parlay of rungs from
    different games (they don't move together); whichever option is most likely to hit wins."""
    from itertools import combinations, product
    options = []
    for c in cands:
        if -200 <= c["price"] <= 120 and _alt_adj(c) * decimal(c["price"]) > 1:
            options.append(((c,), _alt_adj(c), decimal(c["price"])))
    by_game = {}
    for c in cands:
        by_game.setdefault(c["eid"], []).append(c)
    pools = [sorted(v, key=lambda c: -_alt_adj(c))[:8] for v in by_game.values()]
    for n in (2, 3):
        for games in combinations(pools, n):
            for legs in product(*games):
                dec = math.prod(decimal(l["price"]) for l in legs)
                p = math.prod(_alt_adj(l) for l in legs)
                if 1.5 <= dec <= 2.2 and p * dec > 1:          # total price -200 to +120, and a winning bet on average
                    options.append((legs, p, dec))
    options = [o for o in options if o[1] >= ALT_LAD_MIN_WIN]
    if not options:
        return None
    legs, p_adj, dec = max(options, key=lambda o: (o[1], o[2]))
    if len(legs) == 1:
        c = legs[0]
        return {**c, "why_step": f"Single alt line: {c['p_win']:g}% to hit by our numbers ({p_adj * 100:.0f}% trusting only half our edge) "
                                 f"at {fmt_px(c['price'])}, {c['ev']:+g}% expected value. The most likely winner on today's alt lines at a ladder price"}
    legs = sorted(legs, key=lambda l: next((i for i, g in enumerate(slate) if g["event_id"] == l["eid"]), 99))
    p_raw = math.prod(l["p_win"] / 100 for l in legs)
    return {"type": "Parlay", "label": " + ".join(l["label"] for l in legs), "legs": [{k: l[k] for k in LEG_KEYS if k in l} for l in legs],
            "game": " / ".join(l["game"] for l in legs), "eid": legs[0]["eid"], "time": legs[0]["time"],
            "home": legs[0]["home"], "away": legs[0]["away"], "side": None, "line": None, "price": american(dec),
            "p_win": rnd(p_raw * 100, 1), "p_model": rnd(p_raw * 100, 1), "ev": rnd((p_raw * dec - 1) * 100, 1),
            "score": rnd(min(l["p_win"] for l in legs), 1),
            "reasons": [f"Leg {i + 1}: {l['label']} ({fmt_px(l['price'])}): {l['p_win']:g}% to win. {l['reasons'][0]}" for i, l in enumerate(legs)],
            "why_step": f"{len(legs)}-leg alt-line parlay, every leg from a different game: {p_raw * 100:.0f}% to hit by our numbers "
                        f"({p_adj * 100:.0f}% trusting only half our edge) at {fmt_px(american(dec))}. The most likely winner on today's alt lines at a ladder price"}


ALERTS_PATH = ROOT / "data" / "alerts.json"
DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
SITE_URL = os.environ.get("SITE_URL", "https://joshgmiller2003.github.io/pjmodel/")

BADGES = [  # id, group, name, description, test(stats) -> bool, progress(stats) -> str
    ("first_win", "Pick of the Day", "First Win", "Win a Pick of the Day", lambda s: s["potd_w"] >= 1, lambda s: f"{min(s['potd_w'], 1)}/1"),
    ("heater", "Pick of the Day", "Heater", "3 Picks of the Day in a row", lambda s: s["potd_best"] >= 3, lambda s: f"{min(s['potd_best'], 3)}/3"),
    ("on_fire", "Pick of the Day", "On Fire", "5 Picks of the Day in a row", lambda s: s["potd_best"] >= 5, lambda s: f"{min(s['potd_best'], 5)}/5"),
    ("unstoppable", "Pick of the Day", "Unstoppable", "10 Picks of the Day in a row", lambda s: s["potd_best"] >= 10, lambda s: f"{min(s['potd_best'], 10)}/10"),
    ("ten_wins", "Pick of the Day", "Double Digits", "10 Pick of the Day wins", lambda s: s["potd_w"] >= 10, lambda s: f"{min(s['potd_w'], 10)}/10"),
    ("winning_month", "Pick of the Day", "Winning Month", "A month with 10+ graded picks at 55%+", lambda s: s["win_month"], lambda s: "best so far " + s["best_month"] if s["best_month"] != "-" else "no graded month yet"),
    ("climber", "Ladder", "Climber", "Reach Day 3 of a ladder", lambda s: s["lad_best_day"] >= 3, lambda s: f"{min(s['lad_best_day'], 3)}/3"),
    ("day5", "Ladder", "Ladder Day 5", "5 ladder wins in a row", lambda s: s["lad_best_day"] >= 5, lambda s: f"{min(s['lad_best_day'], 5)}/5"),
    ("doubled", "Ladder", "Doubled Up", "Grow a ladder to 2x the start", lambda s: s["lad_peak"] >= 2 * s["lad_start"], lambda s: f"${s['lad_peak']:g} / ${2 * s['lad_start']:g}"),
    ("triple", "Ladder", "Triple Digits", "Grow a ladder to $100", lambda s: s["lad_peak"] >= 100, lambda s: f"${s['lad_peak']:g} / $100"),
    ("summit", "Ladder", "Summit", "Finish a ladder at the goal", lambda s: s["lad_done"] >= 1, lambda s: f"${s['lad_peak']:g} / ${s['lad_goal']:g}"),
    ("sharp", "Sharp", "Sharp", "Beat the closing line on 10 picks", lambda s: s["clv_beat"] >= 10, lambda s: f"{min(s['clv_beat'], 10)}/10"),
]


def streaks_and_badges(potd_hist, ladder, prev_badges=None):
    """#13 Streaks and badges, rebuilt every run from the permanent records (nothing new to store).
    A badge keeps the date it was first earned."""
    graded = sorted([h for h in potd_hist if h.get("result") in ("W", "L")], key=lambda h: h["date"])
    cur_t, cur_n, best, run, best_end, run_start, best_start = None, 0, 0, 0, None, None, None
    for h in graded:
        if h["result"] == cur_t:
            cur_n += 1
        else:
            cur_t, cur_n = h["result"], 1
        if h["result"] == "W":
            run += 1
            run_start = run_start if run > 1 else h["date"]
            if run > best:
                best, best_end, best_start = run, h["date"], run_start
        else:
            run = 0
    months = {}
    for h in graded:
        m = months.setdefault(h["date"][:7], [0, 0]); m[0] += h["result"] == "W"; m[1] += 1
    good = {k: v for k, v in months.items() if v[1] >= 10 and v[0] / v[1] >= 0.55}
    bm = max(months.items(), key=lambda kv: (kv[1][0] / kv[1][1], kv[1][1])) if months else None
    bm = f"{bm[1][0]}-{bm[1][1] - bm[1][0]} ({bm[0]})" if bm else "-"
    steps = sorted(ladder.get("steps", []), key=lambda x: (x["attempt"], x["date"]))
    best_day, day_now, peak = 0, 0, ladder.get("start", 10)
    for st in steps:
        if st.get("result") == "W":
            peak = max(peak, st.get("bankroll_after") or 0)
    by_att = {}
    for st in steps:
        by_att.setdefault(st["attempt"], []).append(st)
    for att, rows in by_att.items():
        n = sum(1 for r in rows if r.get("result") == "W")
        best_day = max(best_day, n)
        if att == ladder.get("attempt"):
            day_now = n
    stats = {"potd_w": sum(1 for h in graded if h["result"] == "W"), "potd_best": best, "win_month": bool(good),
             "best_month": bm, "lad_best_day": best_day, "lad_peak": rnd(peak, 2), "lad_start": ladder.get("start", 10),
             "lad_goal": ladder.get("goal", 1000),
             "lad_done": sum(1 for a in ladder.get("attempts", []) if a.get("result") == "Completed"),
             "clv_beat": sum(1 for e in potd_hist + ladder.get("steps", []) if (e.get("clv") or {}).get("beat") and (e.get("clv") or {}).get("final"))}
    old = {b["id"]: b for b in (prev_badges or [])}
    today = datetime.now(ET).date().isoformat()
    badges = []
    for bid, group, name, desc, test, prog in BADGES:
        ok = bool(test(stats))
        earned = (old.get(bid) or {}).get("earned") or (today if ok else None)
        badges.append({"id": bid, "group": group, "name": name, "desc": desc, "earned": earned if (ok or earned) else None,
                       "progress": prog(stats)})
    return {"potd": {"current": {"type": cur_t, "n": cur_n} if cur_t else None,
                     "best_win": {"n": best, "start": best_start, "end": best_end},
                     "record": f"{stats['potd_w']}-{len(graded) - stats['potd_w']}"},
            "ladder": {"attempt": ladder.get("attempt"), "day": day_now, "bankroll": ladder.get("bankroll"),
                       "best_day": best_day, "peak": stats["lad_peak"], "completed": stats["lad_done"]},
            "badges": badges}


# ------------------------------------------------------------------ #9 Discord alerts
def discord_post(payload):
    if not DISCORD_WEBHOOK:
        return False
    try:
        r = requests.post(DISCORD_WEBHOOK, json=payload, timeout=20)
        if r.status_code in (200, 204):
            return True
        log(f"discord: HTTP {r.status_code}")
    except requests.RequestException as e:
        log(f"discord error: {e}")
    return False


def _pick_embed(title, p, color, extra=None):
    lines = [f"**{p['label']}** ({fmt_px(p['price'])})", f"{p['game'].replace('@', ' @ ')} - {p.get('time', '')}"]
    if p.get("score") is not None:
        lines.append(f"Confidence {round(p['score'])}/100" + (f" - win chance {p['p_win']:g}%" if p.get("p_win") is not None else ""))
    lines += ["", *[f"- {r}" for r in (p.get("reasons") or [])[:4]]]
    if extra:
        lines += ["", extra]
    return {"title": title, "url": SITE_URL, "description": "\n".join(lines)[:3900], "color": color}


def send_alerts(slot, potd_hist, ladder, streaks, slate, t_iso, now):
    """Morning run: post today's Pick of the Day and ladder step. 6 PM run: post again only if the pick changed.
    First run of the day: post last night's results. Each message goes out once (data/alerts.json). Needs the
    DISCORD_WEBHOOK_URL secret; without it this does nothing."""
    st = load(ALERTS_PATH, {})
    if not DISCORD_WEBHOOK:
        log("alerts: no DISCORD_WEBHOOK_URL secret set; skipping")
        return
    pick = next((h for h in potd_hist if h["date"] == t_iso), None)
    step = next((x for x in ladder.get("steps", []) if x["date"] == t_iso), None)
    cur = (streaks.get("potd") or {}).get("current")
    streak_txt = f"POTD record {streaks['potd']['record']}" + (f" - current streak {cur['type']}{cur['n']}" if cur else "")
    embeds = []
    if slot == "morning" and pick and st.get("pick_date") != t_iso:
        embeds.append(_pick_embed(f"Pick of the Day - {now.strftime('%a %b %-d')}", pick, 0xFF7A1A, streak_txt))
        if step:
            embeds.append(_pick_embed(f"Ladder Challenge - attempt #{step['attempt']}, day {step['day']}", step, 0x5CC8FF,
                                      f"Stake ${step['stake']:g} to win ${step['to_win']:g}"))
        if discord_post({"username": "PJ MODEL", "content": f"Today's picks are up: {SITE_URL}", "embeds": embeds}):
            st.update(pick_date=t_iso, pick_label=pick["label"], step_label=(step or {}).get("label"))
    elif slot in ("pretip", "tipcheck") and pick and st.get("pick_date") == t_iso and not pick.get("result"):
        live = next((g["status"] != "Upcoming" for g in slate if g["event_id"] == pick.get("eid")), False)
        if not live and pick["label"] != st.get("pick_label"):
            if discord_post({"username": "PJ MODEL", "content": "Pick of the Day updated with the latest lines and injuries:",
                             "embeds": [_pick_embed("Updated Pick of the Day", pick, 0xFF7A1A, f"Replaces: {st.get('pick_label')}")]}):
                st.update(pick_label=pick["label"])
    if slot in ("overnight", "morning"):   # results recap goes out with the first run of the day
        y = (now.date() - timedelta(days=1)).isoformat()
        if st.get("recap_date") != y:
            py = next((h for h in potd_hist if h["date"] == y and h.get("result")), None)
            ly = next((x for x in ladder.get("steps", []) if x["date"] == y and x.get("result")), None)
            word = {"W": "WON", "L": "LOST", "P": "PUSH"}
            out = []
            if py:
                out.append(f"Pick of the Day: **{py['label']}** - {word[py['result']]} ({py.get('actual', '')})")
            if ly:
                out.append(f"Ladder: **{ly['label']}** - {word[ly['result']]}" +
                           (f", bankroll now ${ladder.get('bankroll'):g}" if ly["result"] != "L" else f", attempt #{ly['attempt']} ends; a new ladder starts at ${ladder.get('start'):g}"))
            if out:
                new = [b["name"] for b in streaks.get("badges", []) if b.get("earned") == now.date().isoformat()]
                out += ["", streak_txt] + ([f"New badge: {', '.join(new)}"] if new else [])
                if discord_post({"username": "PJ MODEL", "embeds": [{"title": f"Results - {y}", "url": SITE_URL,
                                                                     "description": "\n".join(out), "color": 0x2ECC71 if (py or ly or {}).get("result") == "W" else 0xE74C3C}]}):
                    st.update(recap_date=y)
    save(ALERTS_PATH, st, indent=1)


def fmt_px(p):
    return f"+{p}" if p > 0 else str(p)


# ------------------------------------------------------------------ alt-line ladders
def odds_alt_lines(games_for_alt, slate):
    """Alternate player lines (PTS/REB/AST/3PM) for a few games. {event_id: {(player, stat): [(line, over_price)]}}"""
    if not ODDS_KEY or not games_for_alt:
        return {}
    evs = CREDITS.spend(f"{ODDS}/events", 0, "event list")
    if not evs:
        return {}
    name_to_abbr = {NAME_FIX.get(nm, nm): ab for g in slate for ab, nm in g["names"].items()}
    by_pair = {}
    for e in evs:
        h = name_to_abbr.get(NAME_FIX.get(e["home_team"], e["home_team"]))
        a = name_to_abbr.get(NAME_FIX.get(e["away_team"], e["away_team"]))
        if h and a:
            by_pair[(a, h)] = e["id"]
    out = {}
    for g in games_for_alt:
        oid = by_pair.get((g["away"], g["home"]))
        if not oid:
            continue
        j = CREDITS.spend(f"{ODDS}/events/{oid}/odds", len(ALT_MARKETS), f"alt lines {g['away']}@{g['home']}",
                          regions="us", bookmakers="draftkings", markets=",".join(ALT_MARKETS), oddsFormat="american")
        rows = {}
        for bk in (j or {}).get("bookmakers", []):
            for m in bk.get("markets", []):
                stat = ALT_MARKETS.get(m["key"])
                for o in m.get("outcomes", []):
                    if stat and o.get("name") == "Over" and o.get("point") is not None and o.get("price") is not None:
                        rows.setdefault((o.get("description", ""), stat), {})[float(o["point"])] = o["price"]
        out[g["event_id"]] = {k: sorted(v.items()) for k, v in rows.items()}
    return out


# Alt-line value is easy to overstate: a projection far from DraftKings' main line, or a hot streak over 7-8
# games, makes long shots look like steals. So the projection is pulled halfway to the main line, cards where
# they disagree by more than BET_EDGE_PCT_MAX are skipped (the model is probably missing news), and the recent
# hit rate is smoothed with ALT_HIT_PRIOR games' worth of the model's own number.
ALT_ANCHOR = 0.5
ALT_HIT_PRIOR = 10

# Self-correcting alt-line chances. Every graded alt rung (hit or missed) is recorded against the chance we gave
# it, in 5% buckets (calibration.json "alt"). Each run rebuilds a map from those results: if our 85% rungs only
# hit 70%, future 85%s become ~70%. Thin buckets lean on our own number (ALT_CAL_K pseudo-rungs), so the map
# starts gentle and gets stronger as results pile up. It can only go up as our raw chance goes up.
ALT_CAL_K = 25
ALT_CAL_MAP = []
ALT_CAL_N = 0


def alt_calib_record(cal, p, hit):
    if p is None:
        return
    p = max(0.0, min(0.999, p))
    b = str(min(95, int(p * 100) // 5 * 5))
    r = cal.setdefault("alt", {}).setdefault(b, {"n": 0, "w": 0, "p": 0.0})
    r["n"] += 1; r["w"] += bool(hit); r["p"] = rnd(r["p"] + p, 3)


def build_alt_cal_map(cal):
    rows = [r for _, r in sorted((cal.get("alt") or {}).items(), key=lambda kv: int(kv[0])) if r.get("n", 0) > 0]
    merged = []
    for r in rows:
        x = r["p"] / r["n"]
        y, w = (r["w"] + ALT_CAL_K * x) / (r["n"] + ALT_CAL_K), r["n"] + ALT_CAL_K
        merged.append([x * w, y * w, w])
        while len(merged) > 1 and merged[-2][1] / merged[-2][2] > merged[-1][1] / merged[-1][2]:
            a = merged.pop()
            merged[-1] = [merged[-1][0] + a[0], merged[-1][1] + a[1], merged[-1][2] + a[2]]
    return [(x / w, y / w) for x, y, w in merged], sum(r["n"] for r in rows)


def alt_calibrate(p):
    """Raw alt-rung chance (0-1) -> what rungs like it have actually hit."""
    m = ALT_CAL_MAP
    if not m or p is None:
        return p
    pts = [(0.0, 0.0)] + m + [(1.0, 1.0)]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= p <= x1:
            return y0 + (y1 - y0) * (p - x0) / (x1 - x0) if x1 > x0 else y1
    return p


def build_alt_ladders(alt, slate, idx, props, injuries):
    gm = {g["event_id"]: g for g in slate}
    hurt = {norm(i["player"]) for i in injuries if i["status"].lower() == "out"}
    proj = {(p["player"], p["stat"]): p for p in props}
    out = []
    for eid, rows in alt.items():
        g = gm.get(eid)
        for (player, stat), rungs in rows.items():
            hist = [r for r in idx.get(norm(player), []) if r["min"] >= 5]
            if norm(player) in hurt or len(hist) < 5 or len(rungs) < 3:
                continue
            vals = [STAT_VAL[stat](r) for r in hist[::-1]][:15]
            pr = next((v for (pl, st), v in proj.items() if norm(pl) == norm(player) and st == stat), None)
            raw_mean = pr.get("model_classic", pr["model"]) if pr else sum(vals[:10]) / len(vals[:10])
            main = pr["dk"] if pr else None
            if main and abs(raw_mean - main) / main > BET_EDGE_PCT_MAX:
                continue
            mean = main + (raw_mean - main) * ALT_ANCHOR if main else raw_mean
            ladder = []
            for line, price in rungs:
                if price < -1000 or price > 3000:
                    continue
                pm = prob_over(stat, mean, line, vals)
                hit = sum(1 for v in vals if v > line)
                p_raw = 0.6 * pm + 0.4 * (hit + ALT_HIT_PRIOR * pm) / (len(vals) + ALT_HIT_PRIOR)
                p = alt_calibrate(p_raw)
                imp = implied(price)
                ladder.append({"line": line, "price": price, "implied": rnd(imp * 100, 1), "p": rnd(p * 100, 1), "p_raw": rnd(p_raw * 100, 1),
                               "hit": [hit, len(vals)], "ev": rnd((p * decimal(price) - 1) * 100, 1)})
            ladder = [r for r in ladder if 1 <= r["implied"] <= 95]
            if len(ladder) < 3:
                continue
            # suggested 3-rung ladder: safest +EV-ish rung, a middle rung, and a long shot with value
            value = [r for r in ladder if r["ev"] > 0 and -250 <= r["price"] <= 1000]
            pick = []
            if value:
                safe = max(value, key=lambda r: r["p"])
                longs = [r for r in value if r["price"] >= 200 and r["line"] > safe["line"]]
                mids = [r for r in value if safe["price"] < r["price"] < 200 and r["line"] > safe["line"]]
                pick = [safe] + ([max(mids, key=lambda r: r["ev"])] if mids else []) + ([max(longs, key=lambda r: r["ev"])] if longs else [])
            best = max(ladder, key=lambda r: r["ev"])
            out.append({"player": player, "team": hist[-1]["t"], "game": g["id"] if g else "", "eid": eid, "time": g["time"] if g else "",
                        "stat": stat, "model": rnd(mean, 1), "model_raw": rnd(raw_mean, 1), "main_line": pr["dk"] if pr else None,
                        "avg5": rnd(sum(vals[:5]) / len(vals[:5]), 1), "avg15": rnd(sum(vals) / len(vals), 1),
                        "last10": vals[:10][::-1], "last10_opps": [r.get("opp") for r in hist[::-1]][:10][::-1], "rungs": ladder, "suggested": [r["line"] for r in pick],
                        "best_ev": best["ev"], "value_rungs": len(value)})
    out.sort(key=lambda x: (-x["value_rungs"], -x["best_ev"]))
    return out[:24]


# ------------------------------------------------------------------ permanent bet ledger
def _status(r):
    return "Pending" if not r else {"W": "Won", "L": "Lost", "P": "Push"}.get(r, r)


LEDGER_FIELDS = ("player", "team", "opp", "stat", "dir", "line", "price", "model", "edge")


def _pick_fields(h):
    """Structured fields for a Pick of the Day / ladder entry, so every record sorts and filters the same way."""
    t = h.get("type", "Prop")
    team = h.get("team")
    opp = (h.get("away") if team == h.get("home") else h.get("home")) if team and t != "Total" else None
    return {"type": t, "player": h.get("player"), "team": team if t != "Total" else None, "opp": opp,
            "stat": h.get("stat") if t == "Prop" else t, "dir": h.get("side"), "line": h.get("line"),
            "price": h.get("price"), "model": h.get("model"), "edge": h.get("edge"), "edge_pct": h.get("edge_pct"),
            "best": (h.get("best_over") if h.get("side") == "Over" else h.get("best_under")) if t == "Prop" else None}


def model_row(b):
    r = b.get("result")
    return {"id": f"model|{b['date']}|{b['game']}|{b.get('key') or b['side']}", "source": "Model bet",
            "date": b["date"], "game": b["game"], "market": b.get("market"), "type": b.get("type") or ("Prop" if b.get("market") == "Player Prop" else b.get("market")),
            "pick": b["side"], **{k: b.get(k) for k in LEDGER_FIELDS},
            "confidence": b.get("confidence"), "win_chance": b.get("win_chance"), "price_book": b.get("price_book"),
            "fair": b.get("fair"), "sig": b.get("sig"), "result": r, "status": _status(r), "actual": b.get("actual"), "units": b.get("units"),
            "why": f"Model {b.get('model')} vs DraftKings {b.get('line')} (edge {b.get('edge')})" if b.get("line") is not None else f"Model edge of {b.get('edge')} vs the DraftKings line"}


ALT_SPLIT = {1: [1.0], 2: [0.6, 0.4], 3: [0.5, 0.3, 0.2]}   # same split the Alt-Line page shows


def track_alt_ladders(alt_ladders, alt_date, slate, plog, now, cal=None):
    """Save each day's suggested alt-line ladders (1 unit split across the rungs, as the page shows) and grade
    them after the game. A ladder can change until its game tips off; then it is locked. Returns the log."""
    store = load(ALT_LOG, {"note": "Every suggested alt-line ladder: 1 unit split across its rungs (50/30/20, or 60/40), graded after the game. Never trimmed.",
                           "ladders": []})
    L = store["ladders"]
    status = {g["event_id"]: g["status"] for g in slate}
    stamp = now.strftime("%Y-%m-%d %I:%M %p ET")
    upcoming = lambda x: status.get(x.get("eid"), "Final") == "Upcoming"
    if alt_ladders and alt_date:
        live = set()
        by_game = {g["id"]: g["event_id"] for g in slate}
        for a in alt_ladders:
            a.setdefault("eid", by_game.get(a.get("game")))         # ladders saved before eid was stored
            if not a.get("suggested") or not a.get("eid"):
                continue
            key = f"{alt_date}|{a['player']}|{a['stat']}"
            live.add(key)
            cur = next((x for x in L if x["id"] == key), None)
            if cur and (cur.get("result") or not upcoming(cur)):
                continue                                           # locked at tip-off
            rungs = sorted([r for r in a["rungs"] if r["line"] in a["suggested"]], key=lambda r: r["line"])[:3]
            split = ALT_SPLIT[len(rungs)]
            entry = {"id": key, "date": alt_date, "player": a["player"], "team": a.get("team"), "stat": a["stat"],
                     "game": a["game"], "eid": a["eid"], "time": a.get("time"), "main_line": a.get("main_line"), "model": a.get("model"),
                     "rungs": [{"line": r["line"], "price": r["price"], "p": r["p"], "stake": split[i]} for i, r in enumerate(rungs)],
                     "all_rungs": [[r["line"], r["price"], r.get("p_raw", r["p"])] for r in a["rungs"]],
                     "saved_at": (cur or {}).get("saved_at", stamp), "updated_at": stamp}
            if cur:
                L[L.index(cur)] = entry
            else:
                L.append(entry)
        # a ladder that was dropped by a later rebuild, before its game tipped, was never a bet
        L[:] = [x for x in L if x.get("result") or x["date"] != alt_date or x["id"] in live or not upcoming(x)]
    stale = (now.date() - timedelta(days=3)).isoformat()
    for x in L:
        if x.get("result"):
            continue
        g = plog["games"].get(x["eid"])
        if not g:
            if x["date"] < stale:
                x.update(result="P", actual="No result (void)", units=0.0, graded_at=stamp)
            continue
        row = next((r for r in g["players"] if norm(r["n"]) == norm(x["player"])), None)
        if row is None:
            x.update(result="P", actual="Did not play (void)", units=0.0, hit=0, graded_at=stamp)
            continue
        v = STAT_VAL[x["stat"]](row)
        hits = [r for r in x["rungs"] if v > r["line"]]
        units = rnd(sum(r["stake"] * decimal(r["price"]) for r in hits) - 1, 2)
        if cal is not None:                                   # teach the alt-line map: every rung, hit or missed
            for line, _px, pr in x.get("all_rungs") or [[r["line"], None, r["p"]] for r in x["rungs"]]:
                alt_calib_record(cal, pr / 100, v > line)
        x.update(value=v, hit=len(hits), units=units, result="W" if units > 0 else "L" if units < 0 else "P",
                 actual=f"{v:g} {x['stat']} · {len(hits)} of {len(x['rungs'])} rungs hit", graded_at=stamp)
    L.sort(key=lambda x: (x["date"], x["player"]), reverse=True)
    save(ALT_LOG, store, indent=1)
    return L


def alt_row(x):
    names = ["Safe", "Middle", "Long shot"] if len(x["rungs"]) == 3 else ["Safe", "Long shot"] if len(x["rungs"]) == 2 else ["Single"]
    r = x.get("result")
    return {"id": f"alt|{x['id']}", "source": "Alt Ladder", "date": x["date"], "game": x["game"], "market": "Alt Ladder",
            "type": "Alt Ladder", "player": x["player"], "team": x.get("team"), "stat": x["stat"], "dir": "Over",
            "line": x["rungs"][0]["line"] if x["rungs"] else None, "price": None, "model": x.get("model"),
            "pick": f"{x['player']} {x['stat']} ladder: " + " / ".join(f"{math.ceil(r['line'])}+ ({fmt_px(r['price'])})" for r in x["rungs"]),
            "win_chance": x["rungs"][0]["p"] if x["rungs"] else None, "result": r, "status": _status(r),
            "actual": x.get("actual"), "units": x.get("units"),
            "why": " | ".join(f"{n}: {math.ceil(r['line'])}+ {x['stat']} at {fmt_px(r['price'])}, {round(r['stake'] * 100)}% of the stake, our chance {r['p']:g}%"
                              for n, r in zip(names, x["rungs"])),
            "picked_at": x.get("saved_at"), "graded_at": x.get("graded_at"),
            "rungs_n": len(x["rungs"]), "rungs_hit": x.get("hit")}


def ledger_rows(settled_bets, potd_hist, ladder, pending_bets=(), alt_log=(), alt_lad=None):
    rows = [model_row(b) for b in pending_bets] + [model_row(b) for b in settled_bets] + [alt_row(x) for x in alt_log if x.get("rungs")]
    for h in potd_hist:
        rows.append({"id": f"potd|{h['date']}", "source": "Pick of the Day", "date": h["date"], "game": h["game"],
                     "market": h.get("type", "Prop"), "pick": h.get("label") or f"{h.get('player')} {h.get('side')} {h.get('line')} {h.get('stat')}",
                     **_pick_fields(h), "confidence": h.get("score"), "win_chance": h.get("p_win"),
                     "result": h.get("result"), "status": _status(h.get("result")), "actual": h.get("actual"),
                     "units": h.get("units"), "why": " | ".join(x for x in (h.get("reasons") or []) if x),
                     "picked_at": h.get("picked_at"), "graded_at": h.get("graded_at"), "clv": h.get("clv"),
                     "open": [h.get("open_line"), h.get("open_price")], "close": [h.get("close_line"), h.get("close_price")]})
    for st, src, pre in [(x, "Ladder Challenge", "ladder") for x in ladder.get("steps", [])] + \
                        [(x, "Alt Parlay", "altlad") for x in (alt_lad or {}).get("steps", [])]:
        r = st.get("result")
        rows.append({"id": f"{pre}|{st['attempt']}|{st['day']}|{st['date']}", "source": src,
                     "date": st["date"], "game": st["game"], "market": st.get("type", "Prop"), "pick": st.get("label"),
                     **_pick_fields(st), "confidence": st.get("score"),
                     "attempt": st["attempt"], "day": st["day"], "stake": st.get("stake"), "to_win": st.get("to_win"),
                     "bankroll_after": st.get("bankroll_after"), "win_chance": st.get("p_win"),
                     "result": r, "status": _status(r), "actual": st.get("actual"),
                     "units": (rnd(st["stake"] * (decimal(st["price"]) - 1), 2) if r == "W" else -st["stake"] if r == "L" else 0.0) if r else None,
                     "why": " | ".join([st.get("why_ladder", "")] + [x for x in (st.get("reasons") or []) if x]).strip(" |"),
                     "picked_at": st.get("picked_at"), "graded_at": st.get("graded_at"), "clv": st.get("clv"),
                     "open": [st.get("open_line"), st.get("open_price")], "close": [st.get("close_line"), st.get("close_price")]})
    return rows


def update_ledger(settled_bets, potd_hist, ladder, now, pending_bets=(), open_games=(), alt_log=(), alt_lad=None):
    """Upsert every bet into data/records/bets_YYYY-MM.json and rebuild summary.json. Graded bets are never
    deleted. The one exception: a Pending model pick on a game that has not tipped, which the latest lines
    no longer support, is taken back off (it was never a bet)."""
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    by_month = {}
    live_ids = {model_row(b)["id"] for b in pending_bets}
    open_games = set(open_games)
    live_alt = {f"alt|{x['id']}" for x in alt_log}
    for r in ledger_rows(settled_bets, potd_hist, ladder, pending_bets, alt_log, alt_lad):
        by_month.setdefault(r["date"][:7], []).append(r)
    for (d, gl) in open_games:
        by_month.setdefault(d[:7], [])
    for month, rows in by_month.items():
        path = RECORDS_DIR / f"bets_{month}.json"
        cur = {x["id"]: x for x in load(path, {"bets": []}).get("bets", [])}
        for k in [k for k, x in cur.items() if x.get("source") == "Model bet" and not x.get("result")
                  and (x["date"], x["game"]) in open_games and k not in live_ids]:
            del cur[k]
        for k in [k for k, x in cur.items() if x.get("source") == "Alt Ladder" and not x.get("result") and k not in live_alt]:
            del cur[k]                                    # dropped before tip-off: never a bet
        for r in rows:
            cur[r["id"]] = {**cur.get(r["id"], {}), **{k: v for k, v in r.items() if v is not None or k not in cur.get(r["id"], {})}}
        order = {"Pick of the Day": 0, "Ladder Challenge": 1, "Alt Parlay": 1, "Model bet": 2}
        bets = sorted(cur.values(), key=lambda x: (x["date"], -order.get(x["source"], 9)), reverse=True)
        save(path, {"month": month, "updated": now.strftime("%Y-%m-%d %I:%M %p ET"), "count": len(bets), "bets": bets}, indent=1)
    # summary across every month on disk
    summary, recent, model_n = {}, [], [0]
    for f in sorted(RECORDS_DIR.glob("bets_*.json"), reverse=True):
        data = load(f, {"bets": []})
        for b in data["bets"]:
            for key in (("All", b["source"]), (data.get("month", f.stem[5:]), b["source"])):
                t = summary.setdefault(key[0], {}).setdefault(key[1], {"bets": 0, "won": 0, "lost": 0, "push": 0, "pending": 0, "units": 0.0})
                t["bets"] += 1
                t[{"W": "won", "L": "lost", "P": "push"}.get(b.get("result"), "pending")] += 1
                if b["source"] not in ("Ladder Challenge", "Alt Parlay"):
                    t["units"] = rnd(t["units"] + (b.get("units") or 0), 2)
        # the page gets every Pick of the Day and ladder step plus the newest 300 model picks;
        # the Pick Log tab loads whole months from data/records/ when it needs more
        recent += [b for b in data["bets"] if b["source"] != "Model bet"]
        if model_n[0] < 300:
            mb = [b for b in data["bets"] if b["source"] == "Model bet"][:300 - model_n[0]]
            recent += mb; model_n[0] += len(mb)
    save(RECORDS_DIR / "summary.json", {"updated": now.strftime("%Y-%m-%d %I:%M %p ET"),
                                        "note": "Units are 1 unit per bet for Model bets and Pick of the Day. Ladder steps are tracked in dollars on the ladder itself.",
                                        "by_month": summary}, indent=1)
    recent.sort(key=lambda b: (b["date"], {"Pick of the Day": 2, "Ladder Challenge": 1}.get(b["source"], 0)), reverse=True)
    months = sorted({f.stem[5:] for f in RECORDS_DIR.glob("bets_*.json")}, reverse=True)
    return {"summary": summary, "bets": recent, "months": months}


CALIB_PATH = ROOT / "data" / "calibration.json"
PAUSE_MIN_BETS = 150     # a market needs this many graded model leans before it can be paused
PAUSE_ROI = -8.0         # ... and an ROI this bad (%, 1 unit per lean at the posted price)


def calib_record(cal, market, p, res, price):
    """Add one graded model lean. p = model's chance its side wins; res W/L/P; price = posted DK price."""
    if res == "P" or p is None:
        return
    p = max(0.5, min(0.999, p))
    b = str(min(90, int(p * 100) // 5 * 5))                # 50, 55, ... 90 (90 = 90%+)
    win = res == "W"
    units = ((price / 100 if price > 0 else 100 / -price) if price else 100 / 110) if win else -1.0
    for key in ("ALL", market):
        m = cal["buckets"].setdefault(key, {})
        r = m.setdefault(b, {"n": 0, "w": 0, "p": 0.0})
        r["n"] += 1; r["w"] += win; r["p"] = rnd(r["p"] + p, 3)
    r = cal["markets"].setdefault(market, {"n": 0, "w": 0, "p": 0.0, "units": 0.0})
    r["n"] += 1; r["w"] += win; r["p"] = rnd(r["p"] + p, 3); r["units"] = rnd(r["units"] + units, 2)


ACC_MIN_GAMES = 10   # game lines need this many compared games before the accuracy pause can kick in
ACC_WINDOW = 40      # ... measured over the most recent games


def paused_markets(cal, accuracy=None):
    """#8 auto-pause: markets with a big enough sample that keep losing are left out of Pick of the Day and
    the ladder until they recover. Game lines are also paused while the model misses actual results by more
    than DraftKings does (a spread or total pick only makes sense if the model beats the market's number).
    Moneylines use the same margin model as spreads, so they pause with them. Shown on the Model tab."""
    out = {}
    acc = (accuracy or [])[:ACC_WINDOW]
    if len(acc) >= ACC_MIN_GAMES:
        miss = lambda f: sum(abs(f(x)) for x in acc) / len(acc)
        ms, ds = miss(lambda x: -x["model_spread"] - x["actual_margin"]), miss(lambda x: -x["dk_spread"] - x["actual_margin"])
        mt, dt = miss(lambda x: x["model_total"] - x["actual_total"]), miss(lambda x: x["dk_total"] - x["actual_total"])
        if ms > ds:
            out["Spread"] = out["Moneyline"] = f"model misses the margin by {ms:.1f} pts vs DraftKings {ds:.1f} (last {len(acc)} games)"
        if mt > dt:
            out["Total"] = f"model misses the total by {mt:.1f} pts vs DraftKings {dt:.1f} (last {len(acc)} games)"
    for mk, r in (cal or {}).get("markets", {}).items():
        if r["n"] >= PAUSE_MIN_BETS:
            roi = 100 * r["units"] / r["n"]
            if roi <= PAUSE_ROI:
                out[mk] = rnd(roi, 1)
    return out


def _px(v):
    try:
        return int(num(v)) if v not in (None, "N/A") else None
    except (TypeError, ValueError):
        return None


def prop_bet(p, label, date):
    """One model prop pick in the shape the records store (same shape before and after grading)."""
    over = p["model"] > p["dk"]
    px, book = bet_price(p, over)
    return {"key": f'{p["player"]}|{p["stat"]}', "date": date, "game": label, "type": "Prop", "market": "Player Prop",
            "player": p["player"], "team": p.get("team"), "opp": p.get("opp"), "stat": p["stat"],
            "dir": "Over" if over else "Under", "line": p["dk"], "price": px, "price_book": book,
            "model": p["model"], "edge": rnd(p["model"] - p["dk"]),
            "confidence": p.get("conf"), "win_chance": p.get("win_chance"), "win_raw": p.get("win_raw"), "hits": p.get("hits"),
            "fair": rnd(side_fair(p.get("books"), "Over" if over else "Under"), 4) if side_fair(p.get("books"), "Over" if over else "Under") is not None else None,
            "sig": p.get("sig"),
            "side": f'{p["player"]} {"Over" if over else "Under"} {p["dk"]:g} {p["stat"]}'}


def game_bets(g, label, date):
    """Model spread / total picks for one game (g has home, away, model, dk)."""
    dk, out = g.get("dk") or {}, []
    try:
        hs = float(dk["spread"])
    except (KeyError, TypeError, ValueError):
        return out
    sedge = hs - g["model"]["spread"]
    if abs(sedge) >= BET_EDGE_GAME and _px(dk.get("spread_px_home" if sedge > 0 else "spread_px_away")) is not None:
        hp = sedge > 0
        team, opp = (g["home"], g["away"]) if hp else (g["away"], g["home"])
        line = hs if hp else -hs
        out.append({"key": "Spread", "date": date, "game": label, "type": "Spread", "market": "Spread", "team": team, "opp": opp,
                    "stat": "Spread", "dir": "Cover", "line": line, "price": _px(dk.get("spread_px_home" if hp else "spread_px_away")),
                    "model": rnd(-g["model"]["spread"] if hp else g["model"]["spread"]), "edge": rnd(sedge),
                    "side": f"{team} {sgn(line)}", "_hp": hp, "_hs": hs})
    try:
        tl = float(dk["total"])
    except (KeyError, TypeError, ValueError):
        return out
    if tl and abs(g["model"]["total"] - tl) >= BET_EDGE_GAME and _px(dk.get("over_px" if g["model"]["total"] > tl else "under_px")) is not None:
        ov = g["model"]["total"] > tl
        out.append({"key": "Total", "date": date, "game": label, "type": "Total", "market": "Total", "team": None, "opp": None,
                    "stat": "Total", "dir": "Over" if ov else "Under", "line": tl, "price": _px(dk.get("over_px" if ov else "under_px")),
                    "model": g["model"]["total"], "edge": rnd(g["model"]["total"] - tl),
                    "side": f'{"Over" if ov else "Under"} {tl:g}'})
    return out


def prop_strength(p, hist):
    """Confidence (0-100, same formula as Pick of the Day: recent hit rates + edge size) and calibrated win
    chance for a prop's lean side, from games before tonight only. Saved on the prop when it is picked."""
    if not p.get("dk") or p.get("p_over") is None:
        return
    over = p["model"] > p["dk"]
    vals = [STAT_VAL[p["stat"]](r) for r in (hist or [])[::-1] if r["min"] >= 5] if p["stat"] in STAT_VAL else []
    ok = (lambda v: v > p["dk"]) if over else (lambda v: v < p["dk"])
    (a5, n5), (a10, n10), (a15, n15) = _rate(vals, ok, 5), _rate(vals, ok, 10), _rate(vals, ok, 15)
    if not n15:
        return
    rel = abs(p["model"] - p["dk"]) / p["dk"]
    p["hits"] = {"l5": [a5, n5], "l10": [a10, n10], "l15": [a15, n15]}
    p["conf"] = rnd((0.55 * (0.5 * a10 / n10 + 0.25 * a5 / n5 + 0.25 * a15 / n15) + 0.45 * min(rel / 0.25, 1)) * 100, 1)
    pm = p["p_over"] if over else 1 - p["p_over"]
    raw = 0.6 * pm + 0.4 * a15 / n15
    p["win_raw"] = rnd(raw * 100, 1)
    p["win_chance"] = rnd(calibrate(raw) * 100, 1)


def bet_price(p, over):
    """DraftKings price for the side, else the best price at another book: (price, book)."""
    px = p.get("over") if over else p.get("under")
    if px is not None:
        return px, "draftkings"
    best = p.get("best_over" if over else "best_under")
    return (best[0], best[1]) if best and best[0] is not None else (None, None)


def prop_qualifies(p):
    """Does this prop's edge clear the bar to count as a model bet? Big enough in points AND as a share of
    the line (stricter for Unders), but not so big that the model is probably missing news."""
    if not p.get("dk") or bet_price(p, p["model"] > p["dk"])[0] is None:
        return False                                   # no price anywhere: it can't be bet, so it isn't one
    e = p["model"] - p["dk"]
    rel = abs(e) / p["dk"]
    return abs(e) >= BET_EDGE_PROP and (BET_EDGE_PCT_OVER if e > 0 else BET_EDGE_PCT_UNDER) <= rel <= BET_EDGE_PCT_MAX


def select_prop_bets(props):
    """One direction per player per game. Betting Over on one of his stats and Under on another (say PTS Under
    but PRA Over) mostly cancels out, so each player keeps only the side his edges point to overall
    (summed as a share of each line). Returns the set of (player, stat) that count as bets."""
    by_player = {}
    for p in props:
        if prop_qualifies(p):
            by_player.setdefault(norm(p["player"]), []).append(p)
    keep = set()
    for pl, ps in by_player.items():
        lean = sum((p["model"] - p["dk"]) / p["dk"] for p in ps if p["dk"])
        over = lean >= 0
        for p in ps:
            if (p["model"] > p["dk"]) == over:
                keep.add((pl, p["stat"]))
    return keep


def pending_model_bets(props, games):
    """Every model pick on games that have not tipped yet, saved to the records as Pending right away.
    Same rule as grading: props that pass prop_qualifies (one side per player), spreads/totals with BET_EDGE_GAME+."""
    rows = []
    up = {r["id"]: r for r in games if r.get("status") == "Upcoming"}
    for r in up.values():
        rows += game_bets(r, f'{r["away"]} @ {r["home"]}', r["date"])
    by_game = {}
    for p in props:
        if up.get(p["game"]):
            by_game.setdefault(p["game"], []).append(p)
    for gid, ps in by_game.items():
        r, keep = up[gid], select_prop_bets(ps)
        for p in ps:
            if (norm(p["player"]), p["stat"]) in keep:
                rows.append(prop_bet(p, f'{r["away"]} @ {r["home"]}', r["date"]))
    for b in rows:
        b.pop("_hp", None); b.pop("_hs", None)
    return rows


def settle(pending, plog, state, cal=None):
    """Score frozen predictions for games that have finished. Updates state in place."""
    names = {}
    for eid, g in plog["games"].items():
        names[eid] = {norm(p["n"]): p for p in g["players"]}
    done = []
    state["_n_before"] = len(state["settled_bets"])
    for eid, pg in pending["games"].items():
        lg = plog["games"].get(eid)
        if not lg or pg.get("settled"):
            continue
        label = f'{pg["away"]} @ {pg["home"]}'
        margin = lg["home_pts"] - lg["away_pts"]
        total = lg["home_pts"] + lg["away_pts"]
        bets = []
        dk = pg.get("dk")
        if dk:
            hs = float(dk["spread"])
            sedge = hs - pg["model"]["spread"]            # >0: model likes home more than market
            for b in game_bets(pg, label, lg["date"]):
                if b["type"] == "Spread":
                    cover = margin + hs
                    res = "P" if cover == 0 else ("W" if (cover > 0) == b["_hp"] else "L")
                    act = f"{lg['away_pts']}-{lg['home_pts']}"
                else:
                    res = "P" if total == b["line"] else ("W" if (total > b["line"]) == (b["dir"] == "Over") else "L")
                    act = f"Total {total}"
                b.pop("_hp", None); b.pop("_hs", None)
                bets.append({**b, "result": res, "actual": act})
            if cal is not None and sedge:
                hp = sedge > 0
                mm = -pg["model"]["spread"] if hp else pg["model"]["spread"]          # model margin for our side
                ln = hs if hp else -hs
                cov = margin + hs
                if cov:
                    calib_record(cal, "Spread", phi((mm + ln) / GAME_SD), "W" if (cov > 0) == hp else "L",
                                 dk.get("spread_px_home" if hp else "spread_px_away"))
            tedge = pg["model"]["total"] - dk["total"]
            if cal is not None and tedge and total != dk["total"]:
                ov = tedge > 0
                po = 1 - phi((dk["total"] - pg["model"]["total"]) / 17.0)
                calib_record(cal, "Total", po if ov else 1 - po, "W" if (total > dk["total"]) == ov else "L",
                             dk.get("over_px" if ov else "under_px"))
        keep = select_prop_bets(pending["props"].get(eid, []))
        for p in pending["props"].get(eid, []):
            row = names[eid].get(norm(p["player"]))
            is_bet = (norm(p["player"]), p["stat"]) in keep
            if not row:
                # did not play: the pick is void (refunded at the book), so it is closed out as a push
                if is_bet:
                    bets.append({**prop_bet(p, label, lg["date"]), "result": "P", "actual": "Did not play (void)"})
                continue
            actual = {"PTS": row["pts"], "REB": row["reb"], "AST": row["ast"], "3PM": row["tpm"],
                      "BLK": row["blk"], "STL": row["stl"], "PRA": row["pts"] + row["reb"] + row["ast"],
                      "PR": row["pts"] + row["reb"], "PA": row["pts"] + row["ast"],
                      "RA": row["reb"] + row["ast"]}.get(p["stat"])
            if actual is None:
                continue
            key = f'{p["player"]}|{p["stat"]}'
            old = state["residuals"]["player"].get(key, 0.0)
            state["residuals"]["player"][key] = rnd((1 - RES_BETA) * old + RES_BETA * (actual - p.get("base", p["model"])), 2)
            edge = p["model"] - p["dk"]
            if cal is not None and edge and p.get("p_over") is not None and actual != p["dk"]:
                lean_over = edge > 0
                calib_record(cal, p["stat"], p["p_over"] if lean_over else 1 - p["p_over"],
                             "W" if (actual > p["dk"]) == lean_over else "L", p.get("over") if lean_over else p.get("under"))
                if p.get("win_raw") is not None and (p["model"] > p["dk"]) == lean_over:
                    blend_record(cal, p["win_raw"] / 100, "W" if (actual > p["dk"]) == lean_over else "L")
            if is_bet:
                b = prop_bet(p, label, lg["date"])
                res = "P" if actual == p["dk"] else ("W" if (actual > p["dk"]) == (b["dir"] == "Over") else "L")
                bets.append({**b, "result": res, "actual": f'{actual:g} {p["stat"]}'})
        if dk:
            state["accuracy"].insert(0, {"date": lg["date"], "game": label, "model_spread": pg["model"]["spread"],
                                         "dk_spread": float(dk["spread"]), "actual_margin": margin,
                                         "model_total": pg["model"]["total"], "dk_total": dk["total"], "actual_total": total})
        for bet in bets:
            res, price = bet["result"], bet.get("price")
            win = (price / 100 if price and price > 0 else 100 / -price if price else WIN_UNITS)
            units = rnd(win, 2) if res == "W" else (-1.0 if res == "L" else 0.0)
            state["settled_bets"].insert(0, {**bet, "units": rnd(units, 2)})
            rec = state["record"]
            rec["wins"] += res == "W"
            rec["losses"] += res == "L"
            rec["units"] = rnd(rec["units"] + units, 2)
        state["residuals"]["games_learned"] += 1
        pg["settled"] = True
        done.append(eid)
    state["new_bets"] = state["settled_bets"][:len(state["settled_bets"]) - state.get("_n_before", 0)]
    state["settled_bets"] = state["settled_bets"][:500]
    state["accuracy"] = state["accuracy"][:1000]
    log(f"settled {len(done)} games")


# -------------------------------------------------------------------- main
# ------------------------------------------------------------------ First Basket (free: ESPN play-by-play only)
# For every finished game: who jumped the opening tip, which team won it, the 5 starters on each side (on the court
# at tip-off) and who scored the game's first points. Saved to data/first_basket.json. From that: each player's
# first-basket record (overall, as a starter, when his team won the tip and when it lost it), each jumper's tip
# record, each team's tip / scored-first record, and a prediction for every game tonight. Every prediction is graded
# after the game, and the model re-learns from every graded game (how often the tip winner scores first, each
# jumper's win rate, each player's share of his team's first baskets). Costs 0 Odds API credits.
FB_PATH = ROOT / "data" / "first_basket.json"
FB_BACKFILL = 400          # older games read per run until the whole season is in (one run catches up)
FB_TIP_K = 8.0             # pseudo-jumps pulling a jumper's win rate toward 50%
FB_BENCH = 0.03            # rough chance a bench player scores first (subs before the first basket are rare)


def fb_parse(summary, eid, meta):
    """One finished game's tip-off and first basket, or None if ESPN has no play-by-play for it."""
    plays = summary.get("plays") or []
    teams, who = {}, {}
    for tm in (summary.get("boxscore") or {}).get("players", []):
        tid, ab = str(tm["team"].get("id")), abbr(tm["team"].get("abbreviation"))
        teams[tid] = ab
        for blk in tm.get("statistics", [])[:1]:
            for a in blk.get("athletes", []):
                ath = a.get("athlete") or {}
                who[str(ath.get("id"))] = {"n": ath.get("displayName", ""), "t": ab, "st": bool(a.get("starter"))}
    if not plays or not who:
        return None
    starters = {}
    for v in who.values():
        if v["st"]:
            starters.setdefault(v["t"], []).append(v["n"])
    first = next((p for p in plays if p.get("scoringPlay")), None)
    if not first:
        return None
    fi = plays.index(first)
    jb = next((p for p in plays[:fi + 1] if str((p.get("type") or {}).get("id")) == "615"
               and (p.get("period") or {}).get("number", 1) == 1), None)
    rec = {"date": meta["date"], "away": meta["away"], "home": meta["home"], "starters": starters,
           "jumpers": [], "tip": None}
    if jb:
        parts = [who.get(str((x.get("athlete") or {}).get("id"))) for x in jb.get("participants") or []]
        rec["jumpers"] = [{"n": p["n"], "t": p["t"]} for p in parts[:2] if p]
        tip = teams.get(str((jb.get("team") or {}).get("id")))
        if not tip and len(parts) > 2 and parts[2]:
            tip = parts[2]["t"]                         # the player who gained possession
        rec["tip"] = tip
    sc = who.get(str(((first.get("participants") or [{}])[0].get("athlete") or {}).get("id")))
    team = teams.get(str((first.get("team") or {}).get("id"))) or (sc or {}).get("t")
    rec["first"] = {"n": sc["n"] if sc else "", "t": team, "pts": first.get("scoreValue"),
                    "how": (first.get("text") or "").strip()[:90], "clock": (first.get("clock") or {}).get("displayValue", ""),
                    "ft": "free throw" in (first.get("text") or "").lower(), "starter": bool(sc and sc["st"])}
    return rec


def fb_ingest(plog, fb):
    games = fb.setdefault("games", {})
    miss = fb.setdefault("missing", {})
    todo = sorted((e for e in plog["games"] if e not in games and miss.get(e, 0) < 3),
                  key=lambda e: plog["games"][e]["date"], reverse=True)[:FB_BACKFILL]
    added = 0
    for eid in todo:
        s = get(f"{ESPN}/summary", event=eid)
        rec = fb_parse(s, eid, plog["games"][eid]) if s else None
        if rec:
            games[eid] = rec
            miss.pop(eid, None)
            added += 1
        else:
            miss[eid] = miss.get(eid, 0) + 1
    log(f"first basket: read {added} of {len(todo)} games this run; {len(games)} games on record")


def _log5(a, b):
    return a * (1 - b) / max(1e-9, a * (1 - b) + b * (1 - a))


def _sig(z):
    return 1 / (1 + math.exp(-z))


def _logit(p):
    p = min(0.999, max(0.001, p))
    return math.log(p / (1 - p))


def _ppg(idx, n, before=None):
    """Points a game in his last 15 starts (all games if he hasn't started), before a date if given."""
    rs = [r for r in (idx.get(norm(n)) or []) if before is None or r["date"] < before][-25:]
    st = [r for r in rs if r.get("st")][-15:] or rs[-15:]
    return sum(r["pts"] for r in st) / len(st) if st else 0.0


def fb_history(fb, idx):
    """Every finished game as the model saw it that morning: tip chances from the jumpers' records up to then, how
    often the tip winner had scored first up to then, and each starter's scoring up to then."""
    out, J, tk, tf = [], {}, 0, 0
    for eid, g in sorted(fb.get("games", {}).items(), key=lambda kv: kv[1]["date"]):
        f, A, H, st, tip = g.get("first") or {}, g["away"], g["home"], g.get("starters") or {}, g.get("tip")
        if f.get("n") and f.get("t") in (A, H) and len(st.get(A, [])) == 5 and len(st.get(H, [])) == 5:
            a = (tf + 0.57 * 40) / (tk + 40)
            r = {}
            for t in (A, H):
                js = [x for x in g.get("jumpers") or [] if x["t"] == t]
                j = J.get(js[0]["n"]) if js else None
                r[t] = (j["w"] + FB_TIP_K * 0.5) / (j["n"] + FB_TIP_K) if j else 0.5
            pt = _log5(r[A], r[H])
            out.append({"eid": eid, "date": g["date"], "A": A, "H": H, "ptA": pt * a + (1 - pt) * (1 - a),
                        "five": {t: [(n, math.log(_ppg(idx, n, g["date"]) + 1)) for n in st[t]] for t in (A, H)},
                        "sc": f["n"], "st": f["t"]})
        if tip and f.get("t"):
            tk += 1
            tf += tip == f["t"]
        for j in g.get("jumpers") or []:
            x = J.setdefault(j["n"], {"w": 0, "n": 0})
            x["n"] += 1
            x["w"] += tip == j["t"]
    return out


def _fb_within(w, five):
    m = max(w * v for _, v in five)
    e = [(n, math.exp(w * v - m)) for n, v in five]
    z = sum(x for _, x in e)
    return {n: x / z for n, x in e}


def fb_fit(H):
    """Two numbers re-learned from every game: how much scoring decides which starter scores first (w), and how much
    being at home adds to scoring first (hb). Picked to fit the season's games best (lowest log loss)."""
    if len(H) < 40:
        return 0.6, 0.16
    best_w = min((x / 10 for x in range(0, 16)),
                 key=lambda w: sum(-math.log(_fb_within(w, r["five"][r["st"]])[r["sc"]]) for r in H))
    best_h = min((x / 100 for x in range(-20, 41, 2)),
                 key=lambda h: sum(-math.log(_sig(_logit(r["ptA"]) - h) if r["st"] == r["A"] else 1 - _sig(_logit(r["ptA"]) - h)) for r in H))
    return best_w, best_h


def fb_backtest(H, start=100, every=20):
    """Walk-forward test over the season: each game predicted only from the games before it (starters as announced)."""
    res, w, hb = [], None, None
    for i in range(start, len(H)):
        if w is None or (i - start) % every == 0:
            w, hb = fb_fit(H[:i])
        r = H[i]
        pA = _sig(_logit(r["ptA"]) - hb)
        probs = {}
        for t, pt in ((r["A"], pA), (r["H"], 1 - pA)):
            for n, p in _fb_within(w, r["five"][t]).items():
                probs[n] = pt * p
        rank = sorted(probs, key=lambda n: -probs[n])
        res.append({"top": rank[0] == r["sc"], "top3": r["sc"] in rank[:3], "team": (pA >= 0.5) == (r["st"] == r["A"]),
                    "p_sc": probs.get(r["sc"], 0.0), "p_top": probs[rank[0]]})
    n = len(res)
    if not n:
        return None
    return {"n": n, "top": sum(x["top"] for x in res), "top3": sum(x["top3"] for x in res), "team": sum(x["team"] for x in res),
            "exp_top": rnd(sum(x["p_top"] for x in res), 1), "ll": rnd(-sum(math.log(max(x["p_sc"], 1e-4)) for x in res) / n, 3),
            "ll_random": rnd(math.log(10), 3)}


def fb_learn(fb, idx):
    """Records for every player, jumper and team, plus what the predictions learn from."""
    G = sorted(fb.get("games", {}).items(), key=lambda kv: kv[1]["date"])
    P, T, J = {}, {}, {}
    tip_known = tip_first = 0
    for eid, g in G:
        f, tip = g.get("first") or {}, g.get("tip")
        for t in (g["away"], g["home"]):
            tr = T.setdefault(t, {"team": t, "g": 0, "tips": 0, "tip_known": 0, "first": 0, "first_won_tip": 0, "first_lost_tip": 0})
            tr["g"] += 1
            tr["first"] += f.get("t") == t
            if tip:
                tr["tip_known"] += 1
                tr["tips"] += tip == t
                if f.get("t") == t:
                    tr["first_won_tip" if tip == t else "first_lost_tip"] += 1
            for n in (g.get("starters") or {}).get(t, []):
                p = P.setdefault(n, {"player": n, "team": t, "starts": 0, "fb": 0, "fb_start": 0, "start_won": 0, "fb_won": 0,
                                     "start_lost": 0, "fb_lost": 0, "team_first": 0, "last": None, "ft": 0})
                p["team"] = t
                p["starts"] += 1
                p["team_first"] += f.get("t") == t
                if tip:
                    won = tip == t
                    p["start_won" if won else "start_lost"] += 1
                    if f.get("n") == n:
                        p["fb_won" if won else "fb_lost"] += 1
        if f.get("n"):
            p = P.setdefault(f["n"], {"player": f["n"], "team": f["t"], "starts": 0, "fb": 0, "fb_start": 0, "start_won": 0,
                                      "fb_won": 0, "start_lost": 0, "fb_lost": 0, "team_first": 0, "last": None, "ft": 0})
            p["fb"] += 1
            p["fb_start"] += bool(f.get("starter"))
            p["ft"] += bool(f.get("ft"))
            p["last"] = g["date"]
        for j in g.get("jumpers") or []:
            r = J.setdefault(j["n"], {"player": j["n"], "team": j["t"], "jumps": 0, "won": 0, "dates": []})
            r["team"] = j["t"]
            r["jumps"] += 1
            r["won"] += tip == j["t"]
            r["dates"].append(g["date"])
        if tip and f.get("t"):
            tip_known += 1
            tip_first += tip == f["t"]
    # how often the team that wins the tip scores first, shrunk toward the long-run NBA rate (~57%)
    a = (tip_first + 0.57 * 40) / (tip_known + 40)
    # shot-share prior: each player's share of his team's shots (FGA + 0.44 FTA) in his last 15 games
    for n, p in P.items():
        rs = (idx.get(norm(n)) or [])[-15:]
        tm = [r for r in rs if r.get("st")] or rs
        p["shots"] = rnd(sum(r["fga"] + 0.44 * r["fta"] for r in tm) / len(tm), 2) if tm else 0.0
    for j in J.values():
        j["rate"] = rnd((j["won"] + FB_TIP_K * 0.5) / (j["jumps"] + FB_TIP_K), 3)
        j["dates"] = j["dates"][-20:]
    return P, T, J, {"tip_first": rnd(a, 3), "tip_known": tip_known, "tip_first_raw": tip_first}


def fb_lineup(team, fb, injuries, idx=None):
    """Projected starters: the team's most frequent starters over its last 5 games, minus anyone ruled out."""
    out = {norm(i["player"]) for i in injuries if i.get("team") == team and i["status"].lower() == "out"}
    doubt = {norm(i["player"]) for i in injuries if i.get("team") == team and i["status"].lower() in ("doubtful",)}
    recent = [g for g in sorted(fb.get("games", {}).values(), key=lambda g: g["date"], reverse=True)
              if team in (g["away"], g["home"])][:5]
    cnt, last = {}, {}
    for k, g in enumerate(recent):
        for n in (g.get("starters") or {}).get(team, []):
            cnt[n] = cnt.get(n, 0) + 1
            last.setdefault(n, k)
    pool = sorted((n for n in cnt if norm(n) not in out and norm(n) not in doubt), key=lambda n: (-cnt[n], last[n]))[:5]
    if len(pool) < 5 and idx:
        # a starter is out: his spot goes to the healthy teammate playing the most minutes lately
        since = (date.today() - timedelta(days=21)).isoformat()
        bench = []
        for rs in idx.values():
            r = rs[-1]
            if r["t"] != team or r["date"] < since or r["n"] in pool or norm(r["n"]) in out or norm(r["n"]) in doubt:
                continue
            bench.append((-sum(x["min"] for x in rs[-5:]) / len(rs[-5:]), r["n"]))
        pool += [n for _, n in sorted(bench)[:5 - len(pool)]]
    return pool, [n for n in cnt if norm(n) in out or norm(n) in doubt]


def fb_predict(slate, fb, P, T, J, L, injuries, idx=None):
    """Tonight: chance each team wins the tip, scores first, and each starter scores the first basket."""
    a = L["tip_first"]
    preds = []
    for g in slate:
        if g["status"] != "Upcoming":
            continue
        side = {}
        for t in (g["away"], g["home"]):
            five, missing = fb_lineup(t, fb, injuries, idx)
            # likely jumper: whoever jumped most for this team lately, if he's in tonight's projected five
            js = sorted((j for j in J.values() if j["team"] == t and j["player"] in five),
                        key=lambda j: (-sum(d >= (date.today() - timedelta(days=30)).isoformat() for d in j["dates"]), -j["jumps"]))
            jumper = js[0] if js else None
            side[t] = {"five": five, "missing": missing, "jumper": jumper}
        A, H = g["away"], g["home"]
        ra = side[A]["jumper"]["rate"] if side[A]["jumper"] else 0.5
        rh = side[H]["jumper"]["rate"] if side[H]["jumper"] else 0.5
        p_tip = {A: _log5(ra, rh)}
        p_tip[H] = 1 - p_tip[A]
        pa_raw = p_tip[A] * a + (1 - p_tip[A]) * (1 - a)
        pa = _sig(_logit(pa_raw) - L.get("home_edge", 0.16))
        p_first = {A: pa, H: 1 - pa}
        players = []
        for t in (A, H):
            five = side[t]["five"]
            if not five:
                continue
            ppg = {n: _ppg(idx or {}, n) for n in five}
            within = _fb_within(L.get("w_pts", 0.6), [(n, math.log(ppg[n] + 1)) for n in five])
            for n in five:
                p = P.get(n) or {}
                share = (1 - FB_BENCH) * within[n]
                prob = p_first[t] * share
                players.append({"player": n, "team": t, "p": rnd(prob * 100, 1), "share": rnd(share * 100, 1), "ppg": rnd(ppg[n], 1),
                                "fair": american(1 / max(prob, 1e-6)), "fb": p.get("fb", 0), "starts": p.get("starts", 0),
                                "fb_won": p.get("fb_won", 0), "start_won": p.get("start_won", 0),
                                "fb_lost": p.get("fb_lost", 0), "start_lost": p.get("start_lost", 0),
                                "jumper": bool(side[t]["jumper"] and side[t]["jumper"]["player"] == n)})
        players.sort(key=lambda x: -x["p"])
        jinfo = {t: ({"player": side[t]["jumper"]["player"], "won": side[t]["jumper"]["won"], "jumps": side[t]["jumper"]["jumps"],
                      "rate": rnd(side[t]["jumper"]["rate"] * 100, 1)} if side[t]["jumper"] else None) for t in (A, H)}
        preds.append({"eid": g["event_id"], "game": g["id"], "date": g["date"], "time": g["time"], "away": A, "home": H,
                      "tip": {t: rnd(p_tip[t] * 100, 1) for t in (A, H)}, "first": {t: rnd(p_first[t] * 100, 1) for t in (A, H)},
                      "jumpers": jinfo, "missing": {t: side[t]["missing"] for t in (A, H)}, "players": players})
    return preds


def fb_grade(fb, preds, now):
    """Save each game's prediction until tip-off (then it's locked), and grade it once the game is on record."""
    book = fb.setdefault("preds", {})
    for x in preds:
        if x["eid"] in book and book[x["eid"]].get("result"):
            continue
        top = x["players"][0] if x["players"] else None
        tteam = max(x["tip"], key=x["tip"].get)
        fteam = max(x["first"], key=x["first"].get)
        book[x["eid"]] = {"date": x["date"], "game": x["game"], "tip": tteam, "tip_p": x["tip"][tteam],
                          "first": fteam, "first_p": x["first"][fteam],
                          "top": top["player"] if top else None, "top_p": top["p"] if top else None,
                          "top3": [p["player"] for p in x["players"][:3]], "at": now.strftime("%Y-%m-%d %I:%M %p ET")}
    for eid, b in book.items():
        g = fb.get("games", {}).get(eid)
        if b.get("result") or not g:
            continue
        f = g.get("first") or {}
        b["result"] = {"tip": g.get("tip"), "first_team": f.get("t"), "scorer": f.get("n"),
                       "tip_hit": (b["tip"] == g.get("tip")) if g.get("tip") else None,
                       "first_hit": b["first"] == f.get("t"), "top_hit": b.get("top") == f.get("n"),
                       "top3_hit": f.get("n") in (b.get("top3") or [])}
    graded = [b for b in book.values() if b.get("result")]
    def rate(k):
        xs = [b["result"][k] for b in graded if b["result"][k] is not None]
        return {"w": sum(xs), "n": len(xs)}
    rec = {"tip": rate("tip_hit"), "first": rate("first_hit"), "top": rate("top_hit"), "top3": rate("top3_hit")}
    hist = sorted(graded, key=lambda b: b["date"], reverse=True)[:40]
    return rec, hist


def build_first_basket(plog, idx, slate, injuries, now):
    fb = load(FB_PATH, {"note": "Every game's opening tip and first basket (ESPN play-by-play), plus the model's predictions.",
                        "games": {}, "missing": {}, "preds": {}})
    fb_ingest(plog, fb)
    P, T, J, L = fb_learn(fb, idx)
    hist = fb_history(fb, idx)
    L["w_pts"], L["home_edge"] = fb_fit(hist)
    try:
        L["backtest"] = fb_backtest(hist)
    except Exception as e:
        log(f"first basket: backtest failed ({e})")
        L["backtest"] = None
    L["home_first"] = sum(r["st"] == r["H"] for r in hist)
    L["n_hist"] = len(hist)
    preds = fb_predict(slate, fb, P, T, J, L, injuries, idx)
    rec, graded = fb_grade(fb, preds, now)
    save(FB_PATH, fb, indent=None)
    G = sorted(fb["games"].items(), key=lambda kv: kv[1]["date"], reverse=True)
    recent = [{"date": g["date"], "away": g["away"], "home": g["home"], "tip": g.get("tip"),
               "jumpers": g.get("jumpers"), **{k: (g.get("first") or {}).get(k) for k in ("n", "t", "how", "clock", "ft", "starter")}}
              for _, g in G[:80]]
    players = sorted((p for p in P.values() if p["fb"] or p["starts"] >= 3), key=lambda p: (-p["fb"], -p["starts"]))
    for p in players:
        p.pop("shots", None)
    jumpers = sorted((j for j in J.values()), key=lambda j: -j["jumps"])
    for j in jumpers:
        j.pop("dates", None)
        j["rate"] = rnd(j["won"] / j["jumps"] * 100, 1) if j["jumps"] else None
    bt = L.get("backtest") or {}
    log(f"first basket: learned scoring weight {L['w_pts']}, home edge {L['home_edge']}; season test "
        f"top pick {bt.get('top')}/{bt.get('n')}, top 3 {bt.get('top3')}/{bt.get('n')}, team {bt.get('team')}/{bt.get('n')}")
    log(f"first basket: {len(preds)} games predicted; tip winner scores first {L['tip_first_raw']}/{L['tip_known']}; "
        f"record top pick {rec['top']['w']}/{rec['top']['n']}, team {rec['first']['w']}/{rec['first']['n']}")
    return {"updated": now.strftime("%m/%d %I:%M %p ET"), "games": len(fb["games"]), "learn": L, "players": players,
            "teams": sorted(T.values(), key=lambda t: t["team"]), "jumpers": jumpers, "recent": recent,
            "preds": preds, "record": rec, "graded": graded}


def main():
    now = datetime.now(ET)
    global CREDITS
    CREDITS = Credits(now)
    slot = "tipcheck" if TIP_CHECK else "overnight" if now.hour < 6 else ("pretip" if now.hour >= 17 else "morning")
    log(f"run slot: {slot}; daily credit limit {DAILY_CREDIT_LIMIT}, used so far today {CREDITS.state['used_today']}")
    today = now.date()
    prev = load(OUT, {})
    plog = load(LOG_PATH, {"games": {}, "through": None})
    if plog.get("v") != 2:                       # older log lacks shot/turnover detail: rebuild once
        plog = {"games": {}, "through": None, "v": 2}
    pending = load(PENDING_PATH, {"games": {}, "props": {}})

    state = {
        "residuals": {"player": prev.get("residuals", {}).get("player") or {}, "team": [],
                      "games_learned": prev.get("residuals", {}).get("games_learned", 0),
                      "history": [], "alpha": 0.35},
        "settled_bets": prev.get("settled_bets", []),
        "record": prev.get("record") or {"wins": 0, "losses": 0, "units": 0},
        "prediction_history": prev.get("prediction_history", []),
        "accuracy": prev.get("accuracy", []),
    }
    if isinstance(state["residuals"]["player"], list):
        state["residuals"]["player"] = {}

    # 1. results in
    ingest(plog, today)
    load_tracking(today, refresh=not TIP_CHECK)
    try:
        book_info = learn_books(plog)
    except Exception as e:
        log(f"books: learning failed ({e}); equal weights this run")
        book_info = {}
    # 2. score what we predicted
    cal = load(CALIB_PATH, {"note": "Every graded model lean (all posted props, spreads and totals), bucketed by the model's win chance.",
                            "buckets": {}, "markets": {}})
    settle(pending, plog, state, cal)
    global CAL_MAP
    blend_n = sum(r["n"] for r in (cal.get("blend") or {}).values())
    if blend_n >= CAL_BLEND_MIN:
        CAL_MAP = build_cal_map({"buckets": {"ALL": cal["blend"]}})
        log(f"calibration: built from {blend_n} graded blended win chances")
    else:
        CAL_MAP = build_cal_map(cal)
        log(f"calibration: built from raw model leans ({blend_n}/{CAL_BLEND_MIN} blended win chances graded so far)")
    log("calibration map: " + ", ".join(f"{x * 100:.0f}%->{y * 100:.0f}%" for x, y in CAL_MAP))
    global ALT_CAL_MAP, ALT_CAL_N
    if not cal.get("alt_backfilled"):
        for x in load(ALT_LOG, {}).get("ladders", []):
            if x.get("result") in ("W", "L", "P") and x.get("value") is not None:
                for r in x["rungs"]:
                    alt_calib_record(cal, r["p"] / 100, x["value"] > r["line"])
        cal["alt_backfilled"] = True
    ALT_CAL_MAP, ALT_CAL_N = build_alt_cal_map(cal)
    log(f"alt-line calibration: {ALT_CAL_N} graded rungs; " + ", ".join(f"{x * 100:.0f}%->{y * 100:.0f}%" for x, y in ALT_CAL_MAP))
    state["residuals"]["alpha"] = rnd(0.12 + 0.33 * math.exp(-state["residuals"]["games_learned"] / 60), 3)

    # 3. slate: yesterday..tomorrow
    slate = []
    for off in (-1, 0, 1):
        evs = scoreboard(today + timedelta(days=off))
        if evs is None:
            if off == 0:
                log("could not load today's scoreboard; leaving existing data untouched")
                return 1
            continue
        slate += [parse_event(e) for e in evs]
    t_iso = today.isoformat()
    # Only current games are published: live, upcoming from today on, and today's finals.
    # Older results live in data/ (for settlement), never on the page.
    slate = [g for g in slate if g["status"] == "Live"
             or (g["status"] == "Final" and g["date"] == t_iso)
             or (g["status"] == "Upcoming" and g["date"] >= t_iso)]
    if not slate:
        log("no games today or tomorrow; publishing an empty slate")

    ratings, lg = team_ratings(plog)
    positions = refresh_positions(today)
    dfn = team_defense(plog, positions)
    idx = player_index(plog)
    injuries = fetch_injuries(slate)
    if injuries is None:
        injuries = prev.get("injuries", [])
    boosts = injury_boosts(idx, injuries, positions)
    out_set = {(norm(i["player"])) for i in injuries if i["status"].lower() == "out"}
    upcoming = [g for g in slate if g["status"] == "Upcoming"]
    # Spend in priority order: game lines (3) -> props for today's games, earliest tip first -> futures (once a day).
    # Overnight runs skip props: most lines are not posted yet and they move before tip-off.
    if upcoming and slot not in ("overnight", "tipcheck") and ODDS_KEY:
        CREDITS.spend(f"{ODDS}/events", 0, "balance check")   # free call: reads the key's real balance before any paid call
    gml = odds_game_lines() if (upcoming and slot not in ("overnight", "tipcheck")) else {}   # 1 AM lines move before anyone bets them
    def tip(g):
        m = re.match(r"(\d+):(\d+) (AM|PM)", g["time"])
        return (int(m.group(1)) % 12 + (12 if m.group(3) == "PM" else 0)) * 60 + int(m.group(2)) if m else 9999
    todays_up = sorted([g for g in upcoming if g["date"] == t_iso], key=tip)
    if gml:   # props only for games whose game lines are posted (props come out after them)
        todays_up = [g for g in todays_up if (NAME_FIX.get(g["names"][g["away"]], g["names"][g["away"]]), NAME_FIX.get(g["names"][g["home"]], g["names"][g["home"]])) in gml] or todays_up
    prop_lines = odds_props(todays_up, idx) if (todays_up and slot not in ("overnight", "tipcheck")) else {}
    for g in upcoming:
        hit = gml.get((NAME_FIX.get(g["names"][g["away"]], g["names"][g["away"]]), NAME_FIX.get(g["names"][g["home"]], g["names"][g["home"]])))
        if hit:
            g["_lines"] = {**hit, "provider": "DraftKings"}
    rest = team_rest(plog, slate)
    standings = fetch_standings() or prev.get("standings")
    fut_fresh = (prev.get("futures") or {}).get("updated", "")[:5] == now.strftime("%m/%d")
    futures = (None if fut_fresh else fetch_futures()) or prev.get("futures")

    games, props = [], []
    for g in slate:
        eid = g["event_id"]
        frozen = pending["games"].get(eid)
        if frozen and g["status"] != "Upcoming":
            model, dk = frozen["model"], frozen.get("dk")        # lines frozen at tip-off
        else:
            model, dk = model_game(g, ratings, lg), g["_lines"]
            if slot == "tipcheck" and frozen and frozen.get("dk"):
                dk = frozen["dk"]                                # free check: keep the lines from the last paid run
            if dk:
                dk = {k: v for k, v in dk.items() if k != "provider"}
            pending["games"][eid] = {"away": g["away"], "home": g["home"], "date": g["date"],
                                     "model": model, "dk": dk}
        row = {"id": g["id"], "date": g["date"], "time": g["time"], "away": g["away"], "home": g["home"],
               "model": model, "dk": dk or {"spread": "N/A", "total": 0, "ml_away": "N/A", "ml_home": "N/A"},
               "status": g["status"], "rest": rest.get(eid, {})}
        if dk:
            row["spread_edge"] = rnd(float(dk["spread"]) - model["spread"])
            row["total_edge"] = rnd(model["total"] - dk["total"])
            side = "home" if row["spread_edge"] > 0 else "away"
            row["note"] = (f'Model {g["home"]} {sgn(model["spread"])}, total {model["total"]:g}; '
                           f'leans {g[side]} vs the market spread.' if abs(row["spread_edge"]) >= 0.5
                           else "Model and market are close; no strong spread lean.")
        else:
            row["spread_edge"], row["total_edge"] = 0, 0
            row["note"] = "No market line available yet."
        if "score" in g:
            row["score"] = g["score"]
            if g["status"] == "Final":
                row["actual_margin"] = g["score"]["home"] - g["score"]["away"]
                row["actual_total"] = g["score"]["home"] + g["score"]["away"]
        games.append(row)

        # props
        if g["status"] == "Upcoming" and eid in prop_lines:
            fresh = []
            for player, stat, line, over_px, under_px, *extra in prop_lines[eid]:
                extra = extra[0] if extra else {}
                hist = idx.get(norm(player))
                if not hist or norm(player) in out_set:
                    continue
                team = hist[-1]["t"]
                if team not in (g["home"], g["away"]):
                    continue
                opp = g["away"] if team == g["home"] else g["home"]
                bst = boosts.get(norm(player))
                proj = project_player(hist, dfn, opp, bst, sched_ctx(row, team))
                if not proj or stat not in proj:
                    continue
                mdl = with_residual(state, hist[-1]["n"], stat, proj[stat])
                cl = project_player_classic(hist, dfn, opp, bst, sched_ctx(row, team))
                extra = {**extra, "model_classic": with_residual(state, hist[-1]["n"], stat, cl[stat]) if cl and stat in cl else mdl}
                fresh.append({"player": hist[-1]["n"], "team": team, "opp": opp, "game": g["id"], "stat": stat,
                              "model": mdl, "base": proj[stat], "matchup": proj["_matchup"][stat],
                              "injury": proj["_injury"][stat], "inj_out": sorted(set(bst["out"])) if bst else [],
                              "sched": proj["_sched"], "sched_notes": proj["_sched_notes"],
                              "role_note": proj["_role"], "usage_note": proj["_usage"], "trk_notes": proj["_tracking"],
                              "p_over": p_over_for(stat, mdl, line, hist),
                              "dk": line, "over": over_px, "under": under_px, **extra})
            if fresh:
                old = {(norm(x["player"]), x["stat"]): x for x in pending["props"].get(eid, [])}
                stamp_t = now.strftime("%I:%M %p").lstrip("0")
                for x in fresh:
                    o = old.get((norm(x["player"]), x["stat"])) or {}
                    fo, nb = market_fair(x.get("books"))
                    x["mkt_hist"] = (o.get("mkt_hist") or [])[-5:] + [{"t": stamp_t, "line": x["dk"], "over": x.get("over"),
                                                                       "under": x.get("under"), "fair": fo, "n": nb,
                                                                       "books": x.get("books")}]
                    for snap in x["mkt_hist"][1:-1]:
                        snap.pop("books", None)               # keep every book's prices only at open and now (file size)
                    x["inj_at_line"] = x.get("inj_out") or []
                pending["props"][eid] = fresh
        elif g["status"] == "Upcoming" and pending["props"].get(eid):
            # No new lines this run (saves credits): keep the saved DraftKings lines but re-project them
            # with the latest box scores, matchup and injury data. Costs nothing.
            pending["props"][eid] = [p for p in pending["props"][eid] if norm(p["player"]) not in out_set]
            for p in pending["props"][eid]:
                hist = idx.get(norm(p["player"]))
                if not hist:
                    continue
                opp = g["away"] if p["team"] == g["home"] else g["home"]
                bst = boosts.get(norm(p["player"]))
                proj = project_player(hist, dfn, opp, bst, sched_ctx(row, p["team"]))
                cl = project_player_classic(hist, dfn, opp, bst, sched_ctx(row, p["team"]))
                if cl and p["stat"] in cl:
                    p["model_classic"] = with_residual(state, p["player"], p["stat"], cl[p["stat"]])
                if proj and p["stat"] in proj:
                    p.update(opp=opp, model=with_residual(state, p["player"], p["stat"], proj[p["stat"]]), base=proj[p["stat"]],
                             matchup=proj["_matchup"][p["stat"]],
                             injury=proj["_injury"][p["stat"]], inj_out=sorted(set(bst["out"])) if bst else [],
                             sched=proj["_sched"], sched_notes=proj["_sched_notes"],
                             role_note=proj["_role"], usage_note=proj["_usage"], trk_notes=proj["_tracking"],
                             p_over=p_over_for(p["stat"], p["model"], p["dk"], hist))
        for p in pending["props"].get(eid, []):
            prop_strength(p, idx.get(norm(p["player"])))
            e = rnd(p["model"] - p["dk"])
            props.append({**p, "edge": e, "side": "Over" if e > 0 else "Under", "sig": prop_signals(idx.get(norm(p["player"]), []), p["stat"])})

    add_tier_hits(props, idx, dfn)

    # 3b. Pick of the Day: re-picked each run until its game tips off, then locked and saved for good
    potd_log = load(POTD_LOG, None)
    potd_hist = potd_log["picks"] if potd_log else prev.get("potd_history", [])
    grade_potd(potd_hist, plog)
    todays = next((h for h in potd_hist if h["date"] == t_iso), None)
    locked = bool(todays) and bool(todays.get("result") or next((g["status"] != "Upcoming" for g in slate if g["event_id"] == todays["eid"]), True))
    potd_alts = prev.get("potd_alts", []) if locked else []
    if todays and locked and not todays.get("locked_at"):
        todays["locked_at"] = now.strftime("%Y-%m-%d %I:%M %p ET")
    paused = paused_markets(cal, state["accuracy"])
    # Picks only skip game lines while the model trails DraftKings on actual results; prop markets are no longer
    # paused for picks, because picks now learn from their own record (pick trust) instead of every lean.
    pick_paused = {k: v for k, v in paused.items() if isinstance(v, str)}
    lad_state = load(LADDER_PATH, {})
    learn_pick_trust([h for h in potd_hist if h["date"] < t_iso], [x for x in lad_state.get("steps", []) if x["date"] < t_iso])
    try:
        brain_info = learn_brain(idx, plog, today)
    except Exception as e:                                   # never let learning break picking
        log(f"brain: learning failed ({e}); using the old win chances this run")
        BRAIN.update(w=None)
        brain_info = {"n": 0, "active": False, "error": str(e)}
    _, _, all_cands = pick_of_the_day(props, games, slate, idx, plog, injuries, t_iso, pick_paused)
    add_win_probs(all_cands)
    all_cands.sort(key=lambda c: (-c["p_win"], -c["ev"]))

    # 3b-1. Alt-line ladders: lowest spending priority, morning run only, for the games of the best bets. Fetched
    # before the picks so today's alt lines can compete for Pick of the Day in the same run.
    alt_ladders = prev.get("alt_ladders", []) if prev.get("alt_date") == t_iso else []
    alt_date = prev.get("alt_date") if alt_ladders else None
    if slot == "morning" and todays_up:
        ranked = []
        # same game order as before (old pick score, old filters), so the Alt Parlay sees the same alt lines
        for c in sorted([c for c in all_cands if c.get("old_ok")], key=lambda c: -c["rank_score"]):
            gg = next((g for g in todays_up if g["event_id"] == c["eid"]), None)
            if gg and gg not in ranked:
                ranked.append(gg)
        for g in todays_up:
            if g not in ranked:
                ranked.append(g)
        alt = odds_alt_lines(ranked[:ALT_GAMES], slate)
        built = build_alt_ladders(alt, slate, idx, props, injuries)
        if built:
            alt_ladders, alt_date = built, t_iso
    alt_today = alt_ladders if alt_date == t_iso else []
    # Pick of the Day, the Ladder and the Alt Parlay are always different plays. A step that already locked (its
    # game tipped first) keeps its bets; the others step around it.
    st_now = {g["event_id"]: g["status"] for g in slate}
    def locked_keys(path):
        x = next((s for s in load(path, {}).get("steps", []) if s["date"] == t_iso), None)
        if x and (x.get("result") or any(st_now.get(e, "Final") != "Upcoming" for e in step_eids(x))):
            return step_keys(x)
        return set()
    # Only a Pick of the Day or Ladder step that already LOCKED (its game tipped first) can block the Alt Parlay.
    held = locked_keys(LADDER_PATH) | ({bet_key(todays)} - {None} if todays and locked else set())
    # 3b-2. Alt Parlay ladder FIRST, exactly as it has always picked (its own self-correcting alt-line chances):
    # it has the best record, so the Pick of the Day and the Ladder step around its play, never the other way.
    alt_lad = run_ladder(load(ALT_LADDER_PATH, {}), plog, [c for c in alt_ladder_cands(alt_today, slate)
                                                          if norm(c["player"]) not in out_set and bet_key(c) not in held],
                         slate, t_iso, now, choose=choose_alt_step, tag="alt parlay")
    alt_step = next((x for x in alt_lad.get("steps", []) if x["date"] == t_iso), None)
    alt_keys = step_keys(alt_step) if alt_step else set()
    alt_cands = [c for c in alt_potd_cands(alt_today, slate, idx, props) if norm(c["player"]) not in out_set]

    lad_keys = locked_keys(LADDER_PATH) | alt_keys
    # The Pick of the Day: the bet with the highest LEARNED win chance on today's board (main lines, game lines and
    # alt lines), priced -250 to +150 and not far below fair. Confidence = that learned chance.
    pool = [c for c in all_cands + alt_cands if -250 <= c["price"] <= 150 and c["ev"] >= PICK_EV_FLOOR and bet_key(c) not in lad_keys]
    # Bets that aren't losing bets at the best available price come first; only if there are none does it fall back
    # to the rest (a pick is always made). Highest win chance wins within each group.
    pool.sort(key=lambda c: (c["ev"] < 0, -c["p_win"], -c["ev"]))
    pick = pool[0] if pool else None
    seen, new_alts = {bet_key(pick)} if pick else set(), []
    for c in pool[1:]:
        if bet_key(c) not in seen:
            seen.add(bet_key(c)); new_alts.append(c)
        if len(new_alts) == 6:
            break
    # Keep today's earlier Pick of the Day until tip-off unless its player is ruled out, the bet is gone or no longer
    # playable, or a new pick beats it by POTD_SWAP_MARGIN points of learned win chance.
    potd_swap_note = ""
    prev_potd = None if locked else next((h for h in potd_hist if h["date"] == t_iso), None)
    wl = bool(prev_potd) and prev_potd.get("kind") == "alt"     # alt rungs differ only by line
    if prev_potd and (not pick or same_bet_key(pick, wl) != same_bet_key(prev_potd, wl)):
        cur = current_legs(prev_potd, [c for c in all_cands + alt_cands if bet_key(c) not in lad_keys and (c.get("kind") == "alt") == wl], with_line=wl)
        if cur and not (pick and pick["p_win"] >= cur[0]["p_win"] + POTD_SWAP_MARGIN):
            log(f"potd: keeping {cur[0]['label']}" + (f" (the new best, {pick['label']}, isn't clearly better)" if pick else ""))
            pick = cur[0]
        elif cur:
            log(f"potd: swapping {prev_potd['label']} for {pick['label']} ({pick['p_win']:g}% vs {cur[0]['p_win']:g}%)")
            potd_swap_note = f"Replaced the earlier pick ({prev_potd['label']}) because this one has a clearly higher win chance"
        else:
            log(f"potd: re-picking: {prev_potd['label']} is no longer playable (player out, line moved or price gone bad)")
            if pick:
                potd_swap_note = f"Replaced the earlier pick ({prev_potd['label']}), which is no longer playable"
    if pick:
        pick = dict(pick)
        new_alts = [c for c in new_alts if bet_key(c) != bet_key(pick)]
        imp = implied(pick["price"]) * 100
        if pick.get("learned") and pick.get("p_fair") is not None:
            how = (f"Confidence {pick['p_win']:g}%: the market's fair chance is {pick['p_fair']:g}% (every book's price, cut removed, "
                   f"sharper books counted more)" + (f", {pick['p_adj']:+g} points from what {BRAIN['n']:,} graded bets have taught it" if pick.get("p_adj") else "")
                   + f". At {fmt_px(pick['price'])} that's {pick['ev']:+g}% expected value")
        elif pick.get("learned"):
            how = (f"Confidence {pick['p_win']:g}%: how often bets like this have really won, learned from {BRAIN['n']:,} graded bets "
                   f"and re-learned after every game (the price {fmt_px(pick['price'])} implies {imp:.0f}%"
                   + (f"; our projection alone said {pick['p_model']:g}%" if pick.get("p_model") is not None else "") + ")")
        else:
            T = PICK_TRUST
            how = f"Win chance {pick['p_win']:g}% vs {imp:.0f}% implied by {fmt_px(pick['price'])} (past picks went {T['w']}-{T['n'] - T['w']})"
        where = (f"Best price: {BOOK_NAMES.get(pick['book'], pick['book'])} {fmt_px(pick['price'])} (DraftKings {fmt_px(pick['dk_price'])})"
                 if pick.get("book") and pick.get("dk_price") is not None else None)
        pick["reasons"] = pick["reasons"][:1] + [how] + ([where] if where else []) + [
            "Highest win chance on today's board among bets that aren't losing bets at their best price" if pick["ev"] >= 0
            else "No bet on today's board has value at its best price, so this is the highest win chance anyway"] + pick["reasons"][1:]
        if potd_swap_note:
            pick["reasons"] = pick["reasons"] + [potd_swap_note]
    ev_ok = lambda c: c.get("ev", -1) > 0
    top = max([c["p_win"] for c in all_cands + alt_cands], default=None)
    board = {"date": t_iso, "qualified": len(pool), "positive": sum(1 for c in pool if ev_ok(c)),
             "top_win": top, "trust": {k: PICK_TRUST[k] for k in ("s", "n", "w", "raw")}, "brain": brain_info,
             "note": None if pool else "Nothing on today's board passed the filters, so no pick today."}
    log(f"board: {len(all_cands)} main/game bets + {len(alt_cands)} alt lines; {len(pool)} pickable; "
        f"potd {pick['label'] + ' ' + str(pick['p_win']) + '%' if pick else 'none'}")
    if not locked:
        potd_alts = new_alts
        potd_hist = [h for h in potd_hist if h["date"] != t_iso]
        if pick:
            pick.setdefault("date", t_iso)
            pick["picked_at"] = now.strftime("%Y-%m-%d %I:%M %p ET")
            potd_hist.insert(0, carry_open(pick, todays))
    # 3c. Ladder challenge (main board, never the Pick of the Day's play; picks the highest learned win chance at -200 to +120)
    potd_today = next((h for h in potd_hist if h["date"] == t_iso), None)
    potd_keys = {bet_key(potd_today)} - {None}
    ladder = run_ladder(lad_state, plog, all_cands, slate, t_iso, now, avoid=potd_keys | alt_keys,
                        avoid_games={potd_today["eid"]} if potd_today and potd_today.get("eid") else set())
    track_clv(potd_hist[:5] + [x for s in ladder["steps"][:5] for x in (s.get("legs") or [s])], games, props, slate, now)
    streaks = streaks_and_badges(potd_hist, ladder, (prev.get("streaks") or {}).get("badges"))

    alt_log = track_alt_ladders(alt_ladders, alt_date, slate, plog, now, cal)
    try:                                                     # Hot & Cold: free, never allowed to break the run
        hotcold = build_hot_cold(idx, slate, props, t_iso, now)
        hotcold["tracked"] = track_streaks(hotcold, slate, plog, now)
        log(f"hot & cold: {len(hotcold['players'])} players, {len(hotcold['streaks'])} streaks featured")
    except Exception as e:
        log(f"hot & cold failed: {e}")
        hotcold = prev.get("hotcold") or {}
    try:                                                     # Best Bets: market edges, free, never allowed to break the run
        snapshot_books(props, slate)
        potd_x = next((h for h in potd_hist if h["date"] == t_iso), None)
        step_x = next((x for x in ladder.get("steps", []) if x["date"] == t_iso), None)
        mine = [x for x in ([potd_x] if potd_x else []) + ((step_x.get("legs") or [step_x]) if step_x else [])
                + ((alt_step.get("legs") or [alt_step]) if alt_step else []) if x.get("player")]
        best_bets = build_best_bets(props, alt_ladders if alt_date == t_iso else [], slate, idx, injuries, t_iso, hotcold,
                                    taken=[(x["player"], x["stat"], x["side"]) for x in mine])
        best_bets["tracked"] = track_best_bets(best_bets, props, slate, plog)
        best_bets["books"] = book_info
        log(f"best bets: {best_bets['found']} with an edge ({best_bets['kinds']}); showing {len(best_bets['bets'])}")
        news_alerts(best_bets, t_iso)
    except Exception as e:
        log(f"best bets failed: {e}")
        best_bets = prev.get("best_bets") or {}
    try:                                                     # Parlays: legs from real edges, free, never allowed to break the run
        pool, pcorr = leg_pool(props, alt_ladders if alt_date == t_iso else [], slate, idx, injuries, t_iso)
        sugg = suggest_parlays(pool, pcorr)
        parlays = {"date": t_iso, "legs": pool, "corr": pcorr, "suggested": sugg, "tracked": track_parlays(sugg, props, slate, plog, t_iso)}
        log(f"parlays: {len(pool)} legs ({sum(1 for l in pool if l['ev'] > 0)} with an edge); suggested: " + ", ".join(f"{x['type']} {fmt_px(x['price'])}" for x in sugg))
    except Exception as e:
        log(f"parlays failed: {e}")
        parlays = prev.get("parlays") or {}
    try:                                                     # First Basket: free (ESPN play-by-play), never allowed to break the run
        first_basket = build_first_basket(plog, idx, slate, injuries, now)
    except Exception as e:
        log(f"first basket failed: {e}")
        first_basket = prev.get("first_basket") or {}
    opp_of = lambda x: (x.get("away") if x.get("team") == x.get("home") else x.get("home")) if x.get("team") else None
    h2h_for = []
    potd_t = next((h for h in potd_hist if h["date"] == t_iso), None)
    step_t = next((x for x in ladder.get("steps", []) if x["date"] == t_iso), None)
    for x in ([potd_t] if potd_t else []) + ((step_t.get("legs") or [step_t]) if step_t else []):
        if x.get("player"):
            h2h_for.append((x["player"], opp_of(x)))
    for a in alt_ladders:
        tm, gm = a.get("team"), (a.get("game") or "").split("@")
        if len(gm) == 2:
            h2h_for.append((a["player"], gm[1] if tm == gm[0] else gm[0]))
    try:
        h2h = build_h2h(h2h_for, now.date())
    except Exception as e:                                   # never let a free extra break the run
        log(f"head-to-head failed: {e}")
        h2h = {}
    log("potd: " + (potd_hist[0]["label"] + f" ({potd_hist[0]['type']})" if potd_hist and potd_hist[0]["date"] == t_iso else "none today"))

    # 4. fading learning rate
    gl = state["residuals"]["games_learned"]
    state["residuals"]["alpha"] = rnd(0.12 + 0.33 * math.exp(-gl / 60), 3)

    # 5. history snapshot (same shape the page writes)
    stamp = now.strftime("%Y-%m-%dT%H:%M")
    top = sorted([p for p in props if abs(p["edge"]) >= 0.5], key=lambda p: -abs(p["edge"]))[:30]
    state["prediction_history"].append({
        "timestamp": stamp,
        "games": [{"id": g["id"], "matchup": f'{g["away"]} @ {g["home"]}', "model_spread": g["model"]["spread"],
                   "model_total": g["model"]["total"], "dk_spread": g["dk"]["spread"], "dk_total": g["dk"]["total"]}
                  for g in games if g["status"] != "Final"],
        "props": [{"player": p["player"], "stat": p["stat"], "model": p["model"], "dk": p["dk"], "edge": p["edge"]}
                  for p in top]})
    state["prediction_history"] = state["prediction_history"][-60:]

    # prune stale pending
    cutoff = (today - timedelta(days=10)).isoformat()
    for eid in [e for e, v in pending["games"].items() if v["date"] < cutoff]:
        pending["games"].pop(eid, None)
        pending["props"].pop(eid, None)

    note = ("Model data updates automatically each day." if ODDS_KEY else
            "Player props are off until an ODDS_API_KEY is added; game lines come from ESPN.")
    data = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "season": SEASON,
            "games": games, "props": props, "teams": TEAM_NAMES, "injuries": injuries, "injuries_updated": now.strftime("%m/%d %I:%M %p ET"),
            "residuals": state["residuals"],
            "model_notes": ["Base: projected minutes x recent per-minute rates (last 10 games, decay-weighted)",
                            "Adjustments: props scaled to the opponent's defense in that stat against the player's position (G/F/C, capped +/-10%) and the expected game pace (+/-5%), after removing the effect of defenses already faced; teammate injury boost hands an OUT player's minutes and usage to healthy teammates (capped +20%); small game-script and rest nudges (blowout risk past an 8-pt spread, back-to-backs, extra rest; capped +/-5% combined); home court for games; injured players skipped",
                            f"Residual layer: alpha fades from 0.45 toward 0.12 as games are learned (now {state['residuals']['alpha']})",
                            "Benchmark: DraftKings via The Odds API (games and props), ESPN as backup",
                            "Bets are scored at 1 unit risked at the posted DraftKings price (another book's price when DraftKings has none; a bet with no price anywhere isn't counted. Bets before Nov 5 used -110 when no price was posted). Calibration grades every model lean; a market with 150+ graded leans and an ROI of -8% or worse is flagged. Pick of the Day and the ladder learn from their own graded picks instead (pick trust: how much of the model's edge to believe, re-learned after every pick). Spreads, totals and moneylines are left out of picks while the model misses actual results by more than DraftKings does (last 40 games, 10+ needed)",
                            "Honest win chances: every win chance shown for a Pick of the Day or ladder pick is calibrated against how the model's past leans actually did, so a pick the raw model rates 80% shows what picks like it have really hit. The map updates after every run"],
            "prediction_history": state["prediction_history"], "notes": note,
            "settled_bets": state["settled_bets"], "record": state["record"],
            "accuracy": state["accuracy"], "standings": standings,
            "potd_history": potd_hist[:400], "potd_alts": potd_alts, "board": board, "h2h": h2h, "hotcold": hotcold, "first_basket": first_basket, "best_bets": best_bets, "parlays": parlays,
            "ladder": {**{k: v for k, v in ladder.items() if k != "steps"}, "steps": ladder["steps"][:120]},
            "alt_ladder": {**{k: v for k, v in alt_lad.items() if k != "steps"}, "steps": alt_lad["steps"][:120]},
            "alt_ladders": alt_ladders, "alt_date": alt_date,
            "streaks": streaks,
            "calibration": {**cal, "paused": paused, "pause_rule": {"min_bets": PAUSE_MIN_BETS, "roi": PAUSE_ROI},
                            "alt_map": [[rnd(x * 100, 1), rnd(y * 100, 1)] for x, y in ALT_CAL_MAP], "alt_n": ALT_CAL_N},
            "clv": {"potd": clv_summary(potd_hist), "ladder": clv_summary(ladder["steps"]),
                    "all": clv_summary(potd_hist + ladder["steps"])},
            "credits": {"limit": DAILY_CREDIT_LIMIT, "used_today": CREDITS.state["used_today"], "remaining": CREDITS.state.get("remaining"),
                        "allowed_now": CREDITS.allowance(), "skipped": CREDITS.skipped, "slot": slot,
                        "calls": CREDITS.state["calls"][-20:], "history": CREDITS.state.get("history", [])[:14],
                        "days_to_reset": CREDITS.days_to_reset(), "month_used": CREDITS.month_used(),
                        "month_limit": MONTHLY_CREDIT_LIMIT},
            "futures": {"title": futures, "book": futures[0].get("book", ""), "updated": now.strftime("%m/%d %I:%M %p ET")} if isinstance(futures, list) else futures}

    # validate before replacing anything
    json.dumps(data)
    assert isinstance(data["games"], list) and isinstance(data["props"], list)
    save(LOG_PATH, plog)
    save(PENDING_PATH, pending)
    save(CALIB_PATH, cal, indent=1)
    CREDITS.save()
    ladder["steps"] = ladder["steps"][:1000]
    save(LADDER_PATH, ladder, indent=1)
    alt_lad["steps"] = alt_lad["steps"][:1000]
    save(ALT_LADDER_PATH, alt_lad, indent=1)
    open_bets = pending_model_bets(props, games)
    open_games = {(r["date"], f'{r["away"]} @ {r["home"]}') for r in games if r.get("status") == "Upcoming"}
    records = update_ledger(state.get("new_bets", []) + state["settled_bets"], potd_hist, ladder, now, open_bets, open_games, alt_log, alt_lad)
    data["records"] = records
    save(POTD_LOG, {"note": "Every Pick of the Day with its reasons and result. Never trimmed.", "picks": potd_hist}, indent=1)
    save(OUT, data, indent=1)
    try:
        send_alerts(slot, potd_hist, ladder, streaks, slate, t_iso, now)
    except Exception as e:                       # alerts must never break the update
        log(f"alerts failed: {e}")
    save(ROOT / "player_games.json", build_game_logs(idx, slate, now.strftime("%m/%d %I:%M %p ET")))
    log(f"wrote {len(games)} games, {len(props)} props, {len(injuries)} injuries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
