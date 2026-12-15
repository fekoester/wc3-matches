#!/usr/bin/env python3
"""Flatten the downloaded raw pages into two Parquet tables.

    data/tables/matches/gm{mode}_s{season}.parquet  one row per match (deduplicated by match id)
    data/tables/players/gm{mode}_s{season}.parquet  one row per player per match (heroes, MMR before/after, won, ...)

Usage: python3 build.py [--modes 1,4]
"""
import argparse
import glob
import gzip
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RACES = {0: "Random", 1: "Human", 2: "Orc", 4: "NightElf", 8: "Undead", 16: "Total"}

STR, INT, FLT, BOOL = "string", "Int64", "float64", "boolean"
MATCH_TYPES = {"match_id": STR, "game_mode": INT, "season": INT, "gateway": INT, "map": STR, "map_name": STR,
               "map_id": INT, "duration_s": INT, "n_teams": INT, "n_players": INT, "winner_team": INT,
               "server": STR, "server_provider": STR, "flo_match_id": INT}
PLAYER_TYPES = {"match_id": STR, "team": INT, "slot": INT, "battle_tag": STR, "race": STR, "random_race": STR,
                "old_mmr": FLT, "current_mmr": FLT, "mmr_gain": FLT, "old_mmr_quantile": FLT,
                "old_rank_deviation": FLT, "won": BOOL, "location": STR, "country_code": STR, "at_team_id": STR,
                "avg_ping": FLT, "rank": INT, "rank_points": FLT, "league_id": INT, "league_order": INT,
                "division": INT, "n_heroes": INT, "hero1": STR, "hero1_level": INT, "hero2": STR,
                "hero2_level": INT, "hero3": STR, "hero3_level": INT}


def race(x):
    return RACES.get(x, str(x)) if x is not None else None


def rows(paths):
    seen = set()
    for path in paths:
        with gzip.open(path, "rt") as f:
            page = json.load(f)
        for m in page["matches"]:
            mid = m["id"]
            if mid in seen:
                continue
            seen.add(mid)
            si = m.get("serverInfo") or {}
            pings = {p["battleTag"]: p.get("averagePing") for p in si.get("playerServerInfos") or []}
            winner = next((i for i, t in enumerate(m["teams"]) if t.get("won")), None)
            match = {
                "match_id": mid, "game_mode": m["gameMode"], "season": m["season"], "gateway": m.get("gateWay"),
                "map": m.get("map"), "map_name": m.get("mapName"), "map_id": m.get("mapId"),
                "start_time": m.get("startTime"), "end_time": m.get("endTime"),
                "duration_s": m.get("durationInSeconds"), "n_teams": len(m["teams"]),
                "n_players": sum(len(t["players"]) for t in m["teams"]), "winner_team": winner,
                "server": si.get("name"), "server_provider": si.get("provider"),
                "flo_match_id": m.get("floMatchId"),
            }
            players = []
            for ti, t in enumerate(m["teams"]):
                for pi, p in enumerate(t["players"]):
                    heroes = p.get("heroes") or []
                    rk = p.get("ranking") or {}
                    row = {
                        "match_id": mid, "team": ti, "slot": pi, "battle_tag": p.get("battleTag"),
                        "race": race(p.get("race")), "random_race": race(p.get("rndRace")),
                        "old_mmr": p.get("oldMmr"), "current_mmr": p.get("currentMmr"), "mmr_gain": p.get("mmrGain"),
                        "old_mmr_quantile": p.get("oldMmrQuantile"), "old_rank_deviation": p.get("oldRankDeviation"),
                        "won": p.get("won"), "location": p.get("location"), "country_code": p.get("countryCode"),
                        "at_team_id": p.get("atTeamId"), "avg_ping": pings.get(p.get("battleTag")),
                        "rank": rk.get("rank"), "rank_points": rk.get("rp"), "league_id": rk.get("leagueId"),
                        "league_order": rk.get("leagueOrder"), "division": rk.get("division"),
                        "n_heroes": len(heroes),
                    }
                    for k in range(3):  # heroes in the order they were picked
                        h = heroes[k] if k < len(heroes) else {}
                        row[f"hero{k + 1}"] = h.get("name")
                        row[f"hero{k + 1}_level"] = h.get("level")
                    players.append(row)
            yield match, players


def build_slice(slice_dir):
    """One mode/season folder of raw pages -> data/tables/{matches,players}/gm{m}_s{s}.parquet."""
    gm, s = os.path.basename(os.path.dirname(slice_dir)), os.path.basename(slice_dir)
    paths = sorted(glob.glob(os.path.join(slice_dir, "*.json.gz")))
    name = f"{gm}_{s}.parquet"
    out_m, out_p = (os.path.join(DATA, "tables", t, name) for t in ("matches", "players"))
    stamp = os.path.join(DATA, "tables", "built", f"{gm}_{s}.txt")
    if os.path.exists(stamp) and open(stamp).read() == str(len(paths)):
        return name, None  # unchanged since last build
    matches, players = [], []
    for m, ps in rows(paths):
        matches.append(m)
        players.extend(ps)
    if not matches:
        return name, 0
    dm = pd.DataFrame(matches).astype(MATCH_TYPES)
    dp = pd.DataFrame(players).astype(PLAYER_TYPES)
    for c in ("start_time", "end_time"):
        dm[c] = pd.to_datetime(dm[c], utc=True, format="ISO8601")
    for d, out in ((dm, out_m), (dp, out_p)):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        d.to_parquet(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
    os.makedirs(os.path.dirname(stamp), exist_ok=True)
    open(stamp, "w").write(str(len(paths)))
    return name, len(dm)


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    modes = args.modes.split(",") if args.modes else ["*"]
    slices = sorted(d for gm in modes for d in glob.glob(os.path.join(DATA, "raw", f"gm{gm}", "s*")))
    if not slices:
        raise SystemExit("no downloaded pages found; run download.py fetch first")
    with ProcessPoolExecutor(args.jobs) as ex:
        for name, n in ex.map(build_slice, slices):
            print(name, "unchanged" if n is None else f"{n} matches", flush=True)
    print("tables in data/tables/matches/*.parquet and data/tables/players/*.parquet")


if __name__ == "__main__":
    main()
