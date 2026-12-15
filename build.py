#!/usr/bin/env python3
"""Flatten the downloaded raw pages into two Parquet tables.

    data/matches.parquet  one row per match (deduplicated by match id)
    data/players.parquet  one row per player per match (heroes, MMR before/after, won, ...)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes")
    args = ap.parse_args()
    modes = args.modes.split(",") if args.modes else ["*"]
    paths = sorted(p for gm in modes for p in glob.glob(os.path.join(DATA, "raw", f"gm{gm}", "s*", "*.json.gz")))
    matches, players = [], []
    for m, ps in rows(paths):
        matches.append(m)
        players.extend(ps)
    if not matches:
        raise SystemExit("no downloaded pages found; run download.py fetch first")
    dm, dp = pd.DataFrame(matches), pd.DataFrame(players)
    for c in ("start_time", "end_time"):
        dm[c] = pd.to_datetime(dm[c], utc=True, format="ISO8601")
    dm.to_parquet(os.path.join(DATA, "matches.parquet"), index=False)
    dp.to_parquet(os.path.join(DATA, "players.parquet"), index=False)
    print(f"{len(paths)} pages -> {len(dm)} matches, {len(dp)} player rows")
    print(dm.groupby(["game_mode", "season"]).size().to_string())


if __name__ == "__main__":
    main()
