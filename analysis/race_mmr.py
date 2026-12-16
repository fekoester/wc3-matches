#!/usr/bin/env python3
"""Balance as rating level: is one race's MMR higher than another's?

Rating-corrected win rates drift back to 50% because the ratings absorb an imbalance. This step looks at
the ratings themselves, in two ways:
- cross-section: the average end-of-season MMR per race, over all player-race-seasons with 20+ games.
  This assumes every race draws equally skilled players, which is not true.
- same player: players who played two or more races (20+ games each) in the same season. Their MMR on
  each race is compared, with a term for their main race (most games), so who picks which race drops out.
W3Champions keeps a separate MMR per race, which is what makes the second comparison possible.
Numbers only: results/race_mmr.json.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import connect, expected, params, save_result  # noqa: E402

RACES = ["Human", "Orc", "NightElf", "Undead"]
MIN_GAMES = 20
PERIODS = {"seasons 0-10": (0, 10), "seasons 11-20": (11, 20), "seasons 21-25": (21, 25)}


def load(c):
    return c.sql(f"""
      select pid, race, season, count(*) n, arg_max(mmr_after, start_time) mmr
      from duel where not coalesce(picked_random, false) and mmr_after is not null
      group by all having count(*) >= {MIN_GAMES}""").df()


def same_player(q):
    """Race effect on MMR within player-season, with a main-race term; effects centred on 0."""
    q = q[q.groupby(["pid", "season"]).race.transform("size") >= 2].copy()
    key = [q.pid, q.season]
    q["main"] = (q.n == q.groupby(key).n.transform("max")).astype(float)
    X = pd.get_dummies(q.race)[RACES].astype(float)
    X["main"] = q.main
    Xd = X - X.groupby(key).transform("mean")
    yd = q.mmr - q.mmr.groupby(key).transform("mean")
    cols = RACES[1:] + ["main"]
    b, *_ = np.linalg.lstsq(Xd[cols].values, yd.values, rcond=None)
    eff = np.r_[0.0, b[:3]]
    eff -= eff.mean()
    return {"player_seasons": int(q.groupby(key).ngroups), "main_race_bonus": round(float(b[3]), 1),
            "race_mmr": {r: round(float(e), 1) for r, e in zip(RACES, eff)}}


def main():
    c = connect()
    k = params()["k"]
    q = load(c)
    cross = q.groupby("race").mmr.mean()
    cross = (cross - cross.mean()).round(1)
    top = q.mmr >= q.groupby("season").mmr.transform(lambda s: s.quantile(0.98))
    out = {
        "min_games": MIN_GAMES,
        "cross_section_vs_average": cross.to_dict(),
        "share_all": (q.race.value_counts(normalize=True).round(3)).to_dict(),
        "share_top2pct": (q[top].race.value_counts(normalize=True).round(3)).to_dict(),
        "same_player_all": same_player(q),
        "same_player_by_period": {p: same_player(q[q.season.between(lo, hi)])
                                  for p, (lo, hi) in PERIODS.items()},
    }
    # what an MMR difference is worth as a win chance, for reading the numbers
    out["win_chance_for_20_mmr"] = round(float(expected(20.0, k)), 3)
    save_result("race_mmr", out)
    print("cross-section (vs average):", out["cross_section_vs_average"])
    print("same player, all seasons:", out["same_player_all"])
    for p, v in out["same_player_by_period"].items():
        print(f"  {p}:", v)
    print("top 2% share:", out["share_top2pct"], " all:", out["share_all"])


if __name__ == "__main__":
    main()
