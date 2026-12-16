#!/usr/bin/env python3
"""Build data/duel.duckdb: one row per player per 1v1 match, plus the fitted MMR -> win chance curve.

Run build.py first. Then: .venv/bin/python analysis/prepare.py
"""
import os
import re
import sys
import time

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import mem_limit_gb, DATA, DB, MIN_DURATION, REGION, save_result  # noqa: E402

# Seasons 0-11 (2020 to mid-2022) have no map name, only the map file code ("lastrefuge", "AutumnLeavesv2-0",
# "_1v1_echoisles_anon"). Translate the codes into the names the newer seasons use.
OLD_MAPS = {"lastrefuge": "Last Refuge", "concealedhill": "Concealed Hill", "northernisles": "Northern Isles",
            "echoisles": "Echo Isles", "amazonia": "Amazonia", "tidehunters": "Tidehunters",
            "terenasstand": "Terenas Stand", "turtlerock": "Turtle Rock", "twistedmeadows": "Twisted Meadows",
            "autumnleaves": "Autumn Leaves", "shallowgrave": "Shallow Grave", "ruinsofazshara": "Ruins of Azshara",
            "shatteredexile": "Shattered Exile", "springtime": "Springtime", "rustycreek": "Rusty Creek"}


def old_map_name(code):
    s = re.sub(r"[._]anon$", "", re.sub(r"^_1v1_", "", code.lower()))
    v2 = re.search(r"v2([-_]|$)", s) is not None
    s = re.sub(r"\d+$", "", re.sub(r"v\d+([-_]\d+)?$", "", s))
    lv = s.endswith("lv") and s[:-2] in OLD_MAPS
    s = s[:-2] if lv else s
    return OLD_MAPS.get(s, code) + (" LV" if lv else "") + (" v2" if v2 else "")


def main():
    t0 = time.time()
    tmp = DB + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    c = duckdb.connect(tmp)
    c.sql("SET threads TO 10")
    c.sql("SET TimeZone = 'UTC'")
    c.sql(f"SET memory_limit = '{mem_limit_gb()}GB'")
    codes = [r[0] for r in c.sql(f"select distinct map from read_parquet('{DATA}/tables/matches/gm1_*.parquet') "
                                  "where map_name is null and map is not null").fetchall()]
    c.register("map_fix", pd.DataFrame({"code": codes, "name": [old_map_name(x) for x in codes]}, dtype=str))
    c.sql(f"""create view m as select r.* replace (coalesce(r.map_name, f.name) as map_name)
              from read_parquet('{DATA}/tables/matches/gm1_*.parquet') r left join map_fix f on f.code = r.map""")
    c.sql(f"create view p as select * from read_parquet('{DATA}/tables/players/gm1_*.parquet')")
    reg = pd.DataFrame({"cc": list(REGION), "region": list(REGION.values())})
    c.register("reg_df", reg)
    c.sql("create table reg as select * from reg_df")
    c.sql("""
        create temp table ploc as
        select battle_tag, mode(location) as loc from p where location is not null group by 1
    """)
    # the API only gives the country from season 22 on; older games get the player's (most common) later country
    c.sql("""
        create temp table pp as
        select p.* exclude (location), coalesce(p.location, ploc.loc) as location,
               case when race = 'Random' then random_race else race end as played,
               race = 'Random' as picked_random,
               case when coalesce(p.location, ploc.loc) is null then 'Unknown' else coalesce(reg.region, 'Other') end
                   as region
        from p left join ploc using (battle_tag) left join reg on reg.cc = coalesce(p.location, ploc.loc)
    """)
    # compact integer ids for players and matches (strings would need ~40 GB in pandas for the full data)
    c.sql("create table players as select battle_tag as player, (row_number() over (order by battle_tag) - 1)::integer pid "
          "from (select distinct battle_tag from pp)")
    c.sql("create temp table mids as select match_id, (row_number() over (order by start_time, match_id) - 1)::integer mid from m")
    c.sql(f"""
        create table duel as
        select mids.mid, pa.pid, pb.pid as opp_pid, m.match_id, m.season, m.start_time, m.end_time, m.duration_s, m.map_name, m.server,
               a.team, a.battle_tag as player, a.played as race, a.picked_random, a.old_mmr as mmr,
               a.current_mmr as mmr_after, a.mmr_gain, a.old_rank_deviation as rd, a.won, a.avg_ping as ping,
               a.location, a.region, a.league_id, a.n_heroes, a.hero1, a.hero1_level, a.hero2, a.hero2_level,
               a.hero3, a.hero3_level,
               b.battle_tag as opp, b.played as opp_race, b.picked_random as opp_random, b.old_mmr as opp_mmr,
               b.avg_ping as opp_ping, b.region as opp_region, b.hero1 as opp_hero1
        from m
        join pp a on a.match_id = m.match_id
        join pp b on b.match_id = m.match_id and b.team <> a.team
        join mids on mids.match_id = m.match_id
        join players pa on pa.player = a.battle_tag
        join players pb on pb.player = b.battle_tag
        where m.n_players = 2 and m.n_teams = 2 and m.duration_s >= {MIN_DURATION}
          -- season 0 has ~115k broken records (same player on both sides, nobody won): keep real games only
          and a.battle_tag <> b.battle_tag and a.won <> b.won
          and a.played in ('Human','Orc','NightElf','Undead') and b.played in ('Human','Orc','NightElf','Undead')
        order by mids.mid
    """)
    n = c.sql("select count(*) from duel").fetchone()[0]
    dropped = c.sql(f"select count(*) from m where n_players = 2 and duration_s < {MIN_DURATION}").fetchone()[0]
    print(f"duel table: {n} rows ({n // 2} matches); {dropped} matches under {MIN_DURATION}s left out")

    # Fit the expected win chance from the MMR gap: P(win) = 1 / (1 + exp(-k * (mmr - opp_mmr)))
    b = c.sql("""select round(mmr - opp_mmr, -1) d, count(*) n, sum(won::int) w from duel
                 where mmr is not null and opp_mmr is not null group by 1""").df()
    d, nn, w = b.d.to_numpy(float), b.n.to_numpy(float), b.w.to_numpy(float)

    def nll(k):
        p = np.clip(1 / (1 + np.exp(-k * d)), 1e-9, 1 - 1e-9)
        return -(w * np.log(p) + (nn - w) * np.log(1 - p)).sum()

    k = minimize_scalar(nll, bounds=(1e-5, 0.05), method="bounded").x
    c.sql(f"alter table duel add column exp double")
    c.sql(f"update duel set exp = 1 / (1 + exp(-{k} * (mmr - opp_mmr))) where mmr is not null and opp_mmr is not null")
    c.close()
    os.replace(tmp, DB)
    elo_scale = np.log(10) / k
    save_result("params", {"k": k, "elo_equivalent_scale": elo_scale, "duel_rows": n, "matches": n // 2,
                           "short_matches_dropped": dropped, "min_duration_s": MIN_DURATION})
    print(f"k = {k:.6f} (100 MMR ahead -> {1 / (1 + np.exp(-100 * k)):.1%} expected win; "
          f"like Elo with scale {elo_scale:.0f}); took {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
