#!/usr/bin/env python3
"""Figure 08: opening heroes (season 21 on, the only seasons where the bulk data lists heroes): how often each first
hero is picked and how well it wins, overall and per enemy race. Also the opening meta per season (numbers only)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RACE_COLOR, RACE_LABEL, RACES, ci, connect, fifty, human_int, pct_axis, plt,  # noqa: E402
                    save, save_result, style, titled)

ADJ = "0.5 + avg(won::int - exp)"
HERO_NAME = {
    "archmage": "Archmage", "mountainking": "Mountain King", "paladin": "Paladin", "sorceror": "Blood Mage",
    "blademaster": "Blademaster", "farseer": "Far Seer", "taurenchieftain": "Tauren Chieftain",
    "shadowhunter": "Shadow Hunter", "demonhunter": "Demon Hunter", "keeperofthegrove": "Keeper of the Grove",
    "priestessofthemoon": "Priestess of the Moon", "warden": "Warden", "deathknight": "Death Knight",
    "lich": "Lich", "dreadlord": "Dreadlord", "cryptlord": "Crypt Lord", "pitlord": "Pit Lord",
    "beastmaster": "Beastmaster", "pandarenbrewmaster": "Brewmaster", "seawitch": "Naga Sea Witch",
    "tinker": "Tinker", "alchemist": "Alchemist", "avatarofflame": "Firelord", "bansheeranger": "Dark Ranger",
    "forsakenpaladin": "Forsaken Paladin", "darkranger": "Dark Ranger", "firelord": "Firelord",
}
OUT = {}
WHERE = "season >= 21 and hero1 is not null and hero1 <> 'unknown' and exp is not null"


def hn(h):
    return HERO_NAME.get(h, h.title())


def openers(c):
    """Figure 08: per race, every first hero used in 2%+ of games: how often it is picked, and its rating-corrected
    win rate overall and against each enemy race."""
    df = c.sql(f"""select race, hero1, opp_race, count(*) n, {ADJ} adj from duel where {WHERE}
                   and race <> opp_race group by all""").df()
    tot = df.groupby(["race", "hero1"]).apply(
        lambda g: pd.Series({"n": g.n.sum(), "adj": np.average(g.adj, weights=g.n)}), include_groups=False).reset_index()
    tot["share"] = tot.n / tot.race.map(tot.groupby("race").n.sum())
    fig, axes = plt.subplots(1, 4, figsize=(18, 6.4))
    out = {}
    lim = 0.08
    for ax, r in zip(axes, RACES):
        t = tot[(tot.race == r) & (tot.share >= 0.02)].sort_values("share", ascending=False)
        opps = [o for o in RACES if o != r]
        d = df[df.race == r]
        g = d.pivot(index="hero1", columns="opp_race", values="adj").reindex(index=t.hero1, columns=opps)
        ng = d.pivot(index="hero1", columns="opp_race", values="n").reindex(index=t.hero1, columns=opps)
        grid = np.column_stack([t.adj.to_numpy(), g.to_numpy(float)])
        ngrid = np.column_stack([t.n.to_numpy(), ng.to_numpy(float)])
        ax.imshow(grid, cmap="RdBu", vmin=0.5 - lim, vmax=0.5 + lim, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v, n = grid[i, j], ngrid[i, j]
                if np.isnan(v):
                    continue
                sig = abs(v - 0.5) > ci(n)
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10.5 if j == 0 else 10,
                        color=("white" if abs(v - 0.5) > lim * 0.6 else "#222222") if sig else "#9a9a9a",
                        fontweight="bold" if sig else "normal")
        ax.axvline(0.5, color="white", lw=4)
        ax.set_xticks(range(4), ["all\ngames"] + [f"vs\n{RACE_LABEL[o]}" for o in opps], fontsize=9.5)
        ax.set_yticks(range(len(t)), [f"{hn(h)}  {s:.0%}" for h, s in zip(t.hero1, t.share)])
        ax.xaxis.tick_top()
        ax.grid(False)
        ax.set_title(RACE_LABEL[r], color=RACE_COLOR[r], pad=36)
        out[r] = {hn(h): {"share": round(s, 4), "winrate": round(a, 4)} for h, s, a in zip(t.hero1, t.share, t.adj)}
    OUT["openers"] = out
    titled(fig, "Which first hero works best?",
           "Season 21 on (older games don't list heroes). Number after each hero: how often players open with it. "
           "Cells: win rate with that opener, corrected for the rating gap, overall and against each enemy race. "
           "Blue = good choice, red = poor choice, grey = could be chance.")
    save(fig, "08_heroes")


def meta_over_time(c):
    """Numbers only: share of each first hero per season (the meta barely moved, so no figure)."""
    df = c.sql(f"""select season, race, hero1, count(*) n from duel where {WHERE} group by all""").df()
    df["share"] = df.n / df.groupby(["season", "race"]).n.transform("sum")
    OUT["meta_by_season"] = {r: {hn(h): {f"S{s}": round(v, 4) for s, v in zip(g.season, g.share)}
                                 for h, g in df[df.race == r].groupby("hero1") if g.n.sum() >= 5000}
                             for r in RACES}


def main():
    style()
    c = connect()
    if c.sql(f"select count(*) from duel where {WHERE}").fetchone()[0] == 0:
        print("no hero data (needs seasons 21+)")
        return
    openers(c)
    meta_over_time(c)
    save_result("heroes", OUT)


if __name__ == "__main__":
    main()
