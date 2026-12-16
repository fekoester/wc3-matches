#!/usr/bin/env python3
"""Hero figures (season 21 on, the only seasons where the bulk data lists heroes): first-hero choice per race,
how well each opener wins per matchup, and how the opening meta changed."""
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
    df = c.sql(f"""select race, hero1, count(*) n, {ADJ} adj from duel where {WHERE} and race <> opp_race
                   group by all""").df()
    tot = df.groupby("race").n.sum()
    df["share"] = df.n / df.race.map(tot)
    fig, axes = plt.subplots(1, 4, figsize=(17, 6.5), sharex=False)
    out = {}
    for ax, r in zip(axes, RACES):
        d = df[(df.race == r) & (df.share >= 0.01)].sort_values("share")
        y = np.arange(len(d))
        ax.barh(y, d.share, color=RACE_COLOR[r], alpha=0.85)
        for yi, (s, a, n) in enumerate(zip(d.share, d.adj, d.n)):
            sig = abs(a - 0.5) > ci(n)
            ax.text(s + 0.01, yi, f"{s:.0%}   wins {a:.1%}", va="center", fontsize=9,
                    color=("#1a7f37" if a > 0.5 else "#b42318") if sig else "#777777",
                    fontweight="bold" if sig else "normal")
        ax.set_yticks(y, [hn(h) for h in d.hero1])
        ax.set_xlim(0, max(d.share) * 1.9)
        ax.set_xticks([t for t in (0, 0.2, 0.4, 0.6, 0.8) if t <= max(d.share) * 1.05])
        ax.set_title(RACE_LABEL[r], color=RACE_COLOR[r])
        pct_axis(ax, "x")
        ax.grid(axis="y", visible=False)
        out[r] = {hn(h): {"share": round(s, 4), "winrate": round(a, 4)} for h, s, a in zip(d.hero1, d.share, d.adj)}
    OUT["openers"] = out
    titled(fig, "Which hero do players open with, and does it work?",
           "Bars: how often each hero is the first hero (season 21 on). Text: rating-corrected win rate with that "
           "opener against other races. Green/red = clearly above/below 50%; grey = could be chance.")
    save(fig, "10_hero_openers")


def opener_vs_race(c):
    df = c.sql(f"""select race, hero1, opp_race, count(*) n, {ADJ} adj from duel where {WHERE}
                   and race <> opp_race group by all""").df()
    tot = df.groupby(["race", "hero1"]).n.sum().reset_index()
    tot = tot.merge(tot.groupby("race").n.sum().rename("rt"), on="race")
    keep = tot[tot.n / tot.rt >= 0.03][["race", "hero1"]]
    df = df.merge(keep)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.8))
    for ax, r in zip(axes, RACES):
        d = df[df.race == r]
        opps = [o for o in RACES if o != r]
        heroes = d.groupby("hero1").n.sum().sort_values(ascending=False).index
        grid = d.pivot(index="hero1", columns="opp_race", values="adj").reindex(index=heroes, columns=opps)
        ng = d.pivot(index="hero1", columns="opp_race", values="n").reindex(index=heroes, columns=opps)
        lim = 0.08
        ax.imshow(grid.to_numpy(float), cmap="RdBu", vmin=0.5 - lim, vmax=0.5 + lim, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v, n = grid.iloc[i, j], ng.iloc[i, j]
                if pd.isna(v):
                    continue
                sig = abs(v - 0.5) > ci(n)
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10,
                        color=("white" if abs(v - 0.5) > lim * 0.6 else "#222222") if sig else "#9a9a9a",
                        fontweight="bold" if sig else "normal")
        ax.set_xticks(range(3), [f"vs {RACE_LABEL[o]}" for o in opps], fontsize=9.5)
        ax.set_yticks(range(len(heroes)), [hn(h) for h in heroes])
        ax.xaxis.tick_top()
        ax.grid(False)
        ax.set_title(RACE_LABEL[r], color=RACE_COLOR[r], pad=28)
    titled(fig, "Best opening hero against each race",
           "Rating-corrected win rate of each first hero against each enemy race (season 21 on, openers used in at "
           "least 3% of games). Blue = good choice, red = poor choice, grey = could be chance.")
    save(fig, "11_hero_opener_vs_race")


def meta_over_time(c):
    df = c.sql(f"""select season, race, hero1, count(*) n from duel where {WHERE} group by all""").df()
    df["share"] = df.n / df.groupby(["season", "race"]).n.transform("sum")
    fig, axes = plt.subplots(1, 4, figsize=(17, 6.4), sharey=True)
    seasons = sorted(df.season.unique())
    for ax, r in zip(axes, RACES):
        d = df[df.race == r]
        top = d.groupby("hero1").n.sum().sort_values(ascending=False).index[:5]
        cmap = plt.get_cmap("tab10")
        for k, h in enumerate(top):
            s = d[d.hero1 == h].set_index("season").share.reindex(seasons)
            ax.plot(seasons, s, "-o", lw=2.2, color=cmap(k), label=hn(h))
        ax.set_title(RACE_LABEL[r], color=RACE_COLOR[r])
        ax.set_xticks(seasons, [f"S{s}" for s in seasons])
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        pct_axis(ax)
    axes[0].set_ylabel("share of games as first hero")
    titled(fig, "The opening-hero meta, season by season",
           "Share of games in which each hero was picked first (top 5 per race).")
    save(fig, "12_hero_meta_over_time")


def main():
    style()
    c = connect()
    if c.sql(f"select count(*) from duel where {WHERE}").fetchone()[0] == 0:
        print("no hero data (needs seasons 21+)")
        return
    openers(c)
    opener_vs_race(c)
    meta_over_time(c)
    save_result("heroes", OUT)


if __name__ == "__main__":
    main()
