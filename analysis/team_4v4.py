#!/usr/bin/env python3
"""Figure 14: 4v4 (random teams of four). Race win rates per season, chosen race versus the race a Random player
rolled, how many Orcs a team has, and the first hero (season 21 on).

Reads the 4v4 tables built by `build.py --modes 4` (data/tables/*/gm4_*.parquet), not the 1v1 duel table.
Win rates are corrected for the team rating gap: expected win from the gap in team-average MMR (logistic, fitted
here), and each player gets 50% + average(actual - expected). Matchmaking makes the gaps small (median 3 MMR), so
corrected and raw win rates are almost the same.

Unlike 1v1, a 4v4 player has one MMR for all races (it carries over unchanged when they switch race). A Random
player keeps that one MMR whatever race they roll, so the race they get is a lottery: the gap between Random
players' races is a clean race effect.
"""
import os
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATA, MIN_DURATION, RACE_COLOR, RACE_LABEL, RACES, ci, fifty, human_int, pct_axis,  # noqa: E402
                    plt, save, save_result, style, titled)
from heroes import hn  # noqa: E402

MIN_HERO_GAMES = 5000
OUT = {}


def load(mode=4, out=OUT):
    """One row per player per game with the rating-corrected result (res = won - expected).
    Also used by team_2v2.py (mode 2)."""
    P = os.path.join(DATA, "tables", "players", f"gm{mode}_*.parquet")
    M = os.path.join(DATA, "tables", "matches", f"gm{mode}_*.parquet")
    c = duckdb.connect()
    c.sql("SET threads TO 4")
    c.sql("SET memory_limit = '4GB'")
    df = c.sql(f"""
      select p.match_id, m.season, p.team, p.won, p.old_mmr mmr, p.race = 'Random' rnd, p.hero1,
             case when p.race = 'Random' then p.random_race else p.race end race
      from '{P}' p join '{M}' m using (match_id)
      where m.duration_s >= {MIN_DURATION} and m.winner_team is not null""").df()
    df.loc[~df.race.isin(RACES), "race"] = None
    df = df[df.groupby("match_id").mmr.transform(lambda s: s.notna().all())]  # need every player's MMR
    tm = df.groupby(["match_id", "team"]).mmr.mean().unstack()
    gap = (tm[0] - tm[1]).dropna()
    # fit the rating curve on a random side of each game (in the raw data the winning team is listed first)
    flip = np.random.default_rng(0).random(len(gap)) < 0.5
    k = LogisticRegression(fit_intercept=False, C=1e6).fit(
        np.where(flip, -gap, gap).reshape(-1, 1), (~flip).astype(int)).coef_[0, 0]
    d = df.match_id.map(gap)
    df = df[d.notna()].copy()
    d = np.where(df.team == 0, d[d.notna()], -d[d.notna()])
    df["res"] = df.won.astype(float) - 1 / (1 + np.exp(-k * d))
    out.update(games=int(len(gap)), players=int(len(df)), k=round(float(k), 6),
               median_team_gap=round(float(gap.abs().median()), 1))
    return df, gap, k


def adj(g):
    return 0.5 + g.res.mean()


def team_counts(df, gap, k):
    """Per game and team: how many of each race; a regression gives the effect of one player of each race."""
    cnt = pd.crosstab([df.match_id, df.team], df.race).reindex(columns=RACES, fill_value=0)
    t0 = cnt.xs(0, level="team")
    t1 = cnt.xs(1, level="team").reindex(t0.index).fillna(0)
    g = gap.reindex(t0.index).values
    f = np.where(np.random.default_rng(1).random(len(g)) < 0.5, -1, 1)
    X = np.c_[g * f, (t0 - t1).values * f[:, None]]
    b = LogisticRegression(fit_intercept=False, C=1e6, max_iter=1000).fit(X, (f == 1).astype(int)).coef_[0][1:]
    b -= b.mean()
    OUT["per_player_points"] = {r: round(float(x) * 25, 2) for r, x in zip(RACES, b)}  # at 50%: dp = b/4
    exp0 = 1 / (1 + np.exp(-k * g))
    orcs = pd.concat([pd.DataFrame({"orcs": t0.Orc.values, "res": 1 - exp0}),
                      pd.DataFrame({"orcs": t1.Orc.values, "res": -(1 - exp0)})])
    t = orcs.groupby("orcs").res.agg(["size", "mean"])
    t = pd.DataFrame({"n": t["size"], "win": 0.5 + t["mean"], "share": t["size"] / t["size"].sum()})
    t.index = t.index.astype(int)
    OUT["orcs_on_team"] = {int(i): {"games": int(r.n), "win": round(r.win, 4), "share": round(r.share, 3)}
                           for i, r in t.iterrows()}
    return t


def figure(df, orcs):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # A: race per season
    ax = axes[0, 0]
    s = df.groupby(["season", "race"]).res.mean().unstack() + 0.5
    for r in RACES:
        ax.plot(s.index, s[r], color=RACE_COLOR[r], lw=2.2, marker="o", ms=3.5, label=RACE_LABEL[r])
    fifty(ax)
    pct_axis(ax)
    ax.set_xlabel("Season")
    ax.set_title("Win rate per season", loc="left")
    ax.legend(ncol=4, loc="upper left", frameon=False)
    ax.set_ylim(0.465, 0.535)
    OUT["by_season"] = {int(i): {r: round(float(v), 4) for r, v in row.items()} for i, row in s.iterrows()}

    # B: chosen race vs Random roll
    ax = axes[0, 1]
    w = 0.38
    rows = {}
    for i, r in enumerate(RACES):
        for j, rnd in enumerate((False, True)):
            g = df[(df.race == r) & (df.rnd == rnd)]
            v = adj(g)
            rows[f"{r} {'random' if rnd else 'chosen'}"] = {"win": round(v, 4), "players": int(len(g))}
            x = i + (j - 0.5) * w
            ax.bar(x, v - 0.5, w * 0.92, bottom=0.5, color=RACE_COLOR[r], alpha=1 if not rnd else 0.55,
                   hatch=None if not rnd else "//", edgecolor="white")
            ax.text(x, v + (0.002 if v >= 0.5 else -0.002), f"{v * 100:.1f}%", ha="center",
                    va="bottom" if v >= 0.5 else "top", fontsize=9.5)
    OUT["chosen_vs_random"] = rows
    fifty(ax)
    pct_axis(ax)
    ax.set_xticks(range(4), [RACE_LABEL[r] for r in RACES])
    ax.set_ylim(0.455, 0.545)
    ax.set_title("Chosen race (solid) or rolled as Random (hatched)", loc="left")

    # C: Orcs on a team
    ax = axes[1, 0]
    o = orcs[orcs.n >= 1000]
    ax.bar(o.index, o.win - 0.5, 0.7, bottom=0.5, color=RACE_COLOR["Orc"], alpha=0.85)
    for i, r in o.iterrows():
        ax.text(i, r.win + (0.002 if r.win >= 0.5 else -0.002), f"{r.win * 100:.1f}%\n{r.share * 100:.0f}% of teams",
                ha="center", va="bottom" if r.win >= 0.5 else "top", fontsize=9.5)
    fifty(ax)
    pct_axis(ax)
    ax.set_ylim(0.43, 0.56)
    ax.set_xticks(o.index)
    ax.set_xlabel("Orcs on the team (out of 4)")
    ax.set_title("How many Orcs a team has", loc="left")

    # D: first hero (season 21 on)
    ax = axes[1, 1]
    h = df[df.hero1.notna() & (df.hero1 != "unknown")].groupby(["race", "hero1"]).res.agg(["size", "mean"])
    h = h[h["size"] >= MIN_HERO_GAMES].reset_index()
    h["win"] = 0.5 + h["mean"]
    h = h.sort_values("win")
    y = np.arange(len(h))
    ax.barh(y, h.win - 0.5, left=0.5, color=[RACE_COLOR[r] for r in h.race], alpha=0.85,
            xerr=ci(h["size"]), error_kw={"elinewidth": 0.8, "ecolor": "#555555"})
    ax.set_yticks(y, [f"{hn(x)}  ({human_int(n)})" for x, n in zip(h.hero1, h["size"])], fontsize=9.5)
    for yi, v, e in zip(y, h.win, ci(h["size"])):
        ax.text(v + (e + 0.002 if v >= 0.5 else -e - 0.002), yi, f"{v * 100:.1f}%", va="center",
                ha="left" if v >= 0.5 else "right", fontsize=8.5)
    fifty(ax, "x")
    pct_axis(ax, "x")
    ax.set_xlim(0.43, 0.555)
    ax.set_title("First hero (season 21 on, players with that hero)", loc="left")
    OUT["first_hero"] = [{"race": r, "hero": hn(x), "players": int(n), "win": round(float(v), 4)}
                         for r, x, n, v in zip(h.race, h.hero1, h["size"], h.win)][::-1]

    titled(fig, "4v4: Orc is ahead, Night Elf behind",
           f"{human_int(OUT['games'])} random-team 4v4 games, seasons 1–25. Win rates per player, corrected for the "
           "team rating gap; above the dashed 50% line = wins more than the ratings expect. Hero names are the first "
           "hero picked; spells (Mirror Image etc.) are not in the data.", source=False)
    fig.text(0.99, 0.005, "Data: W3Champions 4v4 ladder, public match API", ha="right", va="bottom", fontsize=8,
             color="#999999")
    save(fig, "14_4v4")


def main():
    df, gap, k = load()
    OUT["by_race"] = {r: round(adj(df[df.race == r]), 4) for r in RACES}
    orcs = team_counts(df, gap, k)
    OUT["by_mmr_band"] = (df.assign(band=pd.cut(df.match_id.map(df.groupby("match_id").mmr.mean()),
                                                [0, 1200, 1500, 1800, 2100, 5000]).astype(str))
                          .groupby(["band", "race"]).res.mean().add(0.5).round(4).unstack().to_dict("index"))
    figure(df, orcs)
    save_result("team_4v4", OUT)
    for key in ("games", "median_team_gap", "by_race", "per_player_points", "chosen_vs_random"):
        print(key, OUT[key])


if __name__ == "__main__":
    main()
