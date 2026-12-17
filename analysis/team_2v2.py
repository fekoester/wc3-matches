#!/usr/bin/env python3
"""Figure 15: 2v2 (random teams of two). Win rate of every race pair (10 pairs: Human+Human, Human+Orc, ...) and
every pair against every other pair.

Reads the 2v2 tables built by `build.py --modes 2`. Random players count as the race they rolled; games with a
Random player whose roll is not recorded (early seasons) are left out. Win rates are corrected for the gap in
team-average MMR, as in team_4v4.py. A pair's overall win rate leaves out games against the same pair (always 50%).
"""
import os
import sys
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RACE_COLOR, RACES, ci, fifty, human_int, pct_axis, plt, save, save_result, style, titled  # noqa: E402
from team_4v4 import load  # noqa: E402

SHORT = {"Human": "Hum", "Orc": "Orc", "NightElf": "NE", "Undead": "UD"}
PAIRS = [f"{SHORT[a]}+{SHORT[b]}" for a, b in combinations_with_replacement(RACES, 2)]
MIN_CELL = 500  # games for a cell of the pair-vs-pair table
OUT = {}


def teams(df):
    """One row per team per game: its race pair, the opponent's pair and the corrected result."""
    df = df[df.groupby("match_id").race.transform(lambda s: s.notna().all())]
    order = {r: i for i, r in enumerate(RACES)}
    t = df.assign(o=df.race.map(order)).sort_values(["match_id", "team", "o"]).groupby(["match_id", "team"]).agg(
        r=("race", lambda s: "+".join(SHORT[x] for x in s)), res=("res", "first"), season=("season", "first"),
        rnd=("rnd", "sum")).reset_index()
    opp = t[["match_id", "team", "r"]].assign(team=1 - t.team).rename(columns={"r": "opp"})
    t = t.merge(opp, on=["match_id", "team"])
    OUT["games"] = int(t.match_id.nunique())
    return t


def figure(t):
    style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.6), gridspec_kw={"width_ratios": [1, 1.35]})

    nm = t[t.r != t.opp]
    s = nm.groupby("r").res.agg(["size", "mean"]).reindex(PAIRS)
    s["win"] = 0.5 + s["mean"]
    s = s.sort_values("win")
    OUT["pair"] = {p: {"win": round(float(r.win), 4), "team_games": int(r["size"])} for p, r in s.iterrows()}
    y = np.arange(len(s))
    for yi, (p, r) in zip(y, s.iterrows()):
        a, b = p.split("+")
        ra = next(k for k, v in SHORT.items() if v == a)
        rb = next(k for k, v in SHORT.items() if v == b)
        h = r.win - 0.5
        a1.barh(yi + 0.19, h, 0.38, left=0.5, color=RACE_COLOR[ra])
        a1.barh(yi - 0.19, h, 0.38, left=0.5, color=RACE_COLOR[rb])
        e = ci(r["size"])
        a1.errorbar(r.win, yi, xerr=e, color="#444444", lw=0.9, capsize=0)
        a1.text(r.win + (e + 0.002 if h >= 0 else -e - 0.002), yi, f"{r.win * 100:.1f}%", va="center",
                ha="left" if h >= 0 else "right", fontsize=10)
    a1.set_yticks(y, [f"{p}  ({human_int(n)})" for p, n in zip(s.index, s["size"])])
    fifty(a1, "x")
    pct_axis(a1, "x")
    lo, hi = s.win.min(), s.win.max()
    pad = 0.025
    a1.set_xlim(min(0.5, lo) - pad, max(0.5, hi) + pad)
    a1.set_title("Each race pair against all other pairs", loc="left")

    # pair vs pair
    m = nm.groupby(["r", "opp"]).res.agg(["size", "mean"])
    win = (0.5 + m["mean"]).unstack().reindex(index=s.index[::-1], columns=s.index[::-1])
    n = m["size"].unstack().reindex(index=s.index[::-1], columns=s.index[::-1]).fillna(0)
    show = win.where(n >= MIN_CELL)
    lim = 0.08
    a2.imshow(show.values - 0.5, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(show)):
        for j in range(len(show)):
            v = show.values[i, j]
            if i == j:
                a2.text(j, i, "—", ha="center", va="center", color="#999999")
            elif np.isnan(v):
                a2.text(j, i, "few", ha="center", va="center", fontsize=8, color="#aaaaaa")
            else:
                a2.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=9.5,
                        color="white" if abs(v - 0.5) > lim * 0.6 else "#222222")
    a2.set_xticks(range(len(show)), show.columns, rotation=45, ha="right")
    a2.set_yticks(range(len(show)), show.index)
    a2.set_xlabel("against this pair")
    a2.set_title("Row pair's win rate (%) against column pair", loc="left")
    a2.grid(False)
    OUT["pair_vs_pair"] = {r: {c: (None if np.isnan(win.loc[r, c]) else round(float(win.loc[r, c]), 4))
                               for c in win.columns} for r in win.index}

    titled(fig, "2v2: which race pairs win",
           f"{human_int(OUT['games'])} random-team 2v2 games, seasons 1–25. Random players count as the race they "
           "rolled. Win rates corrected for the team rating gap; games against the same pair left out. Numbers in "
           f"brackets: team-games. Cells with fewer than {MIN_CELL} games say 'few'.", source=False)
    fig.text(0.99, 0.005, "Data: W3Champions 2v2 ladder, public match API", ha="right", va="bottom", fontsize=8,
             color="#999999")
    save(fig, "15_2v2")


def main():
    df, _, _ = load(2, OUT)
    t = teams(df)
    figure(t)
    nm = t[t.r != t.opp]
    era = pd.cut(nm.season, [0, 10, 20, 25], labels=["seasons 1-10", "seasons 11-20", "seasons 21-25"])
    OUT["pair_by_era"] = (nm.groupby([era, "r"], observed=True).res.mean() + 0.5).round(4).unstack().to_dict("index")
    OUT["pair_by_era_games"] = nm.groupby(era, observed=True).size().to_dict()
    save_result("team_2v2", OUT)
    print("games", OUT["games"], "k", OUT["k"], "median gap", OUT["median_team_gap"])
    for p, v in sorted(OUT["pair"].items(), key=lambda x: -x[1]["win"]):
        print(f"  {p:8s} {v['win'] * 100:.1f}%  ({v['team_games']})")
    print(pd.DataFrame(OUT["pair_by_era"]).round(3))


if __name__ == "__main__":
    main()
