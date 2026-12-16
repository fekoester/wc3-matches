#!/usr/bin/env python3
"""Race balance: figures 01 (overview), 03 (who beats whom, by skill), 04 (matchups over time), 06 (game length),
07 (maps), 09 (regions), plus numbers for popularity, win rates over time and Random (shown in figures 02 and 10)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MATCHUPS, RACE_COLOR, RACE_LABEL, RACES, REGIONS, ci, connect, fifty, human_int,  # noqa: E402
                    pct_axis, plt, save, save_result, season_ticks, style, titled)

ADJ = "0.5 + avg(won::int - exp)"  # MMR-adjusted win rate
HAS_MMR = "exp is not null"
OUT = {}


def mu_label(a, b):
    return f"{RACE_LABEL[a]} vs {RACE_LABEL[b]}"


def overview(c):
    df = c.sql("""select date_trunc('month', start_time) mo, count(*) / 2 n, count(distinct player) players
                  from duel group by 1 order by 1""").df()
    tot = c.sql("select count(*) / 2, count(distinct player), min(start_time), max(start_time) from duel").fetchone()
    OUT["overview"] = {"matches": int(tot[0]), "players": int(tot[1]), "first": str(tot[2]), "last": str(tot[3])}
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(df.mo, df.n, width=25, color="#4a6fa5")
    ax2 = ax.twinx()
    ax2.plot(df.mo, df.players, color="#d08c2b", lw=2.2)
    ax2.set_ylabel("different players that month", color="#d08c2b")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.set_ylabel("1v1 games per month")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: human_int(v)))
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: human_int(v)))
    season_ticks(ax, c)
    titled(fig, f"{human_int(tot[0])} ranked 1v1 games by {human_int(tot[1])} players",
           f"Bars: games per month. Line: active players. Thin vertical lines: start of each ladder season. "
           f"{str(tot[2])[:10]} to {str(tot[3])[:10]}.")
    save(fig, "01_overview")


def popularity(c):
    df = c.sql("""select date_trunc('month', start_time) mo,
                         case when picked_random then 'Random' else race end r, count(*) n
                  from duel group by all""").df()
    pv = df.pivot(index="mo", columns="r", values="n").fillna(0)
    pv = pv[RACES + ["Random"]]
    share = pv.div(pv.sum(1), axis=0)
    OUT["popularity_last_month"] = share.iloc[-1].round(4).to_dict()
    OUT["popularity_all_time"] = (pv.sum() / pv.values.sum()).round(4).to_dict()


def winrate_over_time(c):
    df = c.sql(f"""select date_trunc('month', start_time) mo, race, count(*) n, {ADJ} adj, avg(won::int) raw
                   from duel where {HAS_MMR} and race <> opp_race group by all having count(*) >= 2000 order by 1""").df()
    allt = c.sql(f"select race, count(*) n, {ADJ} adj, avg(won::int) raw from duel where {HAS_MMR} and race <> opp_race group by 1").df()
    OUT["winrate_all_time"] = allt.set_index("race")[["adj", "raw", "n"]].round(4).to_dict("index")
    last = df[df.mo == df.mo.max()].set_index("race").adj.round(4).to_dict()
    OUT["winrate_last_month"] = last


def matrix_panel(ax, c):
    df = c.sql(f"""select race, opp_race, count(*) n, {ADJ} adj from duel where {HAS_MMR} group by all""").df()
    m = df.pivot(index="race", columns="opp_race", values="adj").loc[RACES, RACES]
    n = df.pivot(index="race", columns="opp_race", values="n").loc[RACES, RACES]
    vals = m.to_numpy(float).copy()
    np.fill_diagonal(vals, np.nan)
    lim = 0.04
    ax.imshow(vals, cmap="RdBu", vmin=0.5 - lim, vmax=0.5 + lim)
    for i in range(4):
        for j in range(4):
            if i == j:
                ax.text(j, i, "mirror", ha="center", va="center", color="#aaaaaa", fontsize=10)
                continue
            v = vals[i, j]
            ax.text(j, i - 0.06, f"{v:.1%}", ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if abs(v - 0.5) > lim * 0.6 else "#222222")
            ax.text(j, i + 0.27, f"{human_int(n.iloc[i, j])} games", ha="center", va="center", fontsize=8,
                    color="white" if abs(v - 0.5) > lim * 0.6 else "#666666")
    labels = [RACE_LABEL[r] for r in RACES]
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("... against this race")
    ax.set_ylabel("This race wins ...")
    ax.grid(False)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_title("All seasons: read a row (blue = favoured, red = unfavoured)", fontsize=12, pad=12)
    return m


def skill_panel(ax, c):
    br = [(0, 1000, "under 1000"), (1000, 1400, "1000-1400"), (1400, 1800, "1400-1800"),
          (1800, 2200, "1800-2200"), (2200, 9999, "2200+")]
    case = " ".join(f"when (mmr + opp_mmr) / 2 >= {lo} and (mmr + opp_mmr) / 2 < {hi} then {i}"
                    for i, (lo, hi, _) in enumerate(br))
    tot = c.sql(f"""select case {case} end b, race, count(*) n, {ADJ} adj from duel
                    where {HAS_MMR} and race <> opp_race group by all""").df()
    share = c.sql(f"""select case {case} end b, count(*) n from duel where {HAS_MMR} group by 1""").df() \
        .set_index("b").n
    x = np.arange(len(br))
    for r in RACES:
        d = tot[tot.race == r].set_index("b").reindex(x)
        ax.plot(x, d.adj, "-o", color=RACE_COLOR[r], lw=2.4, ms=7, label=RACE_LABEL[r])
        ax.fill_between(x, d.adj - ci(d.n), d.adj + ci(d.n), color=RACE_COLOR[r], alpha=0.1, lw=0)
    fifty(ax)
    ax.set_xticks(x, [f"{b[2]}\n{share.get(i, 0) / share.sum():.0%} of games" for i, b in enumerate(br)], fontsize=9)
    ax.set_xlabel("skill: average rating (MMR) of the two players")
    ax.set_ylabel("win rate vs the other races")
    ax.set_title("By skill level: each race vs the other three", fontsize=12)
    pct_axis(ax)
    ax.set_ylim(0.489, 0.511)
    ax.legend(loc="upper left", ncol=4)
    OUT["skill"] = {RACE_LABEL[r]: tot[tot.race == r].set_index("b").adj.round(4).tolist() for r in RACES}


def who_beats_whom(c):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={"width_ratios": [1, 1.15]})
    matrix_panel(axes[0], c)
    skill_panel(axes[1], c)
    titled(fig, "Who beats whom?",
           "Win rates corrected for the rating gap: how often a race wins against an equally rated opponent "
           "(50% = perfectly fair). Left: every matchup over all seasons. Right: the same for beginners up to top "
           "players. Shaded bands: statistical uncertainty.")
    save(fig, "03_who_beats_whom")


def changepoints(y, n, z=6.0, maxk=4, minseg=3):
    """Binary segmentation on a weighted monthly series; keeps a split when the two sides differ by > z SE."""
    y, n = np.asarray(y, float), np.asarray(n, float)
    cps = []

    def best(lo, hi):
        bestz, bi = 0, None
        for i in range(lo + minseg, hi - minseg + 1):
            n1, n2 = n[lo:i].sum(), n[i:hi].sum()
            m1, m2 = np.average(y[lo:i], weights=n[lo:i]), np.average(y[i:hi], weights=n[i:hi])
            zz = abs(m1 - m2) / np.sqrt(0.25 / n1 + 0.25 / n2)
            if zz > bestz:
                bestz, bi = zz, i
        return bestz, bi

    segs = [(0, len(y))]
    while len(cps) < maxk:
        cand = [(best(lo, hi), lo, hi) for lo, hi in segs if hi - lo >= 2 * minseg]
        cand = [x for x in cand if x[0][1] is not None]
        if not cand:
            break
        (zz, i), lo, hi = max(cand, key=lambda x: x[0][0])
        if zz < z:
            break
        cps.append(i)
        segs.remove((lo, hi))
        segs += [(lo, i), (i, hi)]
    return sorted(cps)


def matchups_over_time(c):
    df = c.sql(f"""select date_trunc('month', start_time) mo, race, opp_race, count(*) n, {ADJ} adj
                   from duel where {HAS_MMR} and race <> opp_race group by all having count(*) >= 1000 order by 1""").df()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True)
    pt = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches.csv"), parse_dates=["date"])
    pt = pt[pt.kind.isin(["balance", "major"]) & (pt.date >= df.mo.min().tz_localize(None))]
    out = {}
    for ax, (a, b) in zip(axes.flat, MATCHUPS):
        for t in pt.date:
            ax.axvline(t.tz_localize("UTC"), color="#cfcfcf", lw=0.9, zorder=0)
        d = df[(df.race == a) & (df.opp_race == b)].sort_values("mo").reset_index(drop=True)
        ax.plot(d.mo, d.adj, color=RACE_COLOR[a], lw=2)
        ax.fill_between(d.mo, d.adj - ci(d.n), d.adj + ci(d.n), color=RACE_COLOR[a], alpha=0.15, lw=0)
        fifty(ax)
        cps = changepoints(d.adj, d.n)
        bounds = [0] + cps + [len(d)]
        segs = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            mean = np.average(d.adj[lo:hi], weights=d.n[lo:hi])
            ax.hlines(mean, d.mo[lo], d.mo[hi - 1], color="#222222", lw=1.6, alpha=0.75)
            segs.append({"from": str(d.mo[lo])[:7], "to": str(d.mo[hi - 1])[:7], "winrate": round(mean, 4)})
        for i in cps:
            ax.axvline(d.mo[i], color="#e0a000", lw=1.8, ls=":")
        ax.set_title(f"{mu_label(a, b)}", color=RACE_COLOR[a], fontsize=13)
        ax.text(0.02, 0.04, f"above 50% = {RACE_LABEL[a]} wins more", transform=ax.transAxes, fontsize=8.5,
                color="#777777")
        out[mu_label(a, b)] = segs
        pct_axis(ax)
        ax.tick_params(axis="x", rotation=30)
    OUT["matchup_phases"] = out
    titled(fig, "Matchups over time",
           "Monthly win rate of the first race in each matchup, corrected for the rating gap. Black steps: average "
           "of each stable phase. Yellow dotted lines: points where the balance clearly shifted (found "
           "automatically). Thin grey lines: balance patches. Most shifts happen right after a patch.")
    save(fig, "04_matchups_over_time", top=0.87)


def maps(c):
    top = c.sql(f"""select map_name, count(*) / 2 n from duel where {HAS_MMR} and map_name is not null group by 1 having n >= 15000
                    order by n desc""").df()
    rows = []
    for a, b in MATCHUPS:
        d = c.sql(f"""select map_name, count(*) n, {ADJ} adj from duel where {HAS_MMR} and race = '{a}'
                      and opp_race = '{b}' group by 1""").df()
        d["mu"] = mu_label(a, b)
        rows.append(d)
    d = pd.concat(rows)
    d = d[d.map_name.isin(top.map_name)]
    pv = d.pivot(index="map_name", columns="mu", values="adj").loc[top.map_name, [mu_label(a, b) for a, b in MATCHUPS]]
    nv = d.pivot(index="map_name", columns="mu", values="n").loc[pv.index, pv.columns]
    # sort maps by how unbalanced they are overall
    pv = pv.loc[(pv - 0.5).abs().mean(1).sort_values().index]
    nv = nv.loc[pv.index]
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(pv) + 3))
    vals = pv.to_numpy(float)
    lim = 0.07
    im = ax.imshow(vals, cmap="RdBu", vmin=0.5 - lim, vmax=0.5 + lim, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v, nn = vals[i, j], nv.iloc[i, j]
            if np.isnan(v):
                continue
            weak = nn < 1500
            ax.text(j, i, f"{v:.0%}" if not weak else f"({v:.0%})", ha="center", va="center", fontsize=9.5,
                    color="#999999" if weak else ("white" if abs(v - 0.5) > lim * 0.6 else "#222222"))
    ax.set_xticks(range(len(pv.columns)), [x.replace(" vs ", "\nvs ") for x in pv.columns])
    ax.set_yticks(range(len(pv)), [f"{m}  ({human_int(top.set_index('map_name').n[m])})" for m in pv.index])
    ax.xaxis.tick_top()
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    pct_axis(cb.ax)
    OUT["maps"] = {m: pv.loc[m].round(3).to_dict() for m in pv.index}
    titled(fig, "Which maps favour which race?",
           "Win rate of the first-named race on each map (rating-corrected, all seasons). Blue = first race favoured, "
           "red = second race favoured. Maps sorted from most balanced (top) to least. (Grey: under 1,500 games.)")
    save(fig, "07_maps", top=0.9)


def length(c):
    edges = [2, 6, 10, 14, 18, 22, 30, 999]
    case = " ".join(f"when duration_s >= {lo * 60} and duration_s < {hi * 60} then {i}"
                    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])))
    labels = [f"{lo}-{hi}" if hi < 999 else f"{lo}+" for lo, hi in zip(edges[:-1], edges[1:])]
    df = c.sql(f"""select case {case} end b, race, opp_race, count(*) n, {ADJ} adj from duel
                   where {HAS_MMR} and race <> opp_race group by all""").df()
    dist = c.sql(f"select case {case} end b, count(*) n from duel group by 1").df().set_index("b").n.sort_index()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharey=True)
    x = np.arange(len(labels))
    out = {}
    for ax, (a, b) in zip(axes.flat, MATCHUPS):
        d = df[(df.race == a) & (df.opp_race == b)].set_index("b").reindex(x)
        ax2 = ax.twinx()
        ax2.bar(x, dist.reindex(x) / dist.sum(), color="#dddddd", width=0.75, zorder=0)
        ax2.set_ylim(0, 1.2)
        ax2.set_yticks([])
        ax2.grid(False)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(x, d.adj, "-o", color=RACE_COLOR[a], lw=2.4, ms=8, markerfacecolor=RACE_COLOR[b])
        ax.fill_between(x, d.adj - ci(d.n), d.adj + ci(d.n), color=RACE_COLOR[a], alpha=0.15, lw=0)
        fifty(ax)
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(mu_label(a, b), color=RACE_COLOR[a], fontsize=13)
        ax.set_xlabel("game length (minutes)", fontsize=9.5)
        pct_axis(ax)
        out[mu_label(a, b)] = dict(zip(labels, d.adj.round(4).tolist()))
    OUT["length"] = out
    titled(fig, "Early game vs late game: who wins short and long games?",
           "Win rate of the first race by game length (rating-corrected). Rising line = the first race gets stronger "
           "the longer the game lasts. Grey bars: how common each game length is.")
    save(fig, "06_game_length", top=0.87)


def random_players(c):
    """Numbers only; figure 10 (behaviour.py) shows Random next to main and off-races."""
    df = c.sql(f"""select race, picked_random, count(*) n, {ADJ} adj from duel where {HAS_MMR} group by all""").df()
    allr = c.sql(f"select picked_random, count(*) n, {ADJ} adj from duel where {HAS_MMR} group by 1").df() \
        .set_index("picked_random")
    OUT["random"] = {"random_adj": float(allr.loc[True, "adj"]), "chosen_adj": float(allr.loc[False, "adj"]),
                     "random_share": float(allr.loc[True, "n"] / allr.n.sum()),
                     "by_race": {f"{r} {'random' if f else 'chosen'}": round(float(a), 4)
                                 for r, f, a in zip(df.race, df.picked_random, df.adj)}}


def regions(c):
    df = c.sql("""select region, case when picked_random then 'Random' else race end r, count(*) n,
                         count(distinct player) players
                  from duel group by all""").df()
    pv = df.pivot(index="region", columns="r", values="n").fillna(0)[RACES + ["Random"]]
    known = 1 - pv.loc["Unknown"].sum() / pv.to_numpy().sum() if "Unknown" in pv.index else 1.0
    pv.loc["All players"] = pv.sum()
    pv = pv.drop(index="Unknown", errors="ignore")
    order = [r for r in REGIONS if r in pv.index] + ["All players"]
    pv = pv.loc[order[::-1]]
    share = pv.div(pv.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(12, 6))
    left = np.zeros(len(share))
    for r in share.columns:
        ax.barh(share.index, share[r], left=left, color=RACE_COLOR[r], label=RACE_LABEL[r], edgecolor="white")
        for i, v in enumerate(share[r]):
            if v > 0.045:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=10,
                        fontweight="bold")
        left += share[r].to_numpy()
    games = pv.sum(1)
    ax.set_yticks(range(len(share)), [f"{r}  ({human_int(games[r])} player-games)" for r in share.index])
    ax.set_xlim(0, 1)
    pct_axis(ax, "x")
    ax.grid(False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    OUT["regions"] = share.round(3).to_dict("index")
    titled(fig, "Race preferences around the world",
           f"Share of games played with each race, by the player's country. The country is only recorded from "
           f"season 22 on; older games use the player's later country (known for {known:.0%} of all player-games).")
    save(fig, "09_regions")


def main():
    style()
    c = connect()
    for f in (overview, popularity, winrate_over_time, who_beats_whom, matchups_over_time, maps, length,
              random_players, regions):
        f(c)
    save_result("race_balance", OUT)


if __name__ == "__main__":
    main()
