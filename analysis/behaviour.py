#!/usr/bin/env python3
"""Player behaviour: win/loss streaks (tilt), sessions, time of day, ping, race switching, suspiciously fast
new accounts (smurfs). Also writes data/history.parquet (pre-game history features) for predict.py."""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATA, RACE_COLOR, RACE_LABEL, RACES, REGION_UTC, ci, connect, fifty, human_int,  # noqa: E402
                    pct_axis, plt, save, save_result, style, titled)

SESSION_GAP_MIN = 30
OUT = {}
REGION_COLOR = {"Europe": "#2f6db5", "Russia / CIS": "#c8372d", "China": "#d08c2b", "Korea": "#2c9a5b"}


def load(c):
    df = c.sql("""select mid, pid, start_time, end_time, won::tinyint won, exp::float exp, race, picked_random,
                         region, ping::float ping, opp_ping::float opp_ping, mmr_after::float mmr_after
                  from duel order by pid, mid""").df()
    for col in ("race", "region"):
        df[col] = df[col].astype("category")
    df["res"] = (df.won - df.exp).astype("float32")  # actual minus expected (NaN when MMR hidden)
    return df


def add_history(df):
    """Per-game features that only use the player's earlier games."""
    t0 = time.time()
    pl = df.pid.to_numpy()
    new_player = np.r_[True, pl[1:] != pl[:-1]]
    pid = np.cumsum(new_player) - 1
    df["games_before"] = df.groupby(pid).cumcount().to_numpy().astype("int32")
    # streak before this game: +n = n wins in a row, -n = n losses in a row
    w = df.won.to_numpy()
    run_start = new_player | np.r_[True, w[1:] != w[:-1]]
    run_id = np.cumsum(run_start)
    pos = pd.Series(np.ones(len(df))).groupby(run_id).cumsum().to_numpy()
    streak_after = np.where(w == 1, pos, -pos)
    df["streak"] = np.where(new_player, 0, np.r_[0, streak_after[:-1]]).astype(int)
    # sessions: a new session starts after a break of more than SESSION_GAP_MIN minutes
    st = df.start_time.dt.tz_convert(None).to_numpy()
    prev_end = np.r_[np.datetime64("NaT"), df.end_time.dt.tz_convert(None).to_numpy()[:-1]]
    gap = (st - prev_end) / np.timedelta64(1, "m")
    new_sess = new_player | ~(gap <= SESSION_GAP_MIN)
    sess_id = np.cumsum(new_sess)
    df["session_game"] = pd.Series(np.ones(len(df))).groupby(sess_id).cumsum().to_numpy().astype(int)
    df["days_since_last"] = np.where(new_player, np.nan,
                                     (st - np.r_[st[:1], st[:-1]]) / np.timedelta64(1, "D"))
    # did the player queue again within SESSION_GAP_MIN minutes after this game?
    df["plays_on"] = np.r_[~new_sess[1:], False]
    # recent form: rating-adjusted result over the previous 20 games
    df["form20"] = _rolling_prev_mean(df.res.to_numpy(), new_player, 20, 5)
    df["race_games_before"] = df.groupby([pid, df.race.cat.codes.to_numpy()]).cumcount().to_numpy()
    print(f"history features in {time.time() - t0:.0f}s")
    return df


def _rolling_prev_mean(x, new_player, n, min_count):
    """Mean of the previous n games' values for the same player (NaN values skipped), with prefix sums."""
    ok = ~np.isnan(x)
    cs = np.r_[0.0, np.cumsum(np.where(ok, x, 0.0))]
    cc = np.r_[0, np.cumsum(ok)]
    i = np.arange(len(x))
    first = np.maximum.accumulate(np.where(new_player, i, 0))  # index of the player's first game
    lo = np.maximum(i - n, first)
    s, k = cs[i] - cs[lo], cc[i] - cc[lo]
    return np.where(k >= min_count, s / np.maximum(k, 1), np.nan).astype("float32")


def adj(d):
    d = d[d.res.notna()]
    return pd.Series({"adj": 0.5 + d.res.mean(), "n": len(d)})


def streaks(df):
    m = (df.games_before > 0).to_numpy() & df.res.notna().to_numpy()
    s_ = df.streak.to_numpy()[m].clip(-6, 6)
    g = pd.DataFrame({"s": s_, "res": df.res.to_numpy()[m]}).groupby("s").res
    a = pd.DataFrame({"adj": 0.5 + g.mean(), "n": g.size()})
    st, w = df.streak.to_numpy(), df.won.to_numpy()
    after = np.where(w == 1, np.where(st > 0, st + 1, 1), np.where(st < 0, st - 1, -1))
    keep = df.groupby(np.clip(after, -6, 6)).plays_on.mean()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    cols = ["#b42318" if s < 0 else "#1a7f37" for s in a.index]
    ax.bar(a.index, a.adj - 0.5, bottom=0.5, color=cols, alpha=0.85)
    ax.errorbar(a.index, a.adj, yerr=ci(a.n), fmt="none", color="#333333", lw=1)
    fifty(ax)
    ax.set_xticks(a.index, [f"{'+' if s > 0 else ''}{s}{'+' if abs(s) == 6 else ''}" for s in a.index])
    ax.set_xlabel("streak going into the game (-3 = lost the last 3, +3 = won the last 3)")
    ax.set_ylabel("win rate in the next game (rating-corrected)")
    pct_axis(ax)
    ax.set_title("Do streaks continue?", fontsize=13)
    ax = axes[1]
    ax.bar(keep.index, keep, color=["#b42318" if s < 0 else "#1a7f37" for s in keep.index], alpha=0.85)
    for xi, v in zip(keep.index, keep):
        ax.text(xi, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(keep.index, [f"{'+' if s > 0 else ''}{s}{'+' if abs(s) == 6 else ''}" for s in keep.index])
    ax.set_xlabel("streak after the game just played (-2 = just lost the second game in a row)")
    ax.set_ylabel("plays another game within 30 minutes")
    ax.set_ylim(0, 1)
    pct_axis(ax)
    ax.set_title("Who keeps queuing?", fontsize=13)
    OUT["streaks"] = {"next_game_winrate": a.adj.round(4).to_dict(), "plays_on": keep.round(4).to_dict()}
    titled(fig, "Tilt: what happens after wins and losses",
           "Left: rating-corrected win rate depending on the streak a player brings into the game. Right: how often "
           "a player starts another game within 30 minutes, depending on their streak.")
    save(fig, "15_streaks_tilt")


def time_and_sessions(df):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    hrs = df.start_time.dt.hour.to_numpy()
    out = {}
    for reg, off in REGION_UTC.items():
        m = (df.region == reg).to_numpy() & df.res.notna().to_numpy()
        g = pd.DataFrame({"h": (hrs[m] + off) % 24, "res": df.res.to_numpy()[m]}).groupby("h").res
        a = pd.DataFrame({"adj": 0.5 + g.mean(), "n": g.size()}).reindex(range(24))
        a = a[a.n >= 2000]
        ax.plot(a.index, a.adj, "-o", ms=4, lw=2, color=REGION_COLOR[reg], label=reg)
        out[reg] = a.adj.round(4).to_dict()
    fifty(ax)
    ax.set_xticks(range(0, 24, 3), [f"{h}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("local time when the game started (approximate)")
    ax.set_ylabel("win rate (rating-corrected)")
    pct_axis(ax)
    ax.legend()
    ax.set_title("Time of day", fontsize=13)
    ax = axes[1]
    sg = df.session_game.clip(1, 12).to_numpy()
    m = df.res.notna().to_numpy()
    g = pd.DataFrame({"sg": sg[m], "res": df.res.to_numpy()[m]}).groupby("sg").res
    a = pd.DataFrame({"adj": 0.5 + g.mean(), "n": g.size()})
    share = pd.Series(sg).value_counts().sort_index() / len(sg)
    ax.plot(a.index, a.adj, "-o", color="#4a6fa5", lw=2.4)
    ax.fill_between(a.index, a.adj - ci(a.n), a.adj + ci(a.n), color="#4a6fa5", alpha=0.15, lw=0)
    fifty(ax)
    ax.set_xticks(a.index, [f"{i}" if i < 12 else "12+" for i in a.index])
    ax.set_xlabel("game number within a session (break of 30+ minutes = new session)")
    pct_axis(ax)
    ax.set_title("Long sessions", fontsize=13)
    OUT["time_of_day"] = out
    OUT["session"] = a.adj.round(4).to_dict()
    OUT["session_share"] = share.round(4).to_dict()
    titled(fig, "Late nights and long sessions",
           "Rating-corrected win rate by local hour (left, per region) and by how many games a player has already "
           "played in a row (right). Below 50% = players do worse than their rating says.")
    save(fig, "16_time_and_sessions")


def ping(df):
    d = df.loc[df.res.notna(), ["res", "ping", "opp_ping"]]
    d = d.assign(pd=d.ping - d.opp_ping)
    edges = [-1e9, -100, -60, -30, -10, 10, 30, 60, 100, 1e9]
    labels = ["< -100", "-100..-60", "-60..-30", "-30..-10", "about equal", "10..30", "30..60", "60..100", "> 100"]
    d["b"] = pd.cut(d.pd, edges, labels=labels)
    a = d.groupby("b", observed=True).apply(adj, include_groups=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(a))
    cols = plt.get_cmap("RdYlGn_r")(np.linspace(0.1, 0.9, len(a)))
    ax.bar(x, a.adj - 0.5, bottom=0.5, color=cols)
    ax.errorbar(x, a.adj, yerr=ci(a.n), fmt="none", color="#333333", lw=1)
    for xi, (v, n) in enumerate(zip(a.adj, a.n)):
        ax.annotate(f"{v:.1%}", (xi, v), xytext=(0, 14 if v > 0.5 else -14), textcoords="offset points",
                    ha="center",
                va="bottom" if v > 0.5 else "top", fontsize=9.5)
    fifty(ax)
    ax.set_xticks(x, labels)
    ax.margins(y=0.12)
    ax.set_xlabel("your ping minus your opponent's ping (milliseconds; negative = your connection is better)")
    ax.set_ylabel("win rate (rating-corrected)")
    pct_axis(ax)
    OUT["ping"] = dict(zip(labels, a.adj.round(4)))
    titled(fig, "Does a bad connection cost games?",
           "Rating-corrected win rate by how much worse (right) or better (left) a player's average ping was than "
           "the opponent's.")
    save(fig, "17_ping")


def race_switching(df):
    d = df[["pid", "race", "picked_random", "res"]].copy()
    d["pick"] = np.where(d.picked_random, "Random", d.race.astype(str))
    counts = d.groupby(["pid", "pick"]).size().rename("n").reset_index()
    tot = counts.groupby("pid").n.sum()
    main = counts.sort_values("n", ascending=False).drop_duplicates("pid").set_index("pid")
    main["share"] = main.n / tot
    main["tot"] = tot
    main = main[main.tot >= 50]
    d = d[d.pid.isin(main.index)]
    d["main_pick"] = d.pid.map(main.pick)
    d["on_main"] = d.pick == d.main_pick
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for r in RACES + ["Random"]:
        s = main[main.pick == r].share
        ax.hist(s, bins=np.linspace(0.25, 1, 31), histtype="step", lw=2.2, color=RACE_COLOR[r],
                label=f"{RACE_LABEL[r]} mains ({human_int(len(s))})", density=True)
    ax.set_xlabel("share of a player's games played with their main race")
    ax.set_ylabel("players (normalised)")
    pct_axis(ax, "x")
    ax.legend(loc="upper left")
    loyal = (main.share >= 0.95).mean()
    ax.set_title(f"Race loyalty: {loyal:.0%} play their main race in 95%+ of games", fontsize=12)
    ax = axes[1]
    sub = d[~d.picked_random & ~(d.main_pick == "Random")]
    a = sub.groupby(["race", "on_main"]).apply(adj, include_groups=False).reset_index()
    x = np.arange(len(RACES))
    for k, (flag, lab, al) in enumerate(((True, "main race", 1.0), (False, "off-race", 0.45))):
        v = a[a.on_main == flag].set_index("race").reindex(RACES)
        ax.bar(x + (k - 0.5) * 0.38, v.adj - 0.5, 0.38, bottom=0.5, color=[RACE_COLOR[r] for r in RACES],
               alpha=al, edgecolor="#333333", lw=0.6)
        for xi, val in zip(x + (k - 0.5) * 0.38, v.adj):
            ax.annotate(f"{val:.1%}", (xi, val), xytext=(0, 4 if val > 0.5 else -4), textcoords="offset points",
                        ha="center",
                    va="bottom" if val > 0.5 else "top", fontsize=9)
    ax.axhline(0.5, color="#333333", lw=1)
    ax.set_xticks(x, [RACE_LABEL[r] for r in RACES])
    pct_axis(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#555555", label="played as main race"),
                       Patch(color="#555555", alpha=0.45, label="played as off-race")])
    ax.margins(y=0.12)
    ax.set_title("Win rate on main race vs off-race", fontsize=12)
    tot_a = sub.groupby("on_main").apply(adj, include_groups=False)
    OUT["race_switching"] = {"players_50plus_games": int(len(main)), "loyal_95": float(loyal),
                             "main_adj": float(tot_a.loc[True, "adj"]), "off_adj": float(tot_a.loc[False, "adj"]),
                             "off_share_of_games": float(1 - sub.on_main.mean())}
    titled(fig, "Do players stick to one race, and does switching hurt?",
           "Players with 50+ games. Left: how much of their play is on their most-played race. Right: rating-"
           "corrected win rate when they play their main race vs another race.")
    save(fig, "18_race_switching")


def smurfs(df):
    first = df.groupby("pid").start_time.min()
    cutoff = df.start_time.min() + pd.Timedelta(days=60)
    new = first[first > cutoff].index
    d = df[df.pid.isin(new) & (df.games_before < 20)]
    g = d.groupby("pid").agg(n=("won", "size"), wins=("won", "sum"), pexp=("exp", "mean"), start=("start_time", "min"),
                             mmr_end=("mmr_after", "last"))
    g = g[g.n == 20]
    g["pexp"] = g.pexp.fillna(0.5)
    k = np.arange(21)
    expected = np.zeros(21)
    for p, cnt in g.pexp.round(2).value_counts().items():
        expected += cnt * binom.pmf(k, 20, p)
    observed = g.wins.value_counts().reindex(k, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    ax.bar(k, observed, color="#4a6fa5", alpha=0.8, label="new accounts (observed)")
    ax.plot(k, expected, "o-", color="#d08c2b", lw=2, label="expected if results followed their ratings")
    ax.set_yscale("log")
    ax.legend(loc="lower center")
    ax.set_xticks(k[::2])
    ax.set_xlabel("wins in an account's first 20 games")
    ax.set_ylabel("number of accounts (log scale)")
    sus = g.wins >= 16
    excess = observed[16:].sum() - expected[16:].sum()
    ax.set_title(f"{observed[16:].sum():,} accounts won 16+ of their first 20 (expected {expected[16:].sum():,.0f})",
                 fontsize=12)
    ax = axes[1]
    m = g.assign(mo=g.start.dt.tz_localize(None).dt.to_period("M").dt.to_timestamp(), sus=sus)
    mm = m.groupby("mo").agg(share=("sus", "mean"), n=("sus", "size"))
    mm = mm[mm.n >= 100]
    ax.plot(mm.index, mm.share, color="#b42318", lw=2.2)
    ax.set_ylabel("share of new accounts winning 16+ of first 20")
    pct_axis(ax)
    ax.tick_params(axis="x", rotation=30)
    ax.set_title("Over time", fontsize=12)
    OUT["smurfs"] = {"new_accounts_20_games": int(len(g)), "won_16_plus": int(sus.sum()),
                     "expected_16_plus": float(expected[16:].sum()), "excess": float(excess)}
    titled(fig, "Smurfs: new accounts that win far too often",
           "New accounts (first seen after the first 60 days of data) with at least 20 games. If wins followed "
           "ratings, the bars would follow the orange line; the extra accounts on the right are likely experienced "
           "players on fresh accounts.")
    save(fig, "19_smurfs")


def main():
    style()
    c = connect()
    t0 = time.time()
    df = load(c)
    print(f"loaded {len(df)} rows in {time.time() - t0:.0f}s")
    df = add_history(df)
    df[["mid", "pid", "games_before", "streak", "session_game", "days_since_last", "form20",
        "race_games_before"]].to_parquet(os.path.join(DATA, "history.parquet"), index=False)
    for f in (streaks, time_and_sessions, ping, race_switching, smurfs):
        f(df)
        print(f.__name__, f"{time.time() - t0:.0f}s")
    save_result("behaviour", OUT)


if __name__ == "__main__":
    main()
