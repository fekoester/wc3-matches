#!/usr/bin/env python3
"""How good is the W3Champions rating (MMR) at predicting games, and could a different system do better?

Replays every 1v1 game in time order through our own Elo (several K values) and Glicko-1, each making a
prediction before the game, and compares with the prediction from the W3C MMR gap.
Also writes data/pre_ratings.parquet (our pre-game ratings per player per match) for predict.py.
"""
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, connect, params, pct_axis, plt, save, save_result, style, titled  # noqa: E402

EVAL_FROM = "2021-01-01"  # first months are warm-up for our systems
OUT = {}


def load(c):
    # one row per match; the winner is always listed first in the raw data, so 'a' = winner here
    return c.sql("""select mid, start_time, pid a, opp_pid b, exp ea
                    from duel where won order by mid""").df()


def run_elo(ia, ib, n_players, K):
    r = [1500.0] * n_players
    pa = np.empty(len(ia))
    ra_pre = np.empty(len(ia))
    rb_pre = np.empty(len(ia))
    for i, (a, b) in enumerate(zip(ia, ib)):
        ra, rb = r[a], r[b]
        e = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
        pa[i] = e
        ra_pre[i], rb_pre[i] = ra, rb
        d = K * (1.0 - e)  # a won
        r[a] = ra + d
        r[b] = rb - d
    return pa, ra_pre, rb_pre


def run_glicko(ia, ib, days, n_players, c_per_day):
    """Glicko-1, one game at a time. Returns the winner's predicted win chance before each game."""
    q = math.log(10) / 400
    r = [1500.0] * n_players
    rd = [350.0] * n_players
    last = [None] * n_players
    pa = np.empty(len(ia))

    def g(x):
        return 1 / math.sqrt(1 + 3 * q * q * x * x / math.pi ** 2)

    for i, (a, b, t) in enumerate(zip(ia, ib, days)):
        for p in (a, b):  # rating deviation grows while a player is away
            if last[p] is not None:
                rd[p] = min(350.0, math.sqrt(rd[p] ** 2 + c_per_day ** 2 * (t - last[p])))
            last[p] = t
        ra, rb, da, db = r[a], r[b], rd[a], rd[b]
        pa[i] = 1 / (1 + 10 ** (-g(math.sqrt(da * da + db * db)) * (ra - rb) / 400))
        for p, o, s in ((a, b, 1.0), (b, a, 0.0)):
            gp = g(rd[o])
            e = 1 / (1 + 10 ** (-gp * (r[p] - r[o]) / 400))
            d2 = 1 / (q * q * gp * gp * e * (1 - e))
            denom = 1 / rd[p] ** 2 + 1 / d2
            if p == a:
                new_a = (r[p] + q / denom * gp * (s - e), math.sqrt(1 / denom))
            else:
                new_b = (r[p] + q / denom * gp * (s - e), math.sqrt(1 / denom))
        r[a], rd[a] = new_a
        r[b], rd[b] = new_b
    return pa


def metrics(p_winner):
    """p_winner = predicted chance for the player who actually won."""
    p = np.clip(p_winner, 1e-6, 1 - 1e-6)
    return {"accuracy": float(np.mean(p > 0.5) + 0.5 * np.mean(p == 0.5)),
            "log_loss": float(-np.mean(np.log(p))), "brier": float(np.mean((1 - p) ** 2))}


def main():
    style()
    c = connect()
    t0 = time.time()
    df = load(c)
    ia, ib = df.a.to_numpy(), df.b.to_numpy()
    uniq = range(int(max(ia.max(), ib.max())) + 1)
    days = ((df.start_time - df.start_time.min()).dt.total_seconds() / 86400).to_numpy()
    ev = (df.start_time >= pd.Timestamp(EVAL_FROM, tz="UTC")).to_numpy() & df.ea.notna().to_numpy()
    if ev.sum() < 1000:  # partial data: evaluate on the second half
        ev = df.ea.notna().to_numpy() & (np.arange(len(df)) > len(df) // 2)
    print(f"{len(df)} matches, {len(uniq)} player ids, evaluating on {ev.sum()}")
    results = {"W3Champions MMR": metrics(df.ea.to_numpy()[ev])}
    best = None
    for K in (16, 24, 32, 48):
        pa, ra, rb = run_elo(ia.tolist(), ib.tolist(), len(uniq), K)
        results[f"Elo K={K}"] = metrics(pa[ev])
        if best is None or results[f"Elo K={K}"]["log_loss"] < results[best[0]]["log_loss"]:
            best = (f"Elo K={K}", pa, ra, rb)
        print(f"Elo K={K}: {results[f'Elo K={K}']}  ({time.time() - t0:.0f}s)")
    best_any = (best[0], best[1])
    for cpd in (5.0, 15.0):
        pg = run_glicko(ia.tolist(), ib.tolist(), days.tolist(), len(uniq), cpd)
        results[f"Glicko c={cpd:g}"] = metrics(pg[ev])
        if results[f"Glicko c={cpd:g}"]["log_loss"] < results[best_any[0]]["log_loss"]:
            best_any = (f"Glicko c={cpd:g}", pg)
        print(f"Glicko c={cpd}: {results[f'Glicko c={cpd:g}']}  ({time.time() - t0:.0f}s)")
    OUT["systems"] = results
    OUT["eval_matches"] = int(ev.sum())
    name, pa, ra, rb = best
    OUT["best_elo"] = name
    # pre-game ratings for predict.py (winner = a)
    pd.DataFrame({"mid": df.mid, "elo_winner": ra.astype("float32"), "elo_loser": rb.astype("float32")}).to_parquet(
        os.path.join(DATA, "pre_ratings.parquet"), index=False)

    # ---- figure 13: what a rating gap means
    k = params()["k"]
    b = c.sql("""select round((mmr - opp_mmr) / 25) * 25 d, count(*) n, avg(won::int) w from duel
                 where exp is not null and abs(mmr - opp_mmr) <= 500 group by 1 having count(*) >= 200
                 order by 1""").df()
    gaps = c.sql("select approx_quantile(abs(mmr - opp_mmr), [0.5, 0.9]) q from duel where exp is not null").fetchone()[0]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(b.d, b.w, s=np.clip(b.n / b.n.max() * 300, 12, 300), color="#4a6fa5", alpha=0.7, label="actual games")
    xs = np.linspace(-500, 500, 200)
    ax.plot(xs, 1 / (1 + np.exp(-k * xs)), color="#d08c2b", lw=2.5, label="fitted curve")
    for g_ in (100, 200, 300):
        p_ = 1 / (1 + np.exp(-k * g_))
        ax.annotate(f"{g_} ahead: {p_:.0%}", (g_, p_), xytext=(g_ + 20, p_ - 0.09), fontsize=10,
                    arrowprops=dict(arrowstyle="-", color="#999999"))
    ax.axhline(0.5, color="#333333", lw=1, ls="--", alpha=0.6)
    ax.axvline(0, color="#333333", lw=1, ls="--", alpha=0.6)
    ax.set_xlabel("rating difference before the game (MMR, your rating minus opponent's)")
    ax.set_ylabel("how often you win")
    pct_axis(ax)
    ax.legend(loc="upper left")
    OUT["mmr_curve"] = {"k": k, "p_100": 1 / (1 + math.exp(-100 * k)), "median_gap": gaps[0], "p90_gap": gaps[1]}
    titled(fig, "What a rating gap is worth",
           f"Each dot: all games with that MMR difference (bigger dot = more games). Half of all games have a gap "
           f"under {gaps[0]:.0f} points, 90% under {gaps[1]:.0f}.")
    save(fig, "13_rating_gap")

    # ---- figure 14: rating systems compared + calibration
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    names = list(results)
    acc = [results[n]["accuracy"] for n in names]
    colors = ["#d08c2b" if n == "W3Champions MMR" else "#4a6fa5" for n in names]
    y = np.arange(len(names))
    ax.barh(y, acc, color=colors)
    for yi, (a, n) in enumerate(zip(acc, names)):
        ax.annotate(f"{a:.1%}  (log-loss {results[n]['log_loss']:.4f})", (a, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=10)
    ax.set_yticks(y, names)
    ax.set_xlim(0.5, max(acc) + 0.06)
    pct_axis(ax, "x")
    ax.set_xlabel("games where the higher-rated player won")
    ax.set_title("How often each rating system picks the winner", fontsize=13)
    ax.invert_yaxis()
    ax = axes[1]
    OUT["best_system"] = best_any[0]
    for lab, p, col in (("W3Champions MMR", df.ea.to_numpy()[ev], "#d08c2b"),
                        (f"{best_any[0]} (our best)", best_any[1][ev], "#4a6fa5")):
        # p is the winner's predicted chance; make a symmetric calibration curve from both sides
        pp = np.concatenate([p, 1 - p])
        yy = np.concatenate([np.ones_like(p), np.zeros_like(p)])
        bins = np.linspace(0, 1, 21)
        idx = np.digitize(pp, bins) - 1
        cal = pd.DataFrame({"b": idx, "p": pp, "y": yy}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"),
                                                                          n=("y", "size"))
        cal = cal[cal.n >= 500]
        ax.plot(cal.p, cal.y, "-o", color=col, lw=2, ms=5, label=lab)
    ax.plot([0, 1], [0, 1], color="#333333", ls="--", lw=1, label="perfect")
    ax.set_xlabel("predicted win chance")
    ax.set_ylabel("actual win rate")
    pct_axis(ax)
    pct_axis(ax, "x")
    ax.legend()
    ax.set_title("Are the predicted chances honest?", fontsize=13)
    titled(fig, "How good is the ladder rating?",
           f"Left: share of games won by the player the system rated higher ({ev.sum() / 1e6:.1f}M games). Our own Elo "
           "and Glicko replay all games from scratch. Right: when a system says 70%, does that player win 70% of the time?")
    save(fig, "14_rating_systems")
    save_result("ratings", OUT)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
