#!/usr/bin/env python3
"""How good is the W3Champions rating (MMR) at predicting games, and could a different system do better?

Replays every 1v1 game in time order through our own Elo (several K values) and Glicko-1, each making a
prediction before the game, and compares with the prediction from the W3C MMR gap.
Also writes data/pre_ratings.parquet (our pre-game ratings per player per match) for predict.py.
Numbers only: figure 11 (predict.py) shows the rating-gap curve and the comparison on one common test set.
"""
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, connect, params, save_result  # noqa: E402

EVAL_FROM = "2021-01-01"  # first months are warm-up for our systems
OUT = {}


def load(c):
    # one row per match; the winner is always listed first in the raw data, so 'a' = winner here
    return c.sql("""select mid, start_time, pid a, opp_pid b, exp ea
                    from duel where won order by mid""").df()


@njit(cache=True)
def run_elo(ia, ib, n_players, K):
    """Elo, one game at a time (a = winner). Returns the winner's predicted chance and both pre-game ratings."""
    r = np.full(n_players, 1500.0)
    n = len(ia)
    pa = np.empty(n)
    ra_pre = np.empty(n)
    rb_pre = np.empty(n)
    for i in range(n):
        a, b = ia[i], ib[i]
        ra, rb = r[a], r[b]
        e = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        pa[i] = e
        ra_pre[i] = ra
        rb_pre[i] = rb
        d = K * (1.0 - e)  # a won
        r[a] = ra + d
        r[b] = rb - d
    return pa, ra_pre, rb_pre


@njit(cache=True)
def run_glicko(ia, ib, days, n_players, c_per_day):
    """Glicko-1, one game at a time (a = winner). Returns the winner's predicted win chance before each game."""
    q = math.log(10.0) / 400.0
    r = np.full(n_players, 1500.0)
    rd = np.full(n_players, 350.0)
    last = np.full(n_players, -1.0)
    n = len(ia)
    pa = np.empty(n)
    for i in range(n):
        a, b, t = ia[i], ib[i], days[i]
        for p in (a, b):  # rating deviation grows while a player is away
            if last[p] >= 0:
                rd[p] = min(350.0, math.sqrt(rd[p] ** 2 + c_per_day ** 2 * (t - last[p])))
            last[p] = t
        ra, rb, da, db = r[a], r[b], rd[a], rd[b]
        gab = 1.0 / math.sqrt(1.0 + 3.0 * q * q * (da * da + db * db) / math.pi ** 2)
        pa[i] = 1.0 / (1.0 + 10.0 ** (-gab * (ra - rb) / 400.0))
        new_r = np.empty(2)
        new_d = np.empty(2)
        for k in range(2):
            p, o, s = (a, b, 1.0) if k == 0 else (b, a, 0.0)
            gp = 1.0 / math.sqrt(1.0 + 3.0 * q * q * rd[o] * rd[o] / math.pi ** 2)
            e = 1.0 / (1.0 + 10.0 ** (-gp * (r[p] - r[o]) / 400.0))
            d2 = 1.0 / (q * q * gp * gp * e * (1.0 - e))
            denom = 1.0 / rd[p] ** 2 + 1.0 / d2
            new_r[k] = r[p] + q / denom * gp * (s - e)
            new_d[k] = math.sqrt(1.0 / denom)
        r[a], rd[a] = new_r[0], new_d[0]
        r[b], rd[b] = new_r[1], new_d[1]
    return pa


def metrics(p_winner):
    """p_winner = predicted chance for the player who actually won."""
    p = np.clip(p_winner, 1e-6, 1 - 1e-6)
    return {"accuracy": float(np.mean(p > 0.5) + 0.5 * np.mean(p == 0.5)),
            "log_loss": float(-np.mean(np.log(p))), "brier": float(np.mean((1 - p) ** 2))}


def main():
    c = connect()
    t0 = time.time()
    df = load(c)
    ia, ib = df.a.to_numpy(np.int64), df.b.to_numpy(np.int64)
    uniq = range(int(max(ia.max(), ib.max())) + 1)
    days = ((df.start_time - df.start_time.min()).dt.total_seconds() / 86400).to_numpy()
    ev = (df.start_time >= pd.Timestamp(EVAL_FROM, tz="UTC")).to_numpy() & df.ea.notna().to_numpy()
    if ev.sum() < 1000:  # partial data: evaluate on the second half
        ev = df.ea.notna().to_numpy() & (np.arange(len(df)) > len(df) // 2)
    print(f"{len(df)} matches, {len(uniq)} player ids, evaluating on {ev.sum()}")
    results = {"W3Champions MMR": metrics(df.ea.to_numpy()[ev])}
    best = None
    for K in (16, 24, 32, 48):
        pa, ra, rb = run_elo(ia, ib, len(uniq), float(K))
        results[f"Elo K={K}"] = metrics(pa[ev])
        if best is None or results[f"Elo K={K}"]["log_loss"] < results[best[0]]["log_loss"]:
            best = (f"Elo K={K}", pa, ra, rb)
        print(f"Elo K={K}: {results[f'Elo K={K}']}  ({time.time() - t0:.0f}s)")
    best_any = (best[0], best[1])
    for cpd in (5.0, 15.0):
        pg = run_glicko(ia, ib, days.astype(np.float64), len(uniq), cpd)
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

    # ---- what a rating gap means (drawn in figure 11 by predict.py)
    k = params()["k"]
    b = c.sql("""select round((mmr - opp_mmr) / 25) * 25 d, count(*) n, avg(won::int) w from duel
                 where exp is not null and abs(mmr - opp_mmr) <= 500 group by 1 having count(*) >= 200
                 order by 1""").df()
    gaps = c.sql("select approx_quantile(abs(mmr - opp_mmr), [0.5, 0.9]) q from duel where exp is not null").fetchone()[0]
    OUT["mmr_curve"] = {"k": k, "p_100": 1 / (1 + math.exp(-100 * k)), "median_gap": gaps[0], "p90_gap": gaps[1],
                        "bins": {"gap": b.d.tolist(), "games": b.n.astype(int).tolist(), "win": b.w.round(4).tolist()}}
    OUT["best_system"] = best_any[0]
    save_result("ratings", OUT)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
