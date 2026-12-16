#!/usr/bin/env python3
"""Pre-game features for the winner prediction (predict.py). Everything here is known before the game starts.

One pass over all 1v1 games in time order. Before each game we record, for both players, then update:
  - Glicko ratings at three levels: the account, the player on this race, the player in this matchup
    (e.g. their Orc vs Undead), each with its uncertainty (rating deviation)
  - how much better or worse than their rating the player did before: on this map, in this matchup,
    against this exact opponent (head-to-head), and recently (form) - shrunk towards zero when there are few games
  - the rating trend (rising or falling) and how far into the season we are
  - a learned rating model: strength per player, per player-race and per player-matchup, plus general
    matchup and map-matchup effects, all learned online game by game (a richer Elo); its win chance is a feature
Writes data/features.parquet (one row per player per game) and results/features.json (tuning of the learned model).
"""
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, connect, save_result  # noqa: E402

C_DAY = 5.0          # Glicko: how fast uncertainty grows per day away (best value in ratings.py)
SHRINK = 10.0        # residuals are shrunk as sum / (n + SHRINK)
FORM_ALPHA = 0.1     # weight of the newest game in the form average
TREND_ALPHA = 0.05   # slow average of the rating, to see whether it is rising
# learned model: tuned on the games between 50% and 80% of the timeline (predict.py tests on the newest 20%)
Q = math.log(10.0) / 400.0


@njit(cache=True)
def glicko_pre(r, rd, last, a, b, t, c):
    """Grow both players' uncertainty for the time away; return the chance that a beats b."""
    for p in (a, b):
        if last[p] >= 0:
            rd[p] = min(350.0, math.sqrt(rd[p] ** 2 + c * c * (t - last[p])))
        last[p] = t
    g = 1.0 / math.sqrt(1.0 + 3.0 * Q * Q * (rd[a] ** 2 + rd[b] ** 2) / math.pi ** 2)
    return 1.0 / (1.0 + 10.0 ** (-g * (r[a] - r[b]) / 400.0))


@njit(cache=True)
def glicko_update(r, rd, a, b):
    """a beat b."""
    ra, rb, da, db = r[a], r[b], rd[a], rd[b]
    for k in range(2):
        if k == 0:
            p_r, p_d, o_r, o_d, s = ra, da, rb, db, 1.0
        else:
            p_r, p_d, o_r, o_d, s = rb, db, ra, da, 0.0
        gp = 1.0 / math.sqrt(1.0 + 3.0 * Q * Q * o_d * o_d / math.pi ** 2)
        e = 1.0 / (1.0 + 10.0 ** (-gp * (p_r - o_r) / 400.0))
        d2 = 1.0 / (Q * Q * gp * gp * e * (1.0 - e))
        denom = 1.0 / p_d ** 2 + 1.0 / d2
        nr = p_r + Q / denom * gp * (s - e)
        nd = math.sqrt(1.0 / denom)
        if k == 0:
            r[a], rd[a] = nr, nd
        else:
            r[b], rd[b] = nr, nd


@njit(cache=True)
def learned(ia, ib, ka, kb, ma, mb, ra_, rb_, mp, n_p, n_k, n_m, n_maps, eta_p, eta_k, eta_m, eta_g, n0):
    """Online logistic model, predict then learn, one game at a time (a = winner):
    logit P(a wins) = (u[a] + v[ka] + w[ma]) - (u[b] + v[kb] + w[mb]) + M[race_a, race_b] + MM[map, race_a, race_b]
    u: player, v: player on a race, w: player in a matchup, M / MM: general matchup and map-matchup effects.
    Each parameter learns at eta / sqrt(n0 + games it has seen), so new players move fast and settle later."""
    u = np.zeros(n_p)
    v = np.zeros(n_k)
    w = np.zeros(n_m)
    cu = np.zeros(n_p)
    cv = np.zeros(n_k)
    cw = np.zeros(n_m)
    M = np.zeros((4, 4))
    MM = np.zeros((n_maps, 4, 4))
    n = len(ia)
    logit = np.empty(n)
    for i in range(n):
        a, b, x, y, s, t = ia[i], ib[i], ka[i], kb[i], ma[i], mb[i]
        r1, r2, m = ra_[i], rb_[i], mp[i]
        z = u[a] + v[x] + w[s] - u[b] - v[y] - w[t] + M[r1, r2] - M[r2, r1] + MM[m, r1, r2] - MM[m, r2, r1]
        logit[i] = z
        g = 1.0 - 1.0 / (1.0 + math.exp(-z))  # a won: gradient of the log-likelihood
        u[a] += eta_p * g / math.sqrt(n0 + cu[a])
        u[b] -= eta_p * g / math.sqrt(n0 + cu[b])
        v[x] += eta_k * g / math.sqrt(n0 + cv[x])
        v[y] -= eta_k * g / math.sqrt(n0 + cv[y])
        w[s] += eta_m * g / math.sqrt(n0 + cw[s])
        w[t] -= eta_m * g / math.sqrt(n0 + cw[t])
        cu[a] += 1; cu[b] += 1; cv[x] += 1; cv[y] += 1; cw[s] += 1; cw[t] += 1  # noqa: E702
        if r1 != r2:
            M[r1, r2] += eta_g * g
            MM[m, r1, r2] += eta_g * g
    return logit


@njit(cache=True)
def history_pass(ia, ib, ka, kb, ma, mb, pa_map, pb_map, pair, pair_sign, days, season_day, n_p, n_k, n_m, n_pm,
                 n_pair, c):
    n = len(ia)
    out = np.empty((n, 2, 14), dtype=np.float32)
    # Glicko at three levels
    r1 = np.full(n_p, 1500.0); d1 = np.full(n_p, 350.0); l1 = np.full(n_p, -1.0)  # noqa: E702
    r2 = np.full(n_k, 1500.0); d2 = np.full(n_k, 350.0); l2 = np.full(n_k, -1.0)  # noqa: E702
    r3 = np.full(n_m, 1500.0); d3 = np.full(n_m, 350.0); l3 = np.full(n_m, -1.0)  # noqa: E702
    # residual sums and counts: map, matchup, head-to-head (from the lower id's side)
    map_s = np.zeros(n_pm); map_n = np.zeros(n_pm)
    mu_s = np.zeros(n_m); mu_n = np.zeros(n_m)
    h_s = np.zeros(n_pair); h_n = np.zeros(n_pair)
    form = np.zeros(n_p)
    slow = np.full(n_p, 1500.0)
    season_games = np.zeros(n_p)
    last_season_day = np.full(n_p, 1e9)
    for i in range(n):
        a, b, t = ia[i], ib[i], days[i]
        p_acc = glicko_pre(r1, d1, l1, a, b, t, c)
        glicko_pre(r2, d2, l2, ka[i], kb[i], t, c)
        glicko_pre(r3, d3, l3, ma[i], mb[i], t, c)
        sd = season_day[i]
        for side in range(2):
            p, k, m, pm = (a, ka[i], ma[i], pa_map[i]) if side == 0 else (b, kb[i], mb[i], pb_map[i])
            if sd < last_season_day[p]:  # a new season started since this player's last game
                season_games[p] = 0
            last_season_day[p] = sd
            sign = pair_sign[i] if side == 0 else -pair_sign[i]
            o = out[i, side]
            o[0] = r1[p]; o[1] = d1[p]; o[2] = r2[k]; o[3] = d2[k]; o[4] = r3[m]; o[5] = d3[m]  # noqa: E702
            o[6] = map_s[pm] / (map_n[pm] + SHRINK); o[7] = map_n[pm]  # noqa: E702
            o[8] = mu_s[m] / (mu_n[m] + SHRINK)
            o[9] = sign * h_s[pair[i]] / (h_n[pair[i]] + SHRINK); o[10] = h_n[pair[i]]  # noqa: E702
            o[11] = form[p]
            o[12] = r1[p] - slow[p]
            o[13] = season_games[p]
        # learn from the result (a won)
        res = 1.0 - p_acc  # how much better than expected the winner did (the loser: -res)
        for side in range(2):
            p, m, pm, s = (a, ma[i], pa_map[i], res) if side == 0 else (b, mb[i], pb_map[i], -res)
            map_s[pm] += s; map_n[pm] += 1  # noqa: E702
            mu_s[m] += s; mu_n[m] += 1  # noqa: E702
            form[p] = (1 - FORM_ALPHA) * form[p] + FORM_ALPHA * s
            season_games[p] += 1
        h_s[pair[i]] += pair_sign[i] * res; h_n[pair[i]] += 1  # noqa: E702
        glicko_update(r1, d1, a, b)
        glicko_update(r2, d2, ka[i], kb[i])
        glicko_update(r3, d3, ma[i], mb[i])
        for p in (a, b):
            slow[p] = (1 - TREND_ALPHA) * slow[p] + TREND_ALPHA * r1[p]
    return out


COLS = ["g_r", "g_rd", "gr_r", "gr_rd", "gm_r", "gm_rd", "map_res", "map_n", "mu_res", "h2h_res", "h2h_n", "form",
        "trend", "season_games"]
RACE = {"Human": 0, "Orc": 1, "NightElf": 2, "Undead": 3}


def main():
    t0 = time.time()
    c = connect()
    df = c.sql("""
        with w as (select * from duel where won),
             s as (select season, min(start_time) s0 from duel group by 1)
        select w.mid, w.pid a, w.opp_pid b, w.race ra, w.opp_race rb, coalesce(w.map_name, '?') map_name,
               epoch(w.start_time) / 86400.0 as "day", (epoch(w.start_time) - epoch(s.s0)) / 86400.0 season_day,
               1 as one
        from w join s using (season) order by w.mid""").df()
    print(f"{len(df)} games loaded in {time.time() - t0:.0f}s")
    n_p = int(max(df.a.max(), df.b.max())) + 1
    ra = df.ra.map(RACE).to_numpy(np.int64)
    rb = df.rb.map(RACE).to_numpy(np.int64)
    a = df.a.to_numpy(np.int64)
    b = df.b.to_numpy(np.int64)
    ka, kb = a * 4 + ra, b * 4 + rb                       # player on a race
    ma, mb = a * 16 + ra * 4 + rb, b * 16 + rb * 4 + ra   # player in a matchup (own race vs opponent race)
    maps = df.map_name.astype("category")
    mp = maps.cat.codes.to_numpy(np.int64)
    n_maps = len(maps.cat.categories)
    pa_map, pb_map = a * n_maps + mp, b * n_maps + mp
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pair = pd.factorize(lo * n_p + hi)[0].astype(np.int64)
    pair_sign = np.where(a < b, 1.0, -1.0)
    days = df.day.to_numpy(np.float64)
    season_day = df.season_day.to_numpy(np.float64)

    # --- learned rating model: tune the learning speeds on the validation window, then run on everything
    pos = np.arange(len(df)) / len(df)
    tune = (pos >= 0.5) & (pos < 0.8)
    args = (a, b, ka, kb, ma, mb, ra, rb, mp, n_p, n_p * 4, n_p * 16, n_maps)
    best, grid = None, []
    for eta_p in (1.0, 1.6, 2.5):
        for eta_k in (0.0, 0.3, 0.6):
            for eta_m in (0.0, 0.3, 0.6):
                for n0 in (0.5, 2.0):
                    z = learned(*args, eta_p, eta_k, eta_m, 0.002, n0)[tune]
                    ll = float(np.mean(np.log1p(np.exp(-z))))  # winner is always 'a'; skip a warm-up
                    grid.append({"eta_player": eta_p, "eta_race": eta_k, "eta_matchup": eta_m, "n0": n0,
                                 "log_loss": round(ll, 5)})
                    if best is None or ll < best[0]:
                        best = (ll, eta_p, eta_k, eta_m, n0)
    print(f"learned model tuned in {time.time() - t0:.0f}s: {best}")
    z = learned(*args, best[1], best[2], best[3], 0.002, best[4])

    out = history_pass(a, b, ka, kb, ma, mb, pa_map, pb_map, pair, pair_sign, days, season_day, n_p, n_p * 4,
                       n_p * 16, n_p * n_maps, int(pair.max()) + 1, C_DAY)
    print(f"history pass done in {time.time() - t0:.0f}s")
    mid = df.mid.to_numpy()
    rows = []
    for side, pid, lg in ((0, a, z), (1, b, -z)):
        f = pd.DataFrame(out[:, side, :], columns=COLS)
        f.insert(0, "mid", mid)
        f.insert(1, "pid", pid.astype(np.int32))
        f["learned_logit"] = lg.astype(np.float32)
        f["season_day"] = season_day.astype(np.float32)
        rows.append(f)
    feats = pd.concat(rows, ignore_index=True)
    feats.to_parquet(os.path.join(DATA, "features.parquet"), index=False)
    save_result("features", {"learned_best": {"log_loss_tune": best[0], "eta_player": best[1], "eta_race": best[2],
                                              "eta_matchup": best[3], "n0": best[4]}, "grid": grid})
    print(f"wrote data/features.parquet ({len(feats)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
