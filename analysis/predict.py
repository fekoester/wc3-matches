#!/usr/bin/env python3
"""Predict the winner of a 1v1 game from what is known before the game starts.

Single rating systems first (no machine learning), then a machine-learning model (LightGBM) that gets one
group of information more at each step, to show what each group adds:
  1. W3Champions rating (MMR gap)
  2. + our ratings (Elo; Glicko for the account, the player's race and the player's matchup; the learned
       rating model from features.py)
  3. + races and map
  4. + regions, connection (ping), hour of day
  5. + player history (experience, streaks, sessions, form, rating trend, results on this map, in this
       matchup and against this opponent, progress in the season)
Trained on the older 80% of games, tested on the newest 20%. Needs ratings.py, behaviour.py and features.py.
"""
import math
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, connect, pct_axis, plt, save, save_result, style, titled  # noqa: E402

FEAT = ["g_r", "g_rd", "gr_r", "gr_rd", "gm_r", "gm_rd", "map_res", "map_n", "mu_res", "h2h_res", "h2h_n", "form",
        "trend", "season_games"]
NICE = {
    "mmr_diff": "rating gap (W3C MMR)", "mmr": "own MMR", "opp_mmr": "opponent MMR",
    "race": "own race", "opp_race": "opponent race", "picked_random": "picked Random", "opp_random": "opponent picked Random",
    "map_name": "map", "region": "own region", "opp_region": "opponent region", "ping": "own ping",
    "opp_ping": "opponent ping", "ping_diff": "ping difference", "games_before": "own games played",
    "opp_games_before": "opponent games played", "streak": "own streak", "opp_streak": "opponent streak",
    "session_game": "own games this session", "opp_session_game": "opponent games this session",
    "days_since_last": "own days since last game", "opp_days_since_last": "opponent days since last game",
    "form20": "own wins in last 20", "opp_form20": "opponent wins in last 20", "race_games_before": "own games with this race",
    "opp_race_games_before": "opponent games with their race", "elo_diff": "our Elo gap", "elo": "own Elo (ours)",
    "opp_elo": "opponent Elo (ours)", "hour": "hour of day (UTC)",
    "learned_logit": "learned rating model", "g_diff": "Glicko gap (account)", "gr_diff": "Glicko gap (this race)",
    "gm_diff": "Glicko gap (this matchup)", "g_r": "own Glicko", "opp_g_r": "opponent Glicko",
    "g_rd": "own Glicko uncertainty", "opp_g_rd": "opponent Glicko uncertainty", "gr_r": "own Glicko on this race",
    "opp_gr_r": "opponent Glicko on their race", "gr_rd": "own race-rating uncertainty",
    "opp_gr_rd": "opponent race-rating uncertainty", "gm_r": "own Glicko in this matchup",
    "opp_gm_r": "opponent Glicko in this matchup", "gm_rd": "own matchup-rating uncertainty",
    "opp_gm_rd": "opponent matchup-rating uncertainty", "map_res": "own results on this map",
    "opp_map_res": "opponent results on this map", "map_n": "own games on this map", "opp_map_n": "opponent games on this map",
    "mu_res": "own results in this matchup", "opp_mu_res": "opponent results in this matchup",
    "h2h_res": "head-to-head results", "h2h_n": "head-to-head games", "form": "own recent form vs rating",
    "opp_form": "opponent recent form vs rating", "trend": "own rating trend", "opp_trend": "opponent rating trend",
    "season_games": "own games this season", "opp_season_games": "opponent games this season",
    "season_day": "day of the season",
}
STEPS = [
    ("W3C rating", ["mmr_diff", "mmr", "opp_mmr"]),
    ("+ our ratings", ["learned_logit", "g_diff", "gr_diff", "gm_diff", "g_r", "opp_g_r", "g_rd", "opp_g_rd",
                       "gr_r", "opp_gr_r", "gr_rd", "opp_gr_rd", "gm_r", "opp_gm_r", "gm_rd", "opp_gm_rd",
                       "elo", "opp_elo", "elo_diff"]),
    ("+ races & map", ["race", "opp_race", "picked_random", "opp_random", "map_name"]),
    ("+ regions & ping", ["region", "opp_region", "ping", "opp_ping", "ping_diff", "hour"]),
    ("+ player history", ["games_before", "opp_games_before", "streak", "opp_streak", "session_game",
                          "opp_session_game", "days_since_last", "opp_days_since_last", "form20", "opp_form20",
                          "race_games_before", "opp_race_games_before", "map_res", "opp_map_res", "map_n",
                          "opp_map_n", "mu_res", "opp_mu_res", "h2h_res", "h2h_n", "form", "opp_form", "trend",
                          "opp_trend", "season_games", "opp_season_games", "season_day"]),
]
CATS = ["race", "opp_race", "map_name", "region", "opp_region"]
GCOL = {"W3C rating": "#d08c2b", "+ our ratings": "#7b4fb3", "+ races & map": "#c8372d", "+ regions & ping": "#2c9a5b",
        "+ player history": "#4a6fa5"}


def load(c):
    h = os.path.join(DATA, "history.parquet")
    r = os.path.join(DATA, "pre_ratings.parquet")
    f = os.path.join(DATA, "features.parquet")
    own = ", ".join(f"f1.{x}" for x in FEAT)
    opp = ", ".join(f"f2.{x} opp_{x}" for x in FEAT)
    # one row per match, from a randomly chosen side (the raw data always lists the winner first)
    return c.sql(f"""
        with d as (select * from duel where team = hash(match_id) % 2)
        select d.mid, d.won::int y, d.mmr, d.opp_mmr, d.mmr - d.opp_mmr mmr_diff, d.exp,
               d.race, d.opp_race, d.picked_random::int picked_random, d.opp_random::int opp_random, d.map_name,
               d.region, d.opp_region, d.ping, d.opp_ping, d.ping - d.opp_ping ping_diff,
               hour(d.start_time) as "hour",
               h1.games_before, h2.games_before opp_games_before, h1.streak, h2.streak opp_streak,
               h1.session_game, h2.session_game opp_session_game, h1.days_since_last,
               h2.days_since_last opp_days_since_last, h1.form20, h2.form20 opp_form20,
               h1.race_games_before, h2.race_games_before opp_race_games_before,
               case when d.won then r.elo_winner else r.elo_loser end elo,
               case when d.won then r.elo_loser else r.elo_winner end opp_elo,
               {own}, {opp}, f1.learned_logit, f1.season_day
        from d
        join read_parquet('{h}') h1 on h1.mid = d.mid and h1.pid = d.pid
        join read_parquet('{h}') h2 on h2.mid = d.mid and h2.pid = d.opp_pid
        join read_parquet('{r}') r on r.mid = d.mid
        join read_parquet('{f}') f1 on f1.mid = d.mid and f1.pid = d.pid
        join read_parquet('{f}') f2 on f2.mid = d.mid and f2.pid = d.opp_pid
        order by d.mid
    """).df()


def scores(p, y):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"accuracy": float(np.mean((p > 0.5) == y)),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))}


def glicko_p(r1, d1, r2, d2):
    q = math.log(10) / 400
    g = 1 / np.sqrt(1 + 3 * q * q * (d1 ** 2 + d2 ** 2) / math.pi ** 2)
    return 1 / (1 + 10 ** (-g * (r1 - r2) / 400))


def main():
    style()
    c = connect()
    t0 = time.time()
    df = load(c)
    df["elo_diff"] = df.elo - df.opp_elo
    df["g_diff"] = df.g_r - df.opp_g_r
    df["gr_diff"] = df.gr_r - df.opp_gr_r
    df["gm_diff"] = df.gm_r - df.opp_gm_r
    for col in df.columns:
        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")
    top_maps = df.map_name.value_counts().index[:40]
    df["map_name"] = df.map_name.where(df.map_name.isin(top_maps), "other")
    for col in CATS:
        df[col] = df[col].astype("category")
    print(f"{len(df)} matches loaded in {time.time() - t0:.0f}s; winner side share {df.y.mean():.3f}")
    cut = int(len(df) * 0.8)
    tr, te = df.iloc[:cut], df.iloc[cut:]
    y = te.y.to_numpy()
    va_cut = int(len(tr) * 0.9)

    single = {  # rating systems on their own, no machine learning
        "Higher MMR wins": scores(te.exp.fillna(0.5).to_numpy(), y),
        "Our Glicko": scores(glicko_p(te.g_r, te.g_rd, te.opp_g_r, te.opp_g_rd).to_numpy(np.float64), y),
        "Learned rating model": scores(1 / (1 + np.exp(-te.learned_logit.to_numpy(np.float64))), y),
    }
    for k, v in single.items():
        print(k, v)
    results, feats, model = {}, [], None
    for name, add in STEPS:
        feats = feats + add
        params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, max_bin=63,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                      num_threads=6)
        dtr = lgb.Dataset(tr[feats].iloc[:va_cut], tr.y.iloc[:va_cut], categorical_feature=[f for f in feats if f in CATS])
        dva = lgb.Dataset(tr[feats].iloc[va_cut:], tr.y.iloc[va_cut:], reference=dtr)
        model = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        p = model.predict(te[feats], num_iteration=model.best_iteration)
        results[name] = {**scores(p, y), "rounds": int(model.best_iteration)}
        print(name, results[name], f"{time.time() - t0:.0f}s")
    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    imp = imp / imp.sum()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    names = ["Coin flip"] + list(single) + [f"ML: {n}" for n in results]
    acc = [0.5] + [v["accuracy"] for v in single.values()] + [results[n]["accuracy"] for n in results]
    cols = ["#bbbbbb", "#d08c2b", "#9a7fc4", "#7b4fb3"] + ["#4a6fa5"] * len(results)
    yy = np.arange(len(names))
    ax.barh(yy, acc, color=cols)
    for yi, a in enumerate(acc):
        ax.annotate(f"{a:.1%}", (a, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=11,
                    fontweight="bold")
    ax.set_yticks(yy, names)
    ax.invert_yaxis()
    ax.axhline(len(single) + 0.5, color="#999999", lw=0.8, ls="--")
    ax.set_xlim(0.45, max(acc) + 0.04)
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    pct_axis(ax, "x")
    ax.set_xlabel("games where the winner was picked correctly (newest 20% of games)")
    ax.set_title("How often each method picks the winner", fontsize=13)
    ax = axes[1]
    top = imp.head(16)[::-1]
    group = {f: name for name, add in STEPS for f in add}
    ax.barh(range(len(top)), top, color=[GCOL[group[f]] for f in top.index])
    ax.set_yticks(range(len(top)), [NICE.get(f, f) for f in top.index])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of the full model's predictive power")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k.replace("+ ", "")) for k, v in GCOL.items()], loc="lower right")
    ax.set_title("What the full model relies on", fontsize=13)
    titled(fig, "Can we predict who wins before the game starts?",
           "Tested on the newest 20% of games, using only what is known before the game. Above the dashed line: "
           "single rating systems. Our learned rating model gives each player a strength overall, per race and per "
           "matchup, plus general matchup and map effects, updated after every game. Below: a machine-learning "
           "model (gradient-boosted trees) that gets more information at each step.")
    save(fig, "20_predict_winner")
    save_result("predict", {"single_systems": single, "steps": results, "importance": imp.round(4).to_dict(),
                            "test_matches": int(len(te))})


if __name__ == "__main__":
    main()
