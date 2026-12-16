#!/usr/bin/env python3
"""Predict the winner of a 1v1 game from what is known before (or right at the start of) the game.

Each step adds a group of information and shows how much the prediction improves:
  1. ratings only (W3C MMR gap)
  2. + races and map
  3. + regions and connection (ping)
  4. + player history (recent form, streak, experience, our own Elo, games in this session)
Trained on the older 80% of games, tested on the newest 20%. Needs ratings.py and behaviour.py run first.
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, connect, pct_axis, plt, save, save_result, style, titled  # noqa: E402

NICE = {
    "mmr_diff": "rating gap (MMR)", "mmr": "own rating", "opp_mmr": "opponent rating",
    "race": "own race", "opp_race": "opponent race", "picked_random": "picked Random", "opp_random": "opponent picked Random",
    "map_name": "map", "region": "own region", "opp_region": "opponent region", "ping": "own ping",
    "opp_ping": "opponent ping", "ping_diff": "ping difference", "games_before": "own games played",
    "opp_games_before": "opponent games played", "streak": "own streak", "opp_streak": "opponent streak",
    "session_game": "own games this session", "opp_session_game": "opponent games this session",
    "days_since_last": "own days since last game", "opp_days_since_last": "opponent days since last game",
    "form20": "own recent form", "opp_form20": "opponent recent form", "race_games_before": "own games with this race",
    "opp_race_games_before": "opponent games with their race", "elo_diff": "our Elo gap", "elo": "own Elo (ours)",
    "opp_elo": "opponent Elo (ours)", "hour": "hour of day (UTC)",
}
STEPS = [
    ("Ratings only", ["mmr_diff", "mmr", "opp_mmr"]),
    ("+ races & map", ["race", "opp_race", "picked_random", "opp_random", "map_name"]),
    ("+ regions & ping", ["region", "opp_region", "ping", "opp_ping", "ping_diff", "hour"]),
    ("+ player history", ["games_before", "opp_games_before", "streak", "opp_streak", "session_game",
                          "opp_session_game", "days_since_last", "opp_days_since_last", "form20", "opp_form20",
                          "race_games_before", "opp_race_games_before", "elo", "opp_elo", "elo_diff"]),
]
CATS = ["race", "opp_race", "map_name", "region", "opp_region"]


def load(c):
    h = os.path.join(DATA, "history.parquet")
    r = os.path.join(DATA, "pre_ratings.parquet")
    # one row per match, from a randomly chosen side (the raw data always lists the winner first)
    return c.sql(f"""
        with d as (select * from duel where team = hash(match_id) % 2)
        select d.mid, d.start_time, d.won::int y, d.mmr, d.opp_mmr, d.mmr - d.opp_mmr mmr_diff, d.exp,
               d.race, d.opp_race, d.picked_random::int picked_random, d.opp_random::int opp_random, d.map_name,
               d.region, d.opp_region, d.ping, d.opp_ping, d.ping - d.opp_ping ping_diff,
               hour(d.start_time) as "hour",
               h1.games_before, h2.games_before opp_games_before, h1.streak, h2.streak opp_streak,
               h1.session_game, h2.session_game opp_session_game, h1.days_since_last,
               h2.days_since_last opp_days_since_last, h1.form20, h2.form20 opp_form20,
               h1.race_games_before, h2.race_games_before opp_race_games_before,
               case when d.won then r.elo_winner else r.elo_loser end elo,
               case when d.won then r.elo_loser else r.elo_winner end opp_elo
        from d
        join read_parquet('{h}') h1 on h1.mid = d.mid and h1.pid = d.pid
        join read_parquet('{h}') h2 on h2.mid = d.mid and h2.pid = d.opp_pid
        join read_parquet('{r}') r on r.mid = d.mid
        order by d.mid
    """).df()


def main():
    style()
    c = connect()
    t0 = time.time()
    df = load(c)
    df["elo_diff"] = df.elo - df.opp_elo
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
    va_cut = int(len(tr) * 0.9)
    results, feats, model = {}, [], None
    for name, add in STEPS:
        feats = feats + add
        params = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, max_bin=63,
                      feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=6)
        dtr = lgb.Dataset(tr[feats].iloc[:va_cut], tr.y.iloc[:va_cut], categorical_feature=[f for f in feats if f in CATS])
        dva = lgb.Dataset(tr[feats].iloc[va_cut:], tr.y.iloc[va_cut:], reference=dtr)
        model = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        p = model.predict(te[feats], num_iteration=model.best_iteration)
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        results[name] = {"accuracy": float(np.mean((p > 0.5) == te.y)),
                         "log_loss": float(-np.mean(te.y * np.log(pc) + (1 - te.y) * np.log(1 - pc))),
                         "rounds": int(model.best_iteration)}
        print(name, results[name], f"{time.time() - t0:.0f}s")
    e = te.exp.fillna(0.5).to_numpy()
    results_base = {"accuracy": float(np.mean((e > 0.5) == te.y)), "coin_flip": 0.5}
    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    imp = imp / imp.sum()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    names = ["Coin flip", "Higher MMR wins"] + list(results)
    acc = [0.5, results_base["accuracy"]] + [results[n]["accuracy"] for n in results]
    cols = ["#bbbbbb", "#d08c2b"] + ["#4a6fa5"] * len(results)
    y = np.arange(len(names))
    ax.barh(y, acc, color=cols)
    for yi, a in enumerate(acc):
        ax.annotate(f"{a:.1%}", (a, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=11,
                    fontweight="bold")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0.45, max(acc) + 0.05)
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    pct_axis(ax, "x")
    ax.set_xlabel("games where the model picked the winner (newest 20% of games)")
    ax.set_title("Adding information step by step", fontsize=13)
    ax = axes[1]
    top = imp.head(15)[::-1]
    group = {f: name for name, add in STEPS for f in add}
    gcol = {"Ratings only": "#d08c2b", "+ races & map": "#c8372d", "+ regions & ping": "#2c9a5b",
            "+ player history": "#4a6fa5"}
    ax.barh(range(len(top)), top, color=[gcol[group[f]] for f in top.index])
    ax.set_yticks(range(len(top)), [NICE.get(f, f) for f in top.index])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of the full model's predictive power")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k.replace("+ ", "")) for k, v in gcol.items()], loc="lower right")
    ax.set_title("What the full model relies on", fontsize=13)
    titled(fig, "Can we predict who wins?",
           "A machine-learning model (gradient-boosted trees) trained on older games, tested on the newest 20%. "
           "Left: accuracy as more information is added. Right: which inputs matter most in the full model.")
    save(fig, "20_predict_winner")
    save_result("predict", {"steps": results, "mmr_rule": results_base, "importance": imp.round(4).to_dict(),
                            "test_matches": int(len(te))})


if __name__ == "__main__":
    main()
