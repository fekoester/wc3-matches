#!/usr/bin/env python3
"""Did Blizzard's patches change the game? Two figures:

02  timeline: weekly race win rates, race popularity and game length, with every patch marked
05  before/after: change in each race's and matchup's win rate in the 4 weeks after each balance patch
    versus the 4 weeks before, compared with how much the numbers drift on ordinary days without a patch

Patch dates are in analysis/patches.csv (from the Warcraft Wiki patch table).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MATCHUPS, RACE_COLOR, RACE_LABEL, RACES, connect, fifty, pct_axis, plt, save,  # noqa: E402
                    save_result, style, titled)

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = 28   # days compared before and after a patch
SKIP = 2      # days right after a patch left out (servers and the ladder catch up)
MIN_DAYS = 10
OUT = {}


def load_patches(first, last):
    p = pd.read_csv(os.path.join(HERE, "patches.csv"), parse_dates=["date"])
    p["date"] = p.date.dt.tz_localize("UTC")
    return p[(p.date >= first) & (p.date <= last)].reset_index(drop=True)


def daily(c):
    """Per-day sums, so any window can be added up quickly. s = sum(won - expected) over non-mirror games."""
    race = c.sql("""select start_time::date d, race, count(*) n, sum(won::int - exp) s from duel
                    where exp is not null and race <> opp_race group by all""").df()
    mu = c.sql("""select start_time::date d, race, opp_race, count(*) n, sum(won::int - exp) s from duel
                  where exp is not null and race <> opp_race group by all""").df()
    pick = c.sql("""select start_time::date d, case when picked_random then 'Random' else race end r, count(*) n
                    from duel group by all""").df()
    length = c.sql("""select date_trunc('week', start_time) w, median(duration_s) / 60 m, count(*) n
                      from duel where team = 0 group by 1 order by 1""").df()
    days = pd.date_range(race.d.min(), race.d.max(), freq="D")

    def grid(df, keys):
        out = {}
        for k, g in df.groupby(keys):
            g = g.set_index(pd.to_datetime(g.d)).reindex(days)
            out[k if isinstance(k, str) or len(k) > 1 else k[0]] = g[["n", "s"]].fillna(0) if "s" in g else g[["n"]].fillna(0)
        return out
    races = grid(race, ["race"])
    mus = {(a, b): grid(mu[(mu.race == a) & (mu.opp_race == b)], ["race"])[a] for a, b in MATCHUPS}
    picks = grid(pick, ["r"])
    return days, races, mus, picks, length


def window_rate(cs_n, cs_s, i0, i1):
    """Win rate over days [i0, i1) from cumulative sums; returns (rate, n)."""
    n = cs_n[i1] - cs_n[i0]
    return (0.5 + (cs_s[i1] - cs_s[i0]) / n if n > 0 else np.nan), n


def before_after(days, series, patches):
    """For each patch: win rate in the WINDOW days before vs the WINDOW days after (cut at neighbouring patches).
    Also the same difference for every ordinary day (no patch within WINDOW+SKIP days): the normal drift."""
    t = days.tz_localize("UTC")
    cs = {k: (np.r_[0, v.n.cumsum().to_numpy()], np.r_[0, v.s.cumsum().to_numpy()]) for k, v in series.items()}
    pidx = [int(np.searchsorted(t, d)) for d in patches.date]
    allp = sorted(set(pidx))
    rows = []
    for (_, p), i in zip(patches.iterrows(), pidx):
        prev = max([j for j in allp if j < i], default=-10 ** 9)
        nxt = min([j for j in allp if j > i], default=10 ** 9)
        b0, b1 = max(0, i - WINDOW, prev + SKIP), i
        a0, a1 = i + SKIP, min(len(t), i + SKIP + WINDOW, nxt)
        if b1 - b0 < MIN_DAYS or a1 - a0 < MIN_DAYS:
            continue
        r = {"version": p.version, "date": p.date, "kind": p.kind, "days_before": b1 - b0, "days_after": a1 - a0,
             "from": t[b0], "to": t[a1 - 1]}
        for k, (cn, cs_) in cs.items():
            rb, nb = window_rate(cn, cs_, b0, b1)
            ra, na = window_rate(cn, cs_, a0, a1)
            r[k] = (ra - rb, np.sqrt(0.25 / max(nb, 1) + 0.25 / max(na, 1)), rb, ra)
        rows.append(r)
    # ordinary days: same windows, far from any patch
    drift = {k: [] for k in cs}
    for i in range(WINDOW, len(t) - WINDOW - SKIP):
        if any(abs(i - j) <= WINDOW + SKIP for j in allp):
            continue
        for k, (cn, cs_) in cs.items():
            rb, _ = window_rate(cn, cs_, i - WINDOW, i)
            ra, _ = window_rate(cn, cs_, i + SKIP, i + SKIP + WINDOW)
            drift[k].append(abs(ra - rb))
    drift95 = {k: float(np.nanpercentile(v, 95)) if v else np.nan for k, v in drift.items()}
    return rows, drift95, sum(len(v) for v in drift.values()) // max(len(drift), 1)


def patch_lines(ax, patches, label=False):
    for _, p in patches.iterrows():
        style_ = {"balance": dict(color="#e0a000", lw=1.4, ls="-"), "major": dict(color="#b8336a", lw=2.2, ls="-"),
                  "other": dict(color="#999999", lw=1.2, ls=":")}[p.kind]
        ax.axvline(p.date, zorder=1, alpha=0.85, **style_)
        if label:
            ax.text(p.date, 1.01, p.version, transform=ax.get_xaxis_transform(), rotation=90, ha="center",
                    va="bottom", fontsize=8.5, color=style_["color"] if p.kind != "other" else "#888888",
                    fontweight="bold" if p.kind == "major" else "normal")


SMOOTH = 4  # weeks in the moving average


def segment_ids(index, patches, seasons):
    """Number each week by the period (between balance patches and season starts) it lies in, so smoothing never
    mixes two patches or two seasons."""
    big = np.sort(np.concatenate([patches[patches.kind.isin(["balance", "major"])].date.to_numpy(),
                                  seasons.to_numpy()]))
    mid = index.tz_localize("UTC") + pd.Timedelta(days=3.5) if index.tz is None else index + pd.Timedelta(days=3.5)
    return np.searchsorted(big, mid.to_numpy())


def smooth_sum(df, seg):
    """Centred moving sum over SMOOTH weeks, restarted at every patch."""
    return df.groupby(seg, group_keys=False).apply(
        lambda g: g.rolling(SMOOTH, center=True, min_periods=1).sum())


def season_bands(axes, s, end):
    edges = list(s.t) + [end]
    for i, r in s.iterrows():
        for a in axes:
            if i % 2 == 0:
                a.axvspan(edges[i], edges[i + 1], color="#f1f1f1", zorder=0, lw=0)
        mid = edges[i] + (edges[i + 1] - edges[i]) / 2
        for a in (axes[0], axes[2]):
            a.text(mid, 0.015, f"S{r.season}", transform=a.get_xaxis_transform(), ha="center", va="bottom",
                   fontsize=8.5, color="#888888", bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))


def timeline(c, days, races, picks, length, patches):
    week = lambda df: df.resample("W-MON", label="left", closed="left").sum()  # noqa: E731
    fig, axes = plt.subplots(3, 1, figsize=(16, 12.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.1, 0.8]})
    s = c.sql("select season, min(start_time) t from duel group by 1 order by 1").df()
    season_bands(axes, s, pd.Timestamp(days[-1]).tz_localize("UTC"))
    starts = pd.to_datetime(s.t.iloc[1:], utc=True)
    ax = axes[0]
    for r in RACES:
        w = week(races[r])
        w = w[w.n >= 2000]
        sm = smooth_sum(w, segment_ids(w.index, patches, starts))
        x = w.index.tz_localize("UTC")
        ax.plot(x, 0.5 + w.s / w.n, color=RACE_COLOR[r], lw=0.8, alpha=0.25)
        ax.plot(x, 0.5 + sm.s / sm.n, color=RACE_COLOR[r], lw=2.3, label=RACE_LABEL[r])
    fifty(ax)
    ax.set_ylim(0.46, 0.54)
    pct_axis(ax)
    ax.set_ylabel("win rate vs other races\n(rating-corrected)")
    ax.legend(loc="upper left", ncol=4)
    patch_lines(ax, patches, label=True)
    ax = axes[1]
    wk = {r: week(picks[r]).n for r in RACES + ["Random"]}
    tot = sum(wk.values())
    seg = segment_ids(tot.index, patches, starts)
    tot_s = smooth_sum(tot.to_frame("n"), seg).n
    for r in RACES + ["Random"]:
        x = tot.index.tz_localize("UTC")
        ax.plot(x, wk[r] / tot, color=RACE_COLOR[r], lw=0.8, alpha=0.25)
        ax.plot(x, smooth_sum(wk[r].to_frame("n"), seg).n / tot_s, color=RACE_COLOR[r], lw=2.3,
                label=RACE_LABEL[r])
    pct_axis(ax)
    ax.set_ylabel("share of players picking it")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.03)
    ax.legend(loc="upper left", ncol=5)
    patch_lines(ax, patches)
    ax = axes[2]
    lg = length[length.n >= 2000].set_index("w")
    seg = segment_ids(lg.index, patches, starts)
    sm = lg.m.groupby(seg, group_keys=False).apply(lambda g: g.rolling(SMOOTH, center=True, min_periods=1).mean())
    ax.plot(lg.index, lg.m, color="#333333", lw=0.8, alpha=0.3)
    ax.plot(lg.index, sm, color="#333333", lw=2.3)
    ax.set_ylabel("median game length\n(minutes)")
    patch_lines(ax, patches)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    axes[2].legend(handles=[Line2D([], [], color="#e0a000", lw=1.4, label="balance patch"),
                            Line2D([], [], color="#b8336a", lw=2.2, label="major update"),
                            Line2D([], [], color="#999999", lw=1.2, ls=":", label="other patch"),
                            Patch(color="#e4e4e4", label="ladder seasons S11, S12, ... (shaded every other)")],
                   loc="upper left", ncol=4, fontsize=9)
    titled(fig, "The game over time, with every Warcraft III patch and ladder season marked",
           f"Thick lines: {SMOOTH}-week moving average, restarted at every patch and season start so jumps stay sharp; thin lines: "
           "single weeks. Top: how often each race beats the other races, corrected for the rating gap (one week "
           "alone is only accurate to about ±1 point). Middle: how many players pick each race. Bottom: typical "
           "game length. Vertical lines: patches (yellow: balance changes, red: big updates). Grey bands: seasons.")
    save(fig, "02_balance_timeline")


def effects(rows, seasons, races_drift, mu_drift):
    if not rows:
        return
    cols_r = RACES
    cols_m = MATCHUPS
    sel = [r for r in rows if r["kind"] in ("balance", "major")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 1.2 + 0.55 * len(sel) + 2.0), gridspec_kw={"width_ratios": [4, 6.6]})
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(0, -0.04, 0.04)
    out = []
    for ax, cols, dr, head in ((axes[0], cols_r, races_drift, "Each race vs the other races"),
                               (axes[1], cols_m, mu_drift, "Each matchup (first race's win rate)")):
        m = np.array([[r[k][0] for k in cols] for r in sel])
        ax.imshow(m, cmap="RdBu", norm=norm, aspect="auto")
        for i, r in enumerate(sel):
            for j, k in enumerate(cols):
                d, se, _, _ = r[k]
                big = abs(d) > dr[k] and abs(d) > 2 * se
                ax.text(j, i, f"{d * 100:+.1f}", ha="center", va="center", fontsize=10.5 if big else 9,
                        fontweight="bold" if big else "normal", color="#111111" if big else "#666666")
                if big:
                    ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, lw=1.6, ec="#111111"))
        mark = ["  †" if any(r["from"] < t <= r["to"] for t in seasons) else "" for r in sel]
        ax.set_yticks(range(len(sel)), [f"{r['version']}  ({r['date']:%b %Y}){m}" for r, m in zip(sel, mark)])
        lab = [RACE_LABEL[k] for k in cols] if cols is cols_r else [f"{RACE_LABEL[a]}\nvs {RACE_LABEL[b]}" for a, b in cols]
        ax.set_xticks(range(len(cols)), lab)
        ax.xaxis.tick_top()
        ax.grid(False)
        ax.set_title(head, fontsize=13, pad=40)
        for j, k in enumerate(cols):
            ax.text(j, len(sel) - 0.35, f"normal ±{dr[k] * 100:.1f}", ha="center", va="top", fontsize=8,
                    color="#888888")
        ax.set_ylim(len(sel) - 0.1, -0.5)
    axes[1].set_yticklabels([])
    titled(fig, "Did the patches change who wins?",
           f"Change in win rate (percentage points, rating-corrected) between the {WINDOW} days before and the "
           f"{WINDOW} days after each balance patch (blue: the race got stronger, red: weaker). Framed and bold: "
           f"bigger than 95% of the swings seen between two ordinary {WINDOW}-day windows without a patch "
           f"(the 'normal' value under each column) and clearly beyond chance. The rating system adapts, so the "
           f"first weeks after a patch show its effect best. †: a new ladder season (new map pool, reset ratings) also "
           f"started inside this window, so part of the change may come from that.")
    save(fig, "05_patch_effects")


def changepoints_vs_patches(c, patches):
    """Do the balance shifts that race_balance.py finds automatically (figure 04) fall near patches?"""
    from race_balance import changepoints
    df = c.sql("""select date_trunc('month', start_time) mo, race, opp_race, count(*) n,
                         0.5 + avg(won::int - exp) adj from duel where exp is not null and race <> opp_race
                  group by all having count(*) >= 1000 order by 1""").df()
    big = patches[patches.kind.isin(["balance", "major"])].date
    res, months = [], sorted(df.mo.unique())
    for a, b in MATCHUPS:
        d = df[(df.race == a) & (df.opp_race == b)].sort_values("mo").reset_index(drop=True)
        for i in changepoints(d.adj, d.n):
            t = d.mo[i]
            gap = min(abs((t - p).days) for p in big) if len(big) else None
            res.append({"matchup": f"{a} vs {b}", "month": str(t)[:7], "days_to_nearest_patch": gap})
    near = [r for r in res if r["days_to_nearest_patch"] is not None and r["days_to_nearest_patch"] <= 45]
    chance = np.mean([min(abs((pd.Timestamp(m) - p).days) for p in big) <= 45 for m in months]) if len(big) else None
    OUT["changepoints"] = {"shifts": res, "within_45_days_of_patch": len(near), "total": len(res),
                           "share_of_months_within_45_days": round(float(chance), 3) if chance is not None else None}
    print(f"automatic balance shifts near a patch: {len(near)} of {len(res)} "
          f"(a random month would be near one {chance:.0%} of the time)")


def main():
    style()
    c = connect()
    first, last = c.sql("select min(start_time), max(start_time) from duel").fetchone()
    patches = load_patches(pd.Timestamp(first).tz_convert("UTC"), pd.Timestamp(last).tz_convert("UTC"))
    days, races, mus, picks, length = daily(c)
    timeline(c, days, races, picks, length, patches)
    rows_r, dr_r, n_ord = before_after(days, races, patches)
    rows_m, dr_m, _ = before_after(days, mus, patches)
    for r, rm in zip(rows_r, rows_m):
        r.update({k: v for k, v in rm.items() if isinstance(k, tuple)})
    seasons = list(c.sql("select min(start_time) t from duel group by season order by 1").df().t.iloc[1:])
    effects(rows_r, seasons, dr_r, dr_m)
    OUT["patch_effects"] = [
        {"version": r["version"], "date": str(r["date"])[:10], "kind": r["kind"],
         **{(k if isinstance(k, str) else f"{k[0]} vs {k[1]}"): {"change": round(r[k][0], 4), "se": round(r[k][1], 4),
                                                                   "before": round(r[k][2], 4), "after": round(r[k][3], 4)}
            for k in list(RACES) + list(MATCHUPS)}} for r in rows_r]
    OUT["normal_drift_95"] = {**{k: round(v, 4) for k, v in dr_r.items()},
                              **{f"{a} vs {b}": round(v, 4) for (a, b), v in dr_m.items()}}
    changepoints_vs_patches(c, patches)
    save_result("patches", OUT)


if __name__ == "__main__":
    main()
