"""Shared setup for the analyses: the 1v1 'duel' table, the MMR-based expected win, plot style.

Every 1v1 match appears twice in the duel table, once from each player's side:
    race, mmr, won, ...  (this player)    opp_race, opp_mmr, ... (the opponent)

Fair win rates: the ladder pairs players of similar MMR, but not equal. A player rated 100 higher is
expected to win more often. For every game we compute the expected win chance from the MMR gap
(logistic curve fitted to the data), and report an *MMR-adjusted win rate* = 50% + mean(actual - expected).
That is the win rate a race would have against an equally rated opponent.
"""
import json
import math
import os

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
DB = os.path.join(DATA, "duel.duckdb")
MIN_DURATION = 120  # games shorter than 2 minutes are mostly disconnects and early leaves

RACES = ["Human", "Orc", "NightElf", "Undead"]
RACE_LABEL = {"Human": "Human", "Orc": "Orc", "NightElf": "Night Elf", "Undead": "Undead", "Random": "Random"}
RACE_COLOR = {"Human": "#2f6db5", "Orc": "#c8372d", "NightElf": "#7b4fb3", "Undead": "#2c9a5b", "Random": "#8c8c8c"}
MATCHUPS = [(a, b) for i, a in enumerate(RACES) for b in RACES[i + 1:]]  # 6 non-mirror matchups

REGION = {}
for cc in "CN HK TW MO".split():
    REGION[cc] = "China"
REGION["KR"] = "Korea"
for cc in ("DE FR GB NL BE ES IT PT SE NO DK FI AT CH IE PL CZ SK HU RO BG GR HR RS SI LT LV EE LU IS BA ME MK AL "
           "CY MT").split():
    REGION[cc] = "Europe"
for cc in "RU UA BY KZ UZ MD GE AM AZ KG TJ TM".split():
    REGION[cc] = "Russia / CIS"
for cc in "US CA".split():
    REGION[cc] = "North America"
for cc in "BR AR PE CL CO MX VE UY EC BO PY CR PA GT DO HN SV NI CU PR".split():
    REGION[cc] = "Latin America"
REGIONS = ["Europe", "Russia / CIS", "China", "Korea", "North America", "Latin America", "Other"]
# rough UTC offset per region for 'local time' plots (no daylight saving)
REGION_UTC = {"Europe": 1, "Russia / CIS": 3, "China": 8, "Korea": 9}


def mem_limit_gb(cap=10, floor=4):
    """Half of the memory that is free right now (the machine is shared with training jobs), between floor and cap."""
    try:
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2 ** 20
    except (OSError, StopIteration):
        return floor
    return int(max(floor, min(cap, avail / 2)))


def connect(read_only=True):
    if not os.path.exists(DB):
        raise SystemExit("run analysis/prepare.py first")
    c = duckdb.connect(DB, read_only=read_only)
    c.sql("SET threads TO 4")
    c.sql("SET TimeZone = 'UTC'")
    c.sql("SET memory_limit = '6GB'")
    return c


def params():
    return json.load(open(os.path.join(RES, "params.json")))


def save_result(name, obj):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"{name}.json")
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def expected(diff, k):
    return 1.0 / (1.0 + np.exp(-k * np.asarray(diff, dtype=float)))


# ---------------------------------------------------------------- plotting

def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "font.family": "DejaVu Sans", "axes.edgecolor": "#888888",
        "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#333333",
    })


def titled(fig, title, subtitle=None, source=True):
    """Big plain-language title and a short 'how to read this' subtitle above the plot.
    Positions are in inches from the top, so the header looks the same on every figure size."""
    import textwrap
    w, h = fig.get_size_inches()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=16, fontweight="bold")
    lines = 0
    if subtitle:
        wrapped = textwrap.fill(subtitle, width=int(w * 12.5))
        lines = wrapped.count("\n") + 1
        fig.text(0.01, 1 - 0.55 / h, wrapped, ha="left", va="top", fontsize=10.5, color="#555555")
    fig._header_in = 0.65 + 0.19 * lines
    if source:
        fig.text(0.99, 0.005, "Data: W3Champions 1v1 ladder, public match API", ha="right", va="bottom",
                 fontsize=8, color="#999999")


def save(fig, name, top=None):
    os.makedirs(FIG, exist_ok=True)
    h = fig.get_size_inches()[1]
    top = 1 - getattr(fig, "_header_in", 0.9) / h - 0.01
    fig.tight_layout(rect=(0, 0.02, 1, top))
    path = os.path.join(FIG, f"{name}.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)
    return path


class _PctFormatter:
    """Percent tick labels with as few decimals as needed so that every tick label is exact (no '50%, 50%')."""

    def __new__(cls, decimals=None):
        from matplotlib.ticker import Formatter

        class F(Formatter):
            def set_locs(self, locs):
                super().set_locs(locs)
                self.d = decimals
                if self.d is None:
                    self.d = next((d for d in range(4) if all(abs(round(v * 100, d) - v * 100) < 1e-6 for v in locs)), 1)

            def __call__(self, v, pos=None):
                return f"{v * 100:.{getattr(self, 'd', 0) or 0}f}%"
        return F()


def pct_axis(ax, axis="y", decimals=None):
    """Format an axis holding fractions as percent. decimals=None picks the fewest exact decimals."""
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(_PctFormatter(decimals))


def fifty(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0.5, color="#333333", lw=1, ls="--", alpha=0.6, zorder=1)


def ci(n, p=0.5):
    """95% half-width of a win rate over n games."""
    return 1.96 * np.sqrt(p * (1 - p) / np.maximum(n, 1))


def season_ticks(ax, c, y=0.0):
    """Mark season starts along the bottom of a time axis."""
    s = c.sql("select season, min(start_time) t from duel group by 1 order by 1").df()
    for _, r in s.iterrows():
        ax.axvline(r.t, color="#cccccc", lw=0.6, zorder=0)
    return s


def human_int(n):
    n = float(n)
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.1f}{unit}".replace(".0", "")
    return f"{n:.0f}"


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))
