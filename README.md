# Warcraft III ladder statistics

What do 8.7 million ranked 1v1 games (May 2020 to December 2026), plus 670,000 4v4 and 470,000 2v2 games, tell us about Warcraft III: Reforged: race
balance over six years,
the effect of every patch, maps, heroes, rating systems, tilt, smurfs, ping, and whether a model can
predict the winner.

All games come from the public match history of [W3Champions](https://w3champions.com), the community
ladder for Warcraft III: Reforged. This project is not affiliated with W3Champions or Blizzard. Thanks to
the W3Champions team for running the ladder and keeping the match history open.

![Race balance over time with every patch marked](figures/02_balance_timeline.png)

## Figures

Every figure has a plain-language title and a "how to read this" line. **Findings and caveats in plain
language: [RESULTS.md](RESULTS.md).**

| | Figure | Question |
|---|---|---|
| 01 | [Overview](figures/01_overview.png) | How many games and players, month by month? |
| 02 | [Balance timeline](figures/02_balance_timeline.png) | Race win rates, race picks and game length over six years, with every patch and season |
| 03 | [Who beats whom](figures/03_who_beats_whom.png) | Every matchup, and whether balance differs for beginners and top players |
| 04 | [Matchups over time](figures/04_matchups_over_time.png) | When did the balance of each matchup shift, and was it a patch? |
| 05 | [Patch effects](figures/05_patch_effects.png) | Which patches really changed who wins? |
| 06 | [Game length](figures/06_game_length.png) | Which races win short games and which win long ones? |
| 07 | [Maps](figures/07_maps.png) | Which maps favour which race? |
| 08 | [Heroes](figures/08_heroes.png) | Which first hero works best, overall and against each race? (season 21 on) |
| 09 | [Regions](figures/09_regions.png) | Do Europe, China, Korea and others prefer different races? |
| 10 | [Race choice](figures/10_race_choice.png) | Do players stick to one race, and how do off-races and Random do? |
| 11 | [Ratings and prediction](figures/11_ratings_prediction.png) | What is a rating gap worth, and how well can anything predict the winner? |
| 12 | [Tilt, sessions, ping](figures/12_tilt_sessions_ping.png) | Do losing streaks, long sessions or a bad connection cost games? |
| 13 | [Smurfs](figures/13_smurfs.png) | How many new accounts win far too often? |
| 14 | [4v4](figures/14_4v4.png) | Which race and which first hero win most in random-team 4v4? |
| 15 | [2v2](figures/15_2v2.png) | Which race pairs win in random-team 2v2, and against which pairs? |

## How the numbers are made

- **Rating-corrected win rates.** The ladder pairs players of similar, but not equal, rating. For every
  game we compute the expected win chance from the MMR gap (a logistic curve fitted to the data) and report
  50% + average(actual − expected): the win rate a race would have against an equally rated opponent.
- **Mirror matches** (Orc vs Orc and so on) are left out of race win rates, since they are always 50%.
- **Games under 2 minutes** are left out (mostly disconnects and early leaves).
- **Uncertainty.** With about 9,000 games per race per week, a single week is only accurate to about
  ±1 percentage point. The figures show confidence bands or moving averages where that matters.
- **Patch effects** compare the 28 days before and after each balance patch, against how much the same
  numbers move between two ordinary 28-day windows without a patch. Patch dates are in
  [analysis/patches.csv](analysis/patches.csv), from the
  [Warcraft Wiki patch table](https://warcraft.wiki.gg/wiki/Warcraft_III_patch_information).
- **Prediction** trains on the older 80% of games and tests on the newest 20%, so the model never sees the
  future.

## Data caveats

- Heroes are recorded only from season 21 on. Before that, the match list leaves them empty.
- Countries are recorded only from season 22 on. Older games use the player's later country where known.
- Each race has its own MMR on W3Champions, so off-race results partly reflect the rating system.
- Ratings adapt after a patch, so a stronger race's rating-corrected win rate drifts back towards 50% over
  the following weeks. The first weeks after a patch show its effect best.

## Run it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3 download.py survey            # count matches per mode and season -> data/manifest.json
python3 download.py fetch --modes 1   # 1v1 games; resumable, skips pages already on disk
python3 download.py fetch --modes 4   # 4v4 games (for figure 14), about 250 MB
python3 download.py fetch --modes 2   # 2v2 games (for figure 15), about 90 MB
./run_all.sh                          # build the tables, run every analysis, write figures/ and results/
```

The download is slow on purpose. The API serves 100 matches per request in about 2.3 seconds. With
`--workers 8` (the maximum the script allows) the full 1v1 history takes about 9 hours and about 1.5 GB of
disk. **W3Champions is run by volunteers, so please don't hammer their server.** Download only what you
need, and consider asking the W3Champions team before large downloads.

`run_all.sh` takes about 25 minutes on 8 CPU cores and needs about 16 GB of free memory (most of it for the
prediction step). The steps:

| Step | What it does |
|---|---|
| `build.py` | raw pages → one parquet table per mode and season (`data/tables/`), 1v1, 2v2 and 4v4 |
| `analysis/prepare.py` | the 1v1 `duel` table (each game from both sides) and the fitted rating curve |
| `analysis/race_balance.py` | figures 01, 03, 04, 06, 07, 09 |
| `analysis/heroes.py` | figure 08 |
| `analysis/ratings.py` | our Elo and Glicko (numba-compiled) and the rating-gap curve, for figure 11 |
| `analysis/behaviour.py` | figures 10, 12, 13 |
| `analysis/patches.py` | figures 02, 05 |
| `analysis/team_4v4.py` | figure 14 (reads the 4v4 tables, needs `download.py fetch --modes 4`) |
| `analysis/team_2v2.py` | figure 15 (reads the 2v2 tables, needs `download.py fetch --modes 2`) |
| `analysis/race_mmr.py` | rating level per race: average MMR and the same player on different races (numbers only) |
| `analysis/features.py` | pre-game features: Glicko per account, race and matchup; the learned rating model; map, matchup and head-to-head records |
| `analysis/predict.py` | figure 11 (LightGBM). `--figure-only` redraws it from the saved results in seconds |

### API notes

From the open-source W3Champions backend (`w3champions/website-backend`, `MatchesController.cs`):
`GET https://website-backend.w3champions.com/api/matches?offset=&pageSize=(max 100)&gameMode=&season=`
returns `{matches, count}`, newest first. Seasons: `GET /api/ladder/seasons`. Game modes: 1 = 1v1,
2 = 2v2, 3 = 3v3, 4 = 4v4, 5 = FFA, 6 = 2v2 AT, 8 = 4v4 AT, 11 = 1v1 tournament. Race codes: 0 Random,
1 Human, 2 Orc, 4 Night Elf, 8 Undead. In the raw data the winner is always listed first, so the analyses
pick a random side where that matters.

Each match has mode, season, map, start and end time, duration, game server, and per player: race (and the
rolled race for Random), MMR before and after, won or lost, country, average ping, and heroes with their
final levels (from season 21 on). The per-match endpoint `GET /api/matches/{id}` has much more (units,
items, resources), but it is one request per match, so it only fits a sample.

## Why the data is not included

The downloaded data is not in this repository. It is about 1.5 GB, too big for GitHub. It also contains
player names (BattleTags) and countries, and W3Champions publishes no license for its data. The code here
can rebuild everything from the public API. An anonymised version (no names, no countries) may follow if
the W3Champions team agrees.

## License

Code: MIT. Figures and results: CC BY 4.0. See [LICENSE](LICENSE).
