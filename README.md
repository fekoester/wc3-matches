# Warcraft III ladder statistics

What do 8.7 million ranked 1v1 games (May 2020 to December 2026) tell us about Warcraft III: Reforged: race
balance over six years,
the effect of every patch, maps, heroes, rating systems, tilt, smurfs, ping, and whether a model can
predict the winner.

All games come from the public match history of [W3Champions](https://w3champions.com), the community
ladder for Warcraft III: Reforged. This project is not affiliated with W3Champions or Blizzard. Thanks to
the W3Champions team for running the ladder and keeping the match history open.

![Race balance over time with every patch marked](figures/21_patch_timeline.png)

## Figures

Every figure has a plain-language title and a "how to read this" line. **Findings and caveats in plain
language: [RESULTS.md](RESULTS.md).**

| | Figure | Question |
|---|---|---|
| 00 | [Overview](figures/00_overview.png) | How many games and players, month by month? |
| 01 | [Race popularity](figures/01_race_popularity.png) | Which races do people play, and how has that changed? |
| 02 | [Race win rates over time](figures/02_race_winrate_over_time.png) | Is any race stronger than the others? |
| 03 | [Matchup matrix](figures/03_matchup_matrix.png) | Who beats whom? |
| 04 | [Matchups over time](figures/04_matchups_over_time.png) | When did the balance of each matchup shift? |
| 05 | [Maps and matchups](figures/05_maps_matchups.png) | Which maps favour which race? |
| 06 | [Balance by skill](figures/06_balance_by_skill.png) | Is balance different for beginners and top players? |
| 07 | [Game length](figures/07_game_length.png) | Which races win short games and which win long ones? |
| 08 | [Random players](figures/08_random_players.png) | Do Random players do worse? |
| 09 | [Races by region](figures/09_race_by_region.png) | Do Europe, China, Korea and others prefer different races? |
| 10–12 | [Hero openers](figures/10_hero_openers.png), [vs race](figures/11_hero_opener_vs_race.png), [meta](figures/12_hero_meta_over_time.png) | Which first hero, and how the hero meta changed (from season 21 on) |
| 13 | [Rating gap](figures/13_rating_gap.png) | How much does a rating lead help? |
| 14 | [Rating systems](figures/14_rating_systems.png) | Does W3Champions' MMR, Elo or Glicko predict the winner best? |
| 15 | [Streaks and tilt](figures/15_streaks_tilt.png) | Do you play worse after a losing streak? |
| 16 | [Time and sessions](figures/16_time_and_sessions.png) | Does the hour of day or the number of games in a row matter? |
| 17 | [Ping](figures/17_ping.png) | How much does a worse connection cost? |
| 18 | [Race switching](figures/18_race_switching.png) | How much worse are players on their off-race? |
| 19 | [Smurfs](figures/19_smurfs.png) | How many new accounts win far too often? |
| 20 | [Predicting the winner](figures/20_predict_winner.png) | How well can machine learning predict who wins? |
| 21 | [Patch timeline](figures/21_patch_timeline.png) | Race win rates, picks and game length with every patch and season |
| 22 | [Patch effects](figures/22_patch_effects.png) | Which patches really changed who wins? |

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
| `build.py` | raw pages → one parquet table per mode and season (`data/tables/`) |
| `analysis/prepare.py` | the 1v1 `duel` table (each game from both sides) and the fitted rating curve |
| `analysis/race_balance.py` | figures 00–09 |
| `analysis/heroes.py` | figures 10–12 |
| `analysis/ratings.py` | figures 13–14 (Elo and Glicko, numba-compiled) |
| `analysis/behaviour.py` | figures 15–19 |
| `analysis/patches.py` | figures 21–22 |
| `analysis/features.py` | pre-game features: Glicko per account, race and matchup; the learned rating model; map, matchup and head-to-head records |
| `analysis/predict.py` | figure 20 (LightGBM) |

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
