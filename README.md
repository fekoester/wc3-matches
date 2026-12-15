# wc3-matches

A dataset of Warcraft III ladder matches, built from the public match API of
[W3Champions](https://w3champions.com), the community ladder for Warcraft III: Reforged.

There is no public Warcraft III game dataset (StarCraft has STARDATA and SC2EGSet), so this builds one.
It holds match **records**, not replays: replay files on W3Champions sit behind a captcha and a
rate limit, and their bulk replay export is admin-only (planned as paid, $0.02 per replay).

## What each match has

- mode, season, gateway, map, start/end time, duration, game server
- per player: race (and the race rolled when picking Random), MMR before and after, MMR gain,
  MMR quantile, won/lost, league/division/rank at the time, location, average ping
- heroes in the order they were picked, with their final levels (**only from season 21 on**; in older
  seasons the list endpoint leaves heroes empty)

The per-match endpoint `GET /api/matches/{id}` has much more: heroes for every season plus per-player
units produced/killed, largest army, heroes killed, items, XP, gold and lumber collected and upkeep lost.
But it is one request per match (~0.9 s), so it only fits a sample, not all ~10M matches.

## How to get the data back

The data is not in git (it can be downloaded again). Python 3 stdlib only for downloading;
pandas + pyarrow for building the tables.

```bash
python3 download.py survey            # count matches per mode and season -> data/manifest.json
python3 download.py fetch --modes 1   # 1v1 first; resumable, skips pages already on disk
python3 download.py fetch             # all standard modes (1v1, 2v2, 3v3, 4v4, FFA, 2v2 AT, 4v4 AT, 1v1 tournament)
python3 build.py                      # -> data/matches.parquet, data/players.parquet
```

Raw pages land in `data/raw/gm{mode}/s{season}/off{offset}.json.gz` (100 matches each, as the API
returned them). The API serves 100 matches per request in about 2.3 s, and requests run in parallel
(`--workers`, default 2). At 8 workers each request slows only to ~2.7 s, so 8 is what we use
(`fetch --modes 1 --workers 8`): ~3 pages/s, the full 1v1 history (~9.5M matches) in about 9 hours.
It is a community server, so don't go much higher.

API notes (from the open-source backend, `w3champions/website-backend`, `MatchesController.cs`):
`GET https://website-backend.w3champions.com/api/matches?offset=&pageSize=(max 100)&gameMode=&season=`
returns `{matches, count}`, newest first. Seasons: `GET /api/ladder/seasons`. Game modes: 1 = 1v1,
2 = 2v2, 3 = 3v3, 4 = 4v4, 5 = FFA, 6 = 2v2 AT, 8 = 4v4 AT, 11 = 1v1 tournament, 100+ = fun modes.
Race codes: 0 Random, 1 Human, 2 Orc, 4 Night Elf, 8 Undead. Some players hide their MMR, so it can be null.

The live season keeps growing while you download, so its pages shift; `build.py` drops duplicates by
match id, and a later rerun of `fetch` for that season picks up the rest.

## Status and results

See [RESULTS.md](RESULTS.md) once the download is done.
