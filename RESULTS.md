# Results

8,685,660 ranked 1v1 games by 76,315 players on W3Champions, 2 May 2020 to 15 December 2026.
Games under 2 minutes are left out. All win rates are **rating-corrected** unless said otherwise: the win
rate a race (or player) would have against an equally rated opponent. See the [README](README.md) for how.

Numbers are rounded. "Clearly" means bigger than the statistical noise; small differences (under about
1 percentage point) are often within it.

## Race balance

- **Over six years the four races are almost perfectly balanced.** All-time rating-corrected win rates:
  Human 49.95%, Orc 50.0%, Night Elf 49.9%, Undead 50.1% ([fig 02](figures/02_balance_timeline.png)).
  This is partly by design: the rating system pushes everyone towards 50%, so a race that is too strong
  gets higher ratings, and the correction shows only what the ratings have not yet caught up with.
- **The ratings themselves: Night Elf players are rated highest, but not because of the race.** Since
  win rates drift to 50%, another way to look at balance is the rating level per race (W3Champions keeps a
  separate MMR per race). Averaged over players, Night Elf is 37 MMR above the average and Orc 26 below, and
  Night Elf makes up 33% of the top 2% while it is 24% of all players. But the same players, compared on
  their own two races in the same season (11,000 player-seasons, corrected for which is their main race),
  show almost no Night Elf effect. That gap is who plays Night Elf, not the race. What the same-player
  comparison does show: in seasons 21–25 the same player is rated about 21 MMR higher on Orc and 21 lower
  on Undead than on average. 20 MMR is worth about 53% to 47%. Earlier seasons show smaller, different
  effects (seasons 0–10: Undead +12). Off-races are rated 70–80 MMR below the main race.
- **Matchups are within 48.9% and 51.1% all-time** ([fig 03](figures/03_who_beats_whom.png)). The most
  lopsided: Orc beats Undead 51.1%, Undead beats Night Elf 50.8%, Human beats Undead 50.6%.
- **Matchups move in phases, not smoothly** ([fig 04](figures/04_matchups_over_time.png)). Examples:
  Orc vs Night Elf was 48.4% until January 2023, then 50.7%. Human vs Orc went from 49.4% to 51.6% in
  January 2023. Night Elf vs Undead sat at 48.4% for four years (2021–2025).
- **Popularity:** Orc 27%, Human 24%, Night Elf 23%, Undead 17%, Random 9% in the last month
  ([fig 02](figures/02_balance_timeline.png)). Undead has been the least played race all along.
- **Skill level barely matters for balance** ([fig 03](figures/03_who_beats_whom.png)). Human is slightly
  weaker under 1000 MMR (49.4%); Undead and Night Elf are slightly stronger above 2200 MMR. At the top,
  Night Elf vs Undead is 48.6% (only 3% of games are at that level).
- **Game length matters a lot** ([fig 06](figures/06_game_length.png)). The biggest effects of the whole
  project:
  - Orc beats Night Elf 60% in games of 2–6 minutes, but only 44% at 14–18 minutes.
  - Human loses 60% of very short games against Orc, but wins 53% at 10–18 minutes.
  - Night Elf vs Undead flips from 43% in short games to 55% in games over 30 minutes.

  Short games are mostly early aggression or early leaves, so this says which race wins *when* a game
  ends early, not that a race should rush.

## Patches

- **The patches show up.** The algorithm that looks for sudden shifts in each matchup knows nothing about
  patches. Still, 11 of the 15 shifts it found fall within 45 days of a patch, compared with 51% expected by
  chance ([fig 02](figures/02_balance_timeline.png), [fig 05](figures/05_patch_effects.png)).
- **The biggest single patch effect:** 2.0.2 (April 2025). Night Elf +2.1 points, Human −1.5 points, and
  Orc vs Night Elf −3.1 points in the 28 days after it.
- Other clear ones:
  - 1.32.6 (June 2020): Human vs Undead −3.5 points.
  - 1.35.0 (January 2023): Human vs Night Elf −3.1, Human vs Orc +2.0.
  - 1.36.1 (November 2023): Human +1.5.
  - 2.0.3a (September 2025): Night Elf vs Undead +2.5.
  - 3.0.0 (September 2026): Human vs Undead +2.6.
- **Many patches show nothing beyond normal week-to-week drift.** A typical race moves by up to about
  ±0.9 points between two ordinary 28-day windows.
- **Game length:** the median game dropped by about 1.5 minutes in early 2025, a few months after the 2.0
  update, then slowly grew back. It is now at its longest (about 16 minutes).

## Maps

- Most maps are within 48–52% for every matchup ([fig 07](figures/07_maps.png)).
- The extremes, all with fewer games:
  - Lost Temple LV favours Human against Orc and Night Elf (56%).
  - Eversong favours Undead against Night Elf (56%).
  - Secret Valley 2.0 favours Orc against Undead (55%).
  - Terenas Stand favours Human against Night Elf (55%).
- Among the big maps, Twisted Meadows, Tidehunters, Northern Isles and Echo Isles 2.0 give Undead about
  53% against Night Elf.

## Heroes (season 21 on)

- **One hero dominates each race's opener** ([fig 08](figures/08_heroes.png)): Archmage 65% of Human
  games, Demon Hunter 59%, Blademaster 52%, Death Knight 51%.
- **Crypt Lord first is the standout:** 24% of Undead games, 54.2% wins overall, and 56% against Orc
  ([fig 08](figures/08_heroes.png)).
- **Openers that lose:** Blood Mage (44%), Shadow Hunter (46%), and Paladin against Night Elf (44%).
- The meta has been very stable over seasons 21–25 ([fig 08](figures/08_heroes.png)). The
  only clear trend: Undead players open Crypt Lord less (30% → 21%) and Lich more.

## Ratings and predicting the winner

All on the newest 20% of games (1.7 million), using only what is known before the game starts
([fig 11](figures/11_ratings_prediction.png)).

- **A rating gap of 100 MMR means a 65% win chance**, 200 means 78%, 300 means 87%. But half of all
  games have a gap under 27 points, so most games are close.

| Method | Picks the winner |
|---|---|
| Higher W3Champions MMR wins | 56.4% |
| Our Elo, replayed from scratch | 55.9% |
| Our Glicko, replayed from scratch | 58.1% |
| Learned rating model | 60.5% |
| Machine learning (LightGBM) with all features | **62.2%** |

- **Glicko beats MMR and Elo** because it tracks how certain each rating is, so new and returning players
  move faster.
- **The learned rating model does most of the work.** It learns a strength for each player overall, per
  race and per matchup, plus general matchup and map effects. Like Elo it updates after every game. It
  accounts for about half of the full model's predictive power.
- **Map, region and ping add almost nothing** once the model knows each player's strength on their race.
  Recent form and rating trend add 0.4 points.
- **62% is about as far as pre-game data goes.** Most games are between evenly matched players, so the
  rest is decided in the game itself.

## Player behaviour

- **Losing streaks: the next game goes worse** ([fig 12](figures/12_tilt_sessions_ping.png)). After 6+ losses
  in a row, players win only 41.6% of the next game, against what their rating predicts. After 6+ wins
  they win 54.6%.

  Part of this is not tilt but rating lag: a player who is really getting worse (or better) loses (or
  wins) streaks, and the rating follows only slowly.
- **Players keep queuing after losses:** 74% start another game within 30 minutes after a loss, versus
  64% after a win.
- **Longer sessions go slightly better** ([fig 12](figures/12_tilt_sessions_ping.png)). The first game of a
  session is at 49.4%, and games 7 and later at about 50.9%. Players warm up, or stop when they're not
  playing well.
- **Time of day:** European players are weakest around 5–9 in the morning (49.0–49.7%). Korean and Chinese
  players do better than their ratings at all hours (51–52%). This is likely a rating-pool effect
  (players from different regions meet less often), not a real strength difference.
- **Ping** ([fig 12](figures/12_tilt_sessions_ping.png)): a connection over 100 ms worse than the opponent's costs
  about 1.7 points (48.3%). 100 ms better gives 51.7%.
- **Race loyalty** ([fig 10](figures/10_race_choice.png)): 57% of players with 50+ games play their main
  race in 95% or more of their games. Off-race games go slightly worse (49.4% versus 50.5%). Each race has
  its own MMR on W3Champions, so some of this is the separate rating, not the player.
- **Random** ([fig 10](figures/10_race_choice.png)): Random games go 50.5%, chosen races 49.9%.
  Random Orc wins 53.1% and Random Night Elf only 48.2%. The likely reason is that Random has its own
  rating, which is an average over all four races.
- **Smurfs** ([fig 13](figures/13_smurfs.png)): 598 new accounts won 16+ of their first 20 games. If
  results followed ratings, about 268 would. So about 330 accounts (1% of new accounts) look like
  experienced players on a fresh account. The share peaked in 2023–2024 (up to 6–7% of new accounts in
  some months).

## 4v4

655,000 random-team 4v4 games, seasons 1–25 ([fig 14](figures/14_4v4.png)). Win rates are per player,
corrected for the gap in team-average MMR. Matchmaking keeps that gap small (median 3 MMR), so raw and
corrected numbers are almost the same.

- **Orc is clearly the strongest 4v4 race, and has been since season 4.** Orc players win 51.6%, Human
  49.7%, Undead 49.6%, Night Elf 48.3%. Orc is above 51% in every season from 4 to 25, Night Elf below 49% in
  almost every one. Same picture at every skill level.
- **Each Orc on a team adds about 1.9 points** to its win chance compared with an average race; each Night
  Elf costs about 1.5. A team with no Orc wins 45.9%, one Orc 50.8%, two Orcs 52.7%. More than two does not
  help further (four Orcs: 46.9%, few games), so a mix with Orcs in it does best.
- **Random players show it is the race, not the players.** In 4v4 a player has one MMR for all races, and a
  Random player gets whatever race they roll. The same pool of players wins 53.2% when they roll Orc and
  47.0% when they roll Night Elf.
- **First hero** (season 21 on): Blademaster 52.6%, Tauren Chieftain 52.3%, Far Seer 51.4% lead; every
  common Orc opener except Shadow Hunter is above 50%. At the bottom: Blood Mage 45.1%, Demon Hunter 47.2%,
  Mountain King 47.5%. The data has the hero but not its spells, so it can't tell whether Blademaster's strength
  is Mirror Image or Wind Walk.

## 2v2

393,000 random-team 2v2 games, seasons 1–25 ([fig 15](figures/15_2v2.png)). Random players count as the race
they rolled; games with a Random player whose roll is not recorded are left out. Win rates are corrected for
the gap in team-average MMR, and a pair's win rate leaves out games against the same pair.

- **Human + Orc is the best pair (52.8%), Night Elf + Night Elf the worst (46.4%).** Then Orc + Night Elf
  51.0%, Orc + Orc 50.6%, Orc + Undead 50.0%, Human + Night Elf 49.7%, Night Elf + Undead 49.7%,
  Undead + Undead 48.7%, Human + Undead 48.6%, Human + Human 47.8%.
- **Every pair with an Orc is at 50% or better.** Same-race pairs do badly, except Orc + Orc.
- **The biggest single pairing:** Human + Orc beats Human + Human and Night Elf + Night Elf 56% of the time.
- **Stable over time.** Human + Orc is first and Human + Human near the bottom in seasons 1–10, 11–20 and
  21–25 alike. Most 2v2 games are from the early seasons; seasons 21–25 have only about 14,000.

## Caveats

- **Rating-corrected numbers depend on the rating system.** W3Champions keeps a separate MMR per race and
  for Random. Ratings also adapt after a patch, so a patch's effect fades over the following weeks.
- **Heroes are recorded from season 21 on**; countries from season 22 on. Older games use the player's
  later country where known (56% of player-games have a country).
- **Random was not recorded before about December 2020.** Random players appear as the race they got.
- **Season 0 (2020) contains about 115,000 broken records** (the same player on both sides, nobody won).
  They are removed.
- **Map names are missing before mid-2022** (seasons 0–11). They are translated from the map file names,
  so a few old map versions may be merged.
- **Some patches coincide with a new ladder season** (new map pool, rating reset). These are marked † in
  [fig 05](figures/05_patch_effects.png); part of their change may come from the season start.
- **December 2026 is a partial month** (data until 15 December).
- **Correlation, not causation**, for everything about behaviour: tilt, sessions, ping and time of day.
