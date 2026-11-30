# 2026-27 final-table forecast after 12 games per club (GW12 refresh)

Generated 2026-11-30 ~00:45 IST. Cutoff: 2026-11-29 (120 PL matches played; every
club exactly 12 played, GW12 complete).

These are forecasts, not accuracy scores. The frozen 8 Nov forecasts and the
next-9 checkpoint are unchanged; this is a data refresh on the same protocols.

## What was run

- DC baseline: repo v3 protocol (boost=1.0, half-life 730d, 20,000 sims, rng 42),
  cutoff moved 2026-11-19 -> 2026-11-29 (`dc_forecast_gw12.py`).
- NN forecasts, two variants (`rich`, `goals`), identical protocol to the merged
  PR #3 backtest: chrono early stopping (best validation checkpoint, val_frac 0.10,
  min 30 epochs, patience 20, max 250), 5 seeds, 730d decay, 20,000 sims, rng 7
  (`nn_forecast_es.py`). Best-val epochs: rich [5,7,7,6,4], goals [5,8,6,11,9].
- Same-method comparison: both NNs also rerun at the frozen 8 Nov cutoff with the
  same early-stopping protocol (`nn_forecast_es_cutoff.py`), so NN movement is
  attributable to data only.
- Input: football-data.co.uk through 23 Nov + 10 appended rows (27-29 Nov), all
  stats verified against the sources in PROVENANCE.md. Snapshot hash-pinned in
  INPUT_HASHES.txt; rebuild with `append_gw12_rows.py`. Full reproduce steps in
  PROVENANCE.md - verified bit-exact from a clean clone (sha256 match).

## DC forecast after 12 games (exp_pos | exp_pts | top4 | title; frozen 8 Nov in brackets)

 1 Arsenal        1.5 | 81.2 | 100% | 62.2%  (1.5)
 2 Man City       2.0 | 77.0 |  98% | 29.6%  (1.9)
 3 Liverpool      3.0 | 71.1 |  90% |  7.5%  (3.3)
 4 Brighton       5.8 | 61.1 |  39% |  0.4%  (4.6)
 5 Brentford      6.6 | 58.7 |  24% |  0.2%  (8.5)
 6 Chelsea        8.3 | 55.6 |  11% |  0.0%  (6.2)
 7 Bournemouth    8.4 | 55.4 |  10% |  0.0%  (9.7)
 8 Newcastle      9.3 | 53.6 |   6% |  0.0%  (10.0)
 9 Tottenham      9.6 | 53.0 |   6% |  0.0%  (10.3)
10 Hull           9.8 | 52.3 |   5% |  0.0%  (13.8)
11 Aston Villa   10.0 | 52.3 |   4% |  0.0%  (8.6)
12 Leeds         10.1 | 51.9 |   4% |  0.0%  (12.2)
13 Everton       12.2 | 48.0 |   1% |  0.0%  (11.1)
14 Nott'm Forest 13.7 | 44.9 |   0% |  0.0%  (13.5)
15 Man United    13.8 | 44.9 |   0% |  0.0%  (11.5)
16 Fulham        14.5 | 42.9 |   0% |  0.0%  (13.9)
17 Sunderland    17.1 | 37.0 |   0% |  0.0%  (16.3)
18 Crystal Palace 17.4 | 36.2 |  0% |  0.0%  (16.1)
19 Coventry      18.3 | 33.6 |   0% |  0.0%  (18.4)
20 Ipswich       18.6 | 32.4 |   0% |  0.0%  (18.5)

Biggest movers vs frozen: Hull +4.0 exp positions (13.8 -> 9.8); Brentford's
top-4 chance roughly tripled (7% -> 24%) off the 4-0 at Old Trafford; Liverpool
title 4.8% -> 7.5%; Chelsea top-4 26% -> 11%; Arsenal title broadly flat
(61.2% -> 62.2%) since City also drew.

## NN same-method movement (early stopping at both cutoffs, exp_pos 8 Nov -> 29 Nov)

- Rich:  Arsenal 2.2->2.7, Man City 3.0->4.5, Liverpool 5.8->4.4, Spurs 7.5->4.1,
  Chelsea 6.0->10.6, Man United 9.9->15.4
- Goals: Arsenal 2.2->2.9, Man City 4.1->7.0, Liverpool 6.5->4.6, Spurs 10.9->6.6,
  Chelsea 5.4->12.0, Man United 15.3->18.9

Direction agrees with DC on every Big Six mover. The NNs rate Spurs far higher
than DC (rich top-4 59% vs DC 6%); NN variance is high (best-val epochs are only
~5-10 under the validated protocol), so treat NN levels cautiously.

## Chelsea after 12 games

Top-4: DC 11%, NN rich 1.6%, NN goals 1.1%. Title: ~0% everywhere.
