# FINAL post-GW12 PL forecast artifacts - 2026-11-30 ~00:45 IST

## Coverage
120 matches played through Sun 29 Nov 2026; all 20 clubs at exactly 12 games. GW12 complete.

## Files
- dc_forecast.gw12.json: Dixon-Coles baseline, cutoff 2026-11-29, v3 protocol (boost=1.0, half-life 730d, 20,000 sims)
- nn_rich.gw12.json / nn_goals.gw12.json: NN forecasts, early stopping (PR #3 protocol), cutoff 2026-11-29
- nn_*.frozen_cutoff_es.json: same early-stopping NNs at the frozen 8 Nov cutoff, for same-method comparison
- dc_forecast_gw12.py / nn_forecast_es.py / nn_forecast_es_cutoff.py: patched scripts (repo main + these patches)
- append_gw12_rows.py: rebuilds the input CSV (football-data.co.uk fetch through 23 Nov + 10 appended GW12-window rows, stats verified below). The snapshot is not committed (repo data policy, see DATA.md); its SHA256 is pinned in INPUT_HASHES.txt.
- INPUT_HASHES.txt: SHA256 of the input snapshot and of every file above

## GW12 results and stat sources (independent of the football-data feed)
Fri 27 Nov: Nott'm Forest 3-2 Chelsea - https://www.bbc.com/sport/football/live/cme3d91zygp8t
Sat 28 Nov: Man United 0-4 Brentford - https://www.bbc.com/sport/football/live/cmn0d5804z76t
Sat 28 Nov: Leeds 3-0 Coventry - https://www.bbc.com/sport/football/live/c6dx1kdx25dnt
Sat 28 Nov: Ipswich 2-2 Aston Villa - https://www.bbc.com/sport/football/live/cmz9823qpznet
Sun 29 Nov: Everton 1-1 Liverpool (shots 14-21, SOT 4-3, corners 5-9) - https://www.skysports.com/football/everton-vs-liverpool/stats/5107158703308206232 + https://espndeportes.espn.com/futbol/estadisticas-equipos/_/juegoId/401879229 + Telegraph live (all three agree)
Sun 29 Nov: Brighton 0-1 Newcastle (25-6, 8-2, 3-5) - https://www.bbc.com/sport/football/live/cmj4re5e481jt
Sun 29 Nov: Crystal Palace 2-3 Hull (9-11, 4-5, 5-5) - https://www.bbc.com/sport/football/live/c64gnd9dgzklt
Sun 29 Nov: Fulham 1-2 Bournemouth (8-11, 3-6, 3-2) - https://www.bbc.com/sport/football/live/c623jg0g3nz7t
Sun 29 Nov: Sunderland 0-2 Tottenham (7-10, 1-4, 1-5) - https://www.bbc.com/sport/football/live/cm3egnvne1dyt
Sun 29 Nov: Arsenal 2-2 Man City (13-15, 5-5, 6-3) - https://www.bbc.com/sport/football/live/cjr4gwnw4674t
Corroboration: https://www.gazzetta.it/en/football/premier-league/29-11-2026/premier-league-results-merseyside-derby-and-arsenal-v-manchester-city_amp.shtml and AP: https://apnews.com/article/premier-league-arsenal-city-liverpool-everton-united-30c0561ab7c41b3d559c76cbce8b6bd3
Note: football-data.co.uk feed still ended 23 Nov when last checked (00:41 IST 30 Nov); all 10 GW12-window rows appended manually from the sources above. HT fields blank where unverified - unused by both models.

## Reproduce
Repo: https://github.com/AryanRanebit/premier-league-prediction (main incl. PR #3)
python3 scripts/fetch_data.py && python3 experiments/forecast_2627_gw12/append_gw12_rows.py
cd <repo root>
EPL_DATA=$PWD/data_live EPL_OUT=$PWD/out PYTHONPATH=src python3 experiments/forecast_2627_gw12/dc_forecast_gw12.py
EPL_DATA=$PWD/data_live EPL_OUT=$PWD/out PYTHONPATH=src python3 experiments/forecast_2627_gw12/nn_forecast_es.py rich|goals
EPL_CUTOFF=2026-11-08 EPL_DATA=$PWD/data_live EPL_OUT=$PWD/out PYTHONPATH=src python3 experiments/forecast_2627_gw12/nn_forecast_es_cutoff.py rich|goals  (frozen-cutoff rerun)
(PYTHONPATH=src is required: the scripts import epl_model/epl_nn from src/.
Verified 2026-11-30: clean clone + these steps reproduces every committed JSON
bit-exact - sha256 matches INPUT_HASHES.txt.)
