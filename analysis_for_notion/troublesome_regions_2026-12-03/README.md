# Troublesome regions: where the worst tracks sit

Page: https://claude.ai/artifact/WPDc8FojKdpvjkWTJM2DBk (3D tunnels, enrichment table, heat maps).
Data: GitHub branch troublesome_regions, commit 4a6d86b6, experiments/troublesome_regions/bundle/ (made on stbc-i2, read-only, no farm).
Code here: analysis/heatmaps.py (figures/), analysis/build_3d.py (page/tunnels.json), page/index.html.

## Result (worst 5 % per model, cubic map, 13,447 test tracks)
Region = y of the straight line from the start state at z = 5000 mm.

| Model | y5 > 700 mm (2.6 %) | y5 < -700 mm (3.2 %) | abs(y5) <= 300 mm (71 %) | p < 3 GeV | share of tail in the two corners |
|---|---|---|---|---|---|
| N1 chained | 14.7 | 7.9 | 0.17 | 2.9 | 63 % |
| N2 line + one call | 17.8 | 7.2 | 0.10 | 2.8 | 69 % |
| N3 12 Nystrom + one call | 18.3 | 7.7 | 0.06 | 3.0 | 72 % |
| N4 path | 12.0 | 6.4 | 0.33 | 3.3 | 51 % |
| Nystrom 19 (no network) | 19.7 | 7.5 | 0.01 | 2.3 | |
| LHCb adaptive tol 5 | 7.5 | 2.6 | 0.63 | 2.3 | 28 % |
| Allen tool (linear, own val tracks) | 13.2 | 13.2 | 0.03 | 3.3 | 83 % |

Numbers are enrichment: tail share in the region / 5 %. One seed per network.
The 150 worst tracks of N1 are almost all in the upper corner.
