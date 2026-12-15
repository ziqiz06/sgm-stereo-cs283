# Candidate selection results

Best checker rule chosen on the tuning pairs: **repair census via checker MC-CNN**  
Best single cost on the tuning pairs: **single census**

## Test pairs (Middlebury 2014, 7 held-out pairs): bad-1 % by region

| rule | visible | occluded | edges | low texture | tuning (visible) |
|---|---|---|---|---|---|
| single block matching | 24.10 | 87.58 | 36.45 | 29.86 | 23.56 |
| **single census** | 17.26 | 84.06 | 24.54 | 21.14 | 15.43 |
| single mutual information | 30.01 | 87.54 | 32.34 | 41.42 | 20.90 |
| single MC-CNN | 19.89 | 87.84 | 32.01 | 23.36 | 18.22 |
| vote (median) | 19.40 | 88.67 | 29.48 | 24.60 | 18.46 |
| vote (median) + LR filter | 17.80 | 88.08 | 27.15 | 22.46 | 16.75 |
| checker block matching | 23.62 | 88.76 | 35.89 | 28.18 | 22.33 |
| checker block matching + LR filter | 20.01 | 87.80 | 30.37 | 24.60 | 19.23 |
| checker block matching excl. self | 20.43 | 86.69 | 29.45 | 26.17 | 18.37 |
| checker block matching excl. self + LR filter | 18.29 | 86.16 | 27.03 | 23.11 | 16.84 |
| checker census | 18.83 | 87.23 | 25.90 | 23.39 | 17.34 |
| checker census + LR filter | 17.37 | 87.09 | 24.57 | 21.69 | 16.37 |
| checker census excl. self | 19.67 | 87.77 | 27.93 | 24.96 | 18.36 |
| checker census excl. self + LR filter | 18.68 | 87.60 | 27.07 | 24.12 | 17.54 |
| checker mutual information | 26.80 | 87.77 | 31.68 | 34.63 | 19.85 |
| checker mutual information + LR filter | 20.99 | 86.68 | 26.91 | 27.55 | 17.87 |
| checker mutual information excl. self | 19.58 | 87.20 | 28.65 | 24.45 | 18.38 |
| checker mutual information excl. self + LR filter | 18.21 | 86.54 | 26.81 | 22.73 | 17.22 |
| checker MC-CNN | 21.05 | 88.46 | 32.19 | 25.54 | 19.16 |
| checker MC-CNN + LR filter | 18.89 | 87.79 | 29.53 | 23.14 | 17.25 |
| checker MC-CNN excl. self | 20.21 | 87.04 | 30.05 | 25.47 | 18.28 |
| checker MC-CNN excl. self + LR filter | 18.70 | 86.54 | 27.94 | 23.48 | 17.19 |
| repair block matching via checker block matching | 20.47 | 86.63 | 30.88 | 25.83 | 20.02 |
| repair block matching via checker census | 20.16 | 86.55 | 30.33 | 25.24 | 19.79 |
| repair block matching via checker mutual information | 20.44 | 86.66 | 30.67 | 25.78 | 19.80 |
| repair block matching via checker MC-CNN | 20.44 | 86.67 | 31.13 | 25.71 | 20.05 |
| repair census via checker block matching | 16.65 | 84.72 | 24.24 | 20.44 | 15.31 |
| repair census via checker census | 16.55 | 84.70 | 24.06 | 20.31 | 15.18 |
| repair census via checker mutual information | 16.68 | 84.72 | 23.91 | 20.72 | 15.08 |
| **repair census via checker MC-CNN** | 16.51 | 84.73 | 24.21 | 20.17 | 15.06 |
| repair mutual information via checker block matching | 22.93 | 86.41 | 27.83 | 31.64 | 19.05 |
| repair mutual information via checker census | 22.39 | 86.24 | 26.77 | 30.91 | 18.65 |
| repair mutual information via checker mutual information | 22.71 | 86.41 | 27.26 | 31.57 | 18.76 |
| repair mutual information via checker MC-CNN | 22.68 | 86.41 | 27.64 | 31.35 | 18.78 |
| repair MC-CNN via checker block matching | 18.54 | 87.37 | 30.10 | 22.24 | 16.69 |
| repair MC-CNN via checker census | 18.08 | 87.27 | 29.30 | 21.48 | 16.33 |
| repair MC-CNN via checker mutual information | 18.36 | 87.39 | 29.52 | 22.13 | 16.40 |
| repair MC-CNN via checker MC-CNN | 18.41 | 87.37 | 29.75 | 22.09 | 16.57 |
| perfect pick (upper bound) | 10.26 | 74.58 | 14.26 | 13.39 | 9.12 |

## Teddy / Cones 2003 (bad-1 %, visible)

| rule | Teddy | Cones |
|---|---|---|
| single block matching | 11.78 | 8.69 |
| single census | 8.00 | 4.23 |
| single mutual information | 8.76 | 4.34 |
| single MC-CNN | 11.13 | 8.43 |
| vote (median) | 10.06 | 6.14 |
| repair census via checker MC-CNN | 7.54 | 4.33 |
| perfect pick (upper bound) | 4.09 | 2.39 |

## Per test pair: single census vs repair census via checker MC-CNN (bad-1 %, visible)

| pair | single | selected rule | change |
|---|---|---|---|
| ArtL | 13.74 | 13.67 | -0.07 |
| Piano | 16.63 | 16.29 | -0.34 |
| PianoL | 28.24 | 26.42 | -1.82 |
| Playroom | 16.68 | 16.10 | -0.58 |
| Recycle | 9.22 | 9.22 | +0.00 |
| Teddy | 7.53 | 7.00 | -0.53 |
| Vintage | 28.79 | 26.90 | -1.89 |
| teddy2003 | 8.00 | 7.54 | -0.46 |
| cones2003 | 4.23 | 4.33 | +0.09 |

Candidates within 1 px of each other on visible pixels (test mean): 62.1%
