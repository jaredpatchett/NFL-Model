# First-TD alternative strategies (walk-forward)

## Accuracy (log-loss, lower = better)

| season | market | old model | A market+model | C +anytime |
|---|---|---|---|---|
| 2024 | 0.1409 | 0.1438 | 0.1398 | nan |
| 2025 | 0.1432 | 0.1455 | 0.1434 | 0.1986 |
| 2026 | 0.1413 | 0.1435 | 0.1407 | nan |

## Units record

| strategy       | book       | minEV   | season   |   bets |   W |   units |    ROI | 95% CI         |
|:---------------|:-----------|:--------|:---------|-------:|----:|--------:|-------:|:---------------|
| A_market+model | DraftKings | 5%      | 2024     |    363 |  54 |    36.1 |    9.9 |                |
| A_market+model | DraftKings | 5%      | 2025     |    257 |  36 |   -17.1 |   -6.7 |                |
| A_market+model | DraftKings | 5%      | 2026     |     88 |  11 |   -29.4 |  -33.4 |                |
| A_market+model | DraftKings | 5%      | ALL      |    708 | 101 |   -10.3 |   -1.5 | [-20%, +19%]   |
| A_market+model | DraftKings | 10%     | 2024     |    234 |  35 |    17.6 |    7.5 |                |
| A_market+model | DraftKings | 10%     | 2025     |    130 |  21 |     7.4 |    5.7 |                |
| A_market+model | DraftKings | 10%     | 2026     |     25 |   3 |   -10.6 |  -42.2 |                |
| A_market+model | DraftKings | 10%     | ALL      |    389 |  59 |    14.4 |    3.7 | [-22%, +31%]   |
| A_market+model | DraftKings | 20%     | 2024     |     89 |  15 |     4.3 |    4.8 |                |
| A_market+model | DraftKings | 20%     | 2025     |     21 |   5 |    16.5 |   78.6 |                |
| A_market+model | DraftKings | 20%     | 2026     |      2 |   0 |    -2   | -100   |                |
| A_market+model | DraftKings | 20%     | ALL      |    112 |  20 |    18.8 |   16.8 | [-30%, +68%]   |
| A_market+model | FanDuel    | 5%      | 2024     |    274 |  41 |    -7.6 |   -2.8 |                |
| A_market+model | FanDuel    | 5%      | 2025     |    146 |  18 |   -39.9 |  -27.3 |                |
| A_market+model | FanDuel    | 5%      | 2026     |    122 |  23 |    11   |    9   |                |
| A_market+model | FanDuel    | 5%      | ALL      |    542 |  82 |   -36.5 |   -6.7 | [-26%, +14%]   |
| A_market+model | FanDuel    | 10%     | 2024     |    168 |  30 |    24.5 |   14.6 |                |
| A_market+model | FanDuel    | 10%     | 2025     |     74 |  12 |    -2.3 |   -3.1 |                |
| A_market+model | FanDuel    | 10%     | 2026     |     52 |   8 |    -3.9 |   -7.5 |                |
| A_market+model | FanDuel    | 10%     | ALL      |    294 |  50 |    18.3 |    6.2 | [-23%, +38%]   |
| A_market+model | FanDuel    | 20%     | 2024     |     41 |   6 |    -7.1 |  -17.3 |                |
| A_market+model | FanDuel    | 20%     | 2025     |     12 |   1 |    -3.5 |  -29.2 |                |
| A_market+model | FanDuel    | 20%     | 2026     |      4 |   0 |    -4   | -100   |                |
| A_market+model | FanDuel    | 20%     | ALL      |     57 |   7 |   -14.6 |  -25.6 | [-75%, +34%]   |
| A_market+model | best of 9  | 5%      | 2024     |    498 |  72 |    38.5 |    7.7 |                |
| A_market+model | best of 9  | 5%      | 2025     |    400 |  50 |   -37   |   -9.2 |                |
| A_market+model | best of 9  | 5%      | 2026     |    243 |  37 |   -17.8 |   -7.3 |                |
| A_market+model | best of 9  | 5%      | ALL      |   1141 | 159 |   -16.3 |   -1.4 | [-16%, +14%]   |
| A_market+model | best of 9  | 10%     | 2024     |    341 |  55 |    65.4 |   19.2 |                |
| A_market+model | best of 9  | 10%     | 2025     |    246 |  36 |     8   |    3.2 |                |
| A_market+model | best of 9  | 10%     | 2026     |    126 |  17 |   -33   |  -26.2 |                |
| A_market+model | best of 9  | 10%     | ALL      |    713 | 108 |    40.4 |    5.7 | [-15%, +26%]   |
| A_market+model | best of 9  | 20%     | 2024     |    139 |  23 |     5.7 |    4.1 |                |
| A_market+model | best of 9  | 20%     | 2025     |     84 |  16 |    25   |   29.8 |                |
| A_market+model | best of 9  | 20%     | 2026     |     23 |   2 |   -14.2 |  -61.7 |                |
| A_market+model | best of 9  | 20%     | ALL      |    246 |  41 |    16.5 |    6.7 | [-24%, +38%]   |
| C_with_anytime | DraftKings | 5%      | 2025     |     74 |  10 |   -13.6 |  -18.3 |                |
| C_with_anytime | DraftKings | 5%      | ALL      |     74 |  10 |   -13.6 |  -18.3 | [-63%, +33%]   |
| C_with_anytime | DraftKings | 10%     | 2025     |     50 |   9 |     5.2 |   10.4 |                |
| C_with_anytime | DraftKings | 10%     | ALL      |     50 |   9 |     5.2 |   10.4 | [-53%, +76%]   |
| C_with_anytime | DraftKings | 20%     | 2025     |     15 |   3 |     1.3 |    8.7 |                |
| C_with_anytime | DraftKings | 20%     | ALL      |     15 |   3 |     1.3 |    8.7 |                |
| C_with_anytime | FanDuel    | 5%      | 2025     |     48 |   7 |    -5.2 |  -10.8 |                |
| C_with_anytime | FanDuel    | 5%      | ALL      |     48 |   7 |    -5.2 |  -10.8 | [-68%, +55%]   |
| C_with_anytime | FanDuel    | 10%     | 2025     |     21 |   5 |     6.6 |   31.4 |                |
| C_with_anytime | FanDuel    | 10%     | ALL      |     21 |   5 |     6.6 |   31.4 | [-67%, +140%]  |
| C_with_anytime | FanDuel    | 20%     | 2025     |      8 |   1 |    -3.7 |  -46.2 |                |
| C_with_anytime | FanDuel    | 20%     | ALL      |      8 |   1 |    -3.7 |  -46.2 |                |
| C_with_anytime | best of 9  | 5%      | 2025     |    101 |  14 |    -8.1 |   -8   |                |
| C_with_anytime | best of 9  | 5%      | ALL      |    101 |  14 |    -8.1 |   -8   | [-50%, +39%]   |
| C_with_anytime | best of 9  | 10%     | 2025     |     73 |  10 |    -8.1 |  -11.1 |                |
| C_with_anytime | best of 9  | 10%     | ALL      |     73 |  10 |    -8.1 |  -11.1 | [-58%, +43%]   |
| C_with_anytime | best of 9  | 20%     | 2025     |     31 |   7 |    13.2 |   42.4 |                |
| C_with_anytime | best of 9  | 20%     | ALL      |     31 |   7 |    13.2 |   42.4 | [-46%, +144%]  |
| B_stale_line   | any        | 10%     | 2023     |     43 |   3 |    14   |   32.6 |                |
| B_stale_line   | any        | 10%     | 2024     |     14 |   0 |   -14   | -100   |                |
| B_stale_line   | any        | 10%     | 2025     |      5 |   0 |    -5   | -100   |                |
| B_stale_line   | any        | 10%     | 2026     |      2 |   0 |    -2   | -100   |                |
| B_stale_line   | any        | 10%     | ALL      |     64 |   3 |    -7   |  -10.9 | [-100%, +102%] |
| B_stale_line   | draftkings | 10%     | ALL      |     35 |   2 |    11   |   31.4 | [-100%, +237%] |
| B_stale_line   | any        | 20%     | 2023     |      9 |   0 |    -9   | -100   |                |
| B_stale_line   | any        | 20%     | 2024     |      7 |   0 |    -7   | -100   |                |
| B_stale_line   | any        | 20%     | 2025     |      2 |   0 |    -2   | -100   |                |
| B_stale_line   | any        | 20%     | 2026     |      1 |   0 |    -1   | -100   |                |
| B_stale_line   | any        | 20%     | ALL      |     19 |   0 |   -19   | -100   |                |
| B_stale_line   | any        | 35%     | 2024     |      3 |   0 |    -3   | -100   |                |
| B_stale_line   | any        | 35%     | 2025     |      1 |   0 |    -1   | -100   |                |
| B_stale_line   | any        | 35%     | ALL      |      4 |   0 |    -4   | -100   |                |

## Learned weights

- ('A_market+model', 2024): {'lq': np.float64(1.69), 'lp': np.float64(-0.11), 'is_RB': np.float64(-0.14), 'is_WR': np.float64(-0.03), 'is_TE': np.float64(-0.59), 'lp_te': np.float64(-0.21)}
- ('A_market+model', 2025): {'lq': np.float64(1.55), 'lp': np.float64(-0.07), 'is_RB': np.float64(-0.2), 'is_WR': np.float64(0.01), 'is_TE': np.float64(-0.06), 'lp_te': np.float64(0.01)}
- ('A_market+model', 2026): {'lq': np.float64(1.41), 'lp': np.float64(-0.02), 'is_RB': np.float64(-0.13), 'is_WR': np.float64(0.03), 'is_TE': np.float64(0.3), 'lp_te': np.float64(0.09)}
- ('market_only', 2024): {'lq': np.float64(1.53), 'is_RB': np.float64(-0.14), 'is_WR': np.float64(-0.06), 'is_TE': np.float64(0.03)}
- ('market_only', 2025): {'lq': np.float64(1.48), 'is_RB': np.float64(-0.21), 'is_WR': np.float64(-0.0), 'is_TE': np.float64(-0.13)}
- ('market_only', 2026): {'lq': np.float64(1.4), 'is_RB': np.float64(-0.14), 'is_WR': np.float64(0.02), 'is_TE': np.float64(0.02)}
- ('C', 2025): {'lq': np.float64(1.68), 'lp': np.float64(-0.09), 'la': np.float64(-0.06), 'is_RB': np.float64(0.24), 'is_WR': np.float64(0.32), 'is_TE': np.float64(0.21)}
