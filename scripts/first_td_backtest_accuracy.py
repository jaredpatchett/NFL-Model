"""Walk-forward accuracy backtest: for each test season S, train on 2019..S-1, predict S."""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, __import__("os").path.dirname(__file__))
from first_td_model import FirstTDModel, design

c = pd.read_parquet("data/first_td/ftd_candidates.parquet")
g = pd.read_parquet("data/first_td/ftd_games.parquet")
pass
c = c[c.season >= 2019]  # 2018 = feature warm-up only
nteams = c.groupby("game_id").team.nunique()
c = c[c.game_id.map(nteams) == 2]  # drop games with a missing roster
c, X = design(c, g)
ok = c.spread.notna() & c.total.notna()
c, X = c[ok].reset_index(drop=True), X[ok].reset_index(drop=True)

preds = []
for S in [2023, 2024, 2025, 2026]:
    tr, te = c.season < S, c.season == S
    m = FirstTDModel(l2=1.0).fit(c[tr], X[tr])
    pp, po = m.predict(c[te].reset_index(drop=True), X[te].reset_index(drop=True))
    out = c[te][["game_id", "season", "week", "game_date", "home", "away", "team", "position", "pid", "name", "y", "team_pts", "f_rz_touch"]].copy()
    out["p"] = pp
    out["p_other"] = out.game_id.map(po)
    # naive baseline: 50/50 team split, within-team prop. to red-zone touches, 5.3% other
    w = out.f_rz_touch + 0.05
    out["p_naive"] = 0.942 * 0.5 * w / w.groupby([out.game_id, out.team]).transform("sum")
    preds.append(out)
    if S == 2026:
        print("coefs (per raw unit):\n", m.coefs().round(3).to_string())
P = pd.concat(preds, ignore_index=True)
P.to_parquet("data/first_td/ftd_backtest_preds.parquet")

def game_logloss(P, col, other_col=None):
    won = P[P.y == 1].groupby("game_id")[col].first()
    games = P.game_id.unique()
    pw = pd.Series(index=games, dtype=float)
    pw.loc[won.index] = won
    if other_col:
        oth = P.groupby("game_id")[other_col].first()
        pw = pw.fillna(oth)
    else:
        pw = pw.fillna(0.053)
    return -np.log(pw.clip(1e-6)).mean()

rows = []
for S, d in P.groupby("season"):
    top = d.sort_values("p", ascending=False).groupby("game_id").head(1)
    top3 = d.sort_values("p", ascending=False).groupby("game_id").head(3)
    rows.append({
        "season": S, "games": d.game_id.nunique(),
        "logloss_model": game_logloss(d, "p", "p_other"),
        "logloss_naive": game_logloss(d, "p_naive"),
        "logloss_uniform": -np.log(0.942 / d.groupby("game_id").size()).mean(),
        "auc_model": roc_auc_score(d.y, d.p), "auc_naive": roc_auc_score(d.y, d.p_naive),
        "top1_hit": top.y.mean(), "top1_pred": top.p.mean(),
        "top3_any_hit": top3.groupby("game_id").y.max().mean(), "top3_pred": top3.groupby("game_id").p.sum().mean(),
    })
R = pd.DataFrame(rows)
print(R.round(4).to_string(index=False))

bins = [0, .02, .04, .06, .08, .10, .13, .16, .20, 1]
P["bin"] = pd.cut(P.p, bins)
cal = P.groupby("bin", observed=True).agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean"))
print("\ncalibration (all test seasons):\n", cal.round(4).to_string())
print("\nOTHER bucket: pred", P.groupby("game_id").p_other.first().mean().round(4),
      "actual", (1 - P.groupby("game_id").y.max()).mean().round(4))
