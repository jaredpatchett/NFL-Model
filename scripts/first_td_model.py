"""First-TD-scorer model: one softmax per game over every candidate on both
teams plus an OTHER bucket (defense/special-teams TD, non-candidate scorer, no TD).

utility(player) = w . x_player + b_team * team_implied_pts
utility(OTHER)  = c   (constant)
Probabilities sum to 1 inside each game by construction.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 0.01
BASE = ["f_s_car", "f_s_tgt", "f_s_car_rz", "f_s_tgt_rz", "f_s_car_i10", "f_s_tgt_i10",
        "f_s_car_i5", "f_tds", "f_rz_touch", "f_i5_touch",
        "l1_s_car", "l1_s_tgt", "l1_s_car_rz", "l1_s_tgt_rz", "is_qb", "is_rb", "is_te",
        "new_player", "long_absence", "new_team"]
LOGS = ["f_s_car", "f_s_tgt", "f_s_car_rz", "f_s_tgt_rz", "f_rz_touch"]


def design(c: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    c = c.merge(g[["game_id", "home", "away", "spread", "total"]], on="game_id", how="left")
    home_pts = (c.total + c.spread) / 2
    away_pts = (c.total - c.spread) / 2
    is_home = c.team == c.home
    c["team_pts"] = np.where(is_home, home_pts, away_pts)
    c["opp_pts"] = np.where(is_home, away_pts, home_pts)
    X = pd.DataFrame(index=c.index)
    for f in BASE:
        X[f] = c[f]
    for f in LOGS:
        X["log_" + f] = np.log(c[f] + EPS)
    X["log_ngames"] = np.log1p(c.f_ngames)
    X["team_pts"] = (c.team_pts - 22) / 5
    X["home"] = is_home.astype(float)
    return c, X


class FirstTDModel:
    def __init__(self, l2=1.0):
        self.l2 = l2

    def _setup(self, c, X):
        self.cols = list(X.columns)
        gid = c.game_id.values
        codes, uniq = pd.factorize(gid)
        return X.values.astype(float), codes, len(uniq)

    def _probs(self, theta, Xv, codes, n):
        w, other = theta[:-1], theta[-1]
        u = Xv @ w
        m = np.maximum(np.full(n, other), _gmax(u, codes, n))
        eu = np.exp(u - m[codes])
        denom = np.bincount(codes, eu, n) + np.exp(other - m)
        return eu / denom[codes], np.exp(other - m) / denom

    def fit(self, c, X):
        Xv, codes, n = self._setup(c, X)
        self.mu, self.sd = Xv.mean(0), Xv.std(0) + 1e-9
        Z = (Xv - self.mu) / self.sd
        y = c.y.values.astype(float)
        y_other = 1 - np.bincount(codes, y, n)  # 1 if OTHER won the game

        def nll(theta):
            pp, po = self._probs(theta, Z, codes, n)
            ll = (y * np.log(pp + 1e-12)).sum() + (y_other * np.log(po + 1e-12)).sum()
            # gradient
            w_grad = Z.T @ (pp - y)  # d(-ll)/dw : sum over players (p - y) x
            o_grad = (po - y_other).sum()
            reg = 0.5 * self.l2 * (theta[:-1] ** 2).sum()
            g = np.append(w_grad + self.l2 * theta[:-1], o_grad)
            return -ll + reg, g

        th0 = np.zeros(Z.shape[1] + 1)
        r = minimize(nll, th0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.theta = r.x
        return self

    def predict(self, c, X):
        Xv = X[self.cols].values.astype(float)
        codes, uniq = pd.factorize(c.game_id.values)
        Z = (Xv - self.mu) / self.sd
        pp, po = self._probs(self.theta, Z, codes, len(uniq))
        return pp, pd.Series(po, index=uniq)

    def coefs(self):
        return pd.Series(self.theta[:-1] / self.sd, index=self.cols)


def _gmax(u, codes, n):
    m = np.full(n, -np.inf)
    np.maximum.at(m, codes, u)
    return m
