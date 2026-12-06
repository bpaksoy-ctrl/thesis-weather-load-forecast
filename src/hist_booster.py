"""NumPy re-implementation of XGBoost's second-order histogram boosting for squared-error regression.

Why this file exists: the `xgboost` package cannot be installed in the compute environment where the
corrected dataset was first analysed. This module implements the same algorithm so that every result can be
produced there, and it is validated against the stored outputs of the real library (`results/xgb_replica_validation.csv`).
Run `python -m src.run_xgboost_real` where `xgboost` is installed to obtain the actual-library numbers for the thesis.

Algorithm (Chen & Guestrin, 2016), with g = prediction - y and h = 1 for squared error:
    gain = 1/2 [ G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - G^2/(H+lambda) ] - gamma
    leaf = -eta * G/(H+lambda),  splits need H_L, H_R >= min_child_weight.
Depthwise growth, histogram split finding on 256 quantile bins, Bernoulli row subsampling and column
subsampling per tree, as in `tree_method="hist"`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


@dataclass
class _Tree:
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray


class HistBooster(RegressorMixin, BaseEstimator):
    def __init__(self, n_estimators=300, max_depth=3, learning_rate=0.05, min_child_weight=10.0, subsample=0.8,
                 colsample_bytree=0.9, reg_lambda=10.0, reg_alpha=0.0, gamma=0.0, max_bin=256, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.max_bin = int(max_bin)
        self.random_state = random_state

    def _bin(self, X):
        n, p = X.shape
        bins = np.zeros((n, p), dtype=np.int16)
        edges = []
        for j in range(p):
            uniques = np.unique(X[:, j])
            if len(uniques) <= self.max_bin:
                cut = (uniques[:-1] + uniques[1:]) / 2.0
            else:
                q = np.quantile(X[:, j], np.linspace(0, 1, self.max_bin + 1)[1:-1])
                cut = np.unique(q)
            edges.append(cut)
            bins[:, j] = np.searchsorted(cut, X[:, j], side="left")
        return bins, edges

    def _leaf(self, G, H):
        if self.reg_alpha > 0:
            G = np.sign(G) * max(abs(G) - self.reg_alpha, 0.0)
        return -self.learning_rate * G / (H + self.reg_lambda)

    def _score(self, G, H):
        if self.reg_alpha > 0:
            G = np.sign(G) * np.maximum(np.abs(G) - self.reg_alpha, 0.0)
        return G * G / (H + self.reg_lambda)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        rng = np.random.default_rng(self.random_state)
        bins, self.edges_ = self._bin(X)
        self.base_ = float(y.mean())
        pred = np.full(n, self.base_)
        self.trees_ = []
        n_cols = max(1, int(np.ceil(self.colsample_bytree * p)))
        for _ in range(self.n_estimators):
            grad = pred - y
            in_bag = np.flatnonzero(rng.random(n) < self.subsample) if self.subsample < 1 else np.arange(n)
            cols = rng.choice(p, size=n_cols, replace=False) if n_cols < p else np.arange(p)
            tree, node_of = self._grow(bins, grad, in_bag, cols)
            self.trees_.append(tree)
            pred += tree.value[self._route_bins(tree, bins, node_of)]
        return self

    def _grow(self, bins, grad, in_bag, cols):
        n_total = bins.shape[0]
        feature, threshold, left, right, value, bin_cut = [], [], [], [], [], []
        # Node table starts with the root. Each frontier node keeps the in-bag row positions.
        def new_node(idx):
            feature.append(-1); threshold.append(np.nan); left.append(-1); right.append(-1); bin_cut.append(-1)
            G = grad[idx].sum(); H = float(len(idx))
            value.append(self._leaf(G, H))
            return len(feature) - 1
        frontier = [(new_node(in_bag), in_bag)]
        for _depth in range(self.max_depth):
            next_frontier = []
            for node, idx in frontier:
                H = float(len(idx))
                if H < 2 * self.min_child_weight:
                    continue
                G = grad[idx].sum()
                parent = self._score(G, H)
                best_gain, best_f, best_cut = self.gamma + 1e-12, -1, -1
                g_node = grad[idx]
                for f in cols:
                    b = bins[idx, f]
                    nb = int(b.max()) + 1
                    if nb <= 1:
                        continue
                    g_hist = np.bincount(b, weights=g_node, minlength=nb)
                    h_hist = np.bincount(b, minlength=nb).astype(float)
                    GL = np.cumsum(g_hist)[:-1]
                    HL = np.cumsum(h_hist)[:-1]
                    HR = H - HL
                    valid = (HL >= self.min_child_weight) & (HR >= self.min_child_weight)
                    if not valid.any():
                        continue
                    GR = G - GL
                    gain = 0.5 * (self._score(GL, HL) + self._score(GR, HR) - parent) - self.gamma
                    gain = np.where(valid, gain, -np.inf)
                    k = int(np.argmax(gain))
                    if gain[k] > best_gain:
                        best_gain, best_f, best_cut = float(gain[k]), int(f), k
                if best_f < 0:
                    continue
                mask = bins[idx, best_f] <= best_cut
                idx_l, idx_r = idx[mask], idx[~mask]
                l, r = new_node(idx_l), new_node(idx_r)
                feature[node], threshold[node], left[node], right[node] = best_f, float(self.edges_[best_f][best_cut]), l, r
                bin_cut[node] = best_cut
                next_frontier += [(l, idx_l), (r, idx_r)]
            frontier = next_frontier
            if not frontier:
                break
        tree = _Tree(np.array(feature), np.array(threshold), np.array(left), np.array(right), np.array(value))
        tree.bin_cut = np.array(bin_cut)
        return tree, n_total

    def _route_bins(self, tree, bins, _):
        node = np.zeros(bins.shape[0], dtype=np.int32)
        for _d in range(self.max_depth):
            f = tree.feature[node]
            active = f >= 0
            if not active.any():
                break
            rows = np.flatnonzero(active)
            feat = f[rows]
            n_rows = node[rows]
            go_left = bins[rows, feat] <= tree.bin_cut[n_rows]
            node[rows] = np.where(go_left, tree.left[n_rows], tree.right[n_rows])
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = np.full(X.shape[0], self.base_)
        for tree in self.trees_:
            node = np.zeros(X.shape[0], dtype=np.int32)
            for _d in range(self.max_depth):
                f = tree.feature[node]
                active = f >= 0
                if not active.any():
                    break
                rows = np.flatnonzero(active)
                feat = f[rows]
                n_rows = node[rows]
                go_left = X[rows, feat] < tree.threshold[n_rows]
                node[rows] = np.where(go_left, tree.left[n_rows], tree.right[n_rows])
            out += tree.value[node]
        return out
