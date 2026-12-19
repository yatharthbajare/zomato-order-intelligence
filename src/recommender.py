"""Item-based collaborative filtering with mean-centred cosine similarity (Part C task 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class ItemCF:
    def __init__(self, n_users: int, n_items: int, k: int = 10):
        self.n_users, self.n_items, self.k = n_users, n_items, k

    def fit(self, ratings: pd.DataFrame) -> "ItemCF":
        R = np.full((self.n_users, self.n_items), np.nan)
        R[ratings.user_id.to_numpy() - 1, ratings.restaurant_id.to_numpy() - 1] = ratings.rating.to_numpy()
        self.R = R
        self.rated = ~np.isnan(R)
        counts = self.rated.sum(axis=1)
        sums = np.where(self.rated, R, 0.0).sum(axis=1)
        self.user_mean = np.divide(sums, counts, out=np.full(self.n_users, np.nan), where=counts > 0)
        self.global_mean = float(ratings.rating.mean())
        C = np.where(self.rated, R - self.user_mean[:, None], 0.0)        # unrated entries count as 0
        self.C = C
        norms = np.linalg.norm(C, axis=0)
        denom = np.outer(norms, norms)
        self.sim = np.divide(C.T @ C, denom, out=np.zeros((self.n_items, self.n_items)), where=denom > 0)
        return self

    def predict_one(self, user_id: int, item_id: int) -> float:
        u, i = user_id - 1, item_id - 1
        if not self.rated[u].any():
            return self.global_mean
        cand = np.flatnonzero(self.rated[u])
        cand = cand[cand != i]
        s = self.sim[i, cand]
        keep = s > 0
        cand, s = cand[keep], s[keep]
        if len(cand) == 0:
            return float(self.user_mean[u])
        order = np.lexsort((cand, -s))[: self.k]                   # highest similarity, ties -> smaller id
        cand, s = cand[order], s[order]
        return float(self.user_mean[u] + (s * self.C[u, cand]).sum() / np.abs(s).sum())

    def recommend(self, user_id: int, n: int = 5) -> pd.DataFrame:
        u = user_id - 1
        rows = [(j + 1, self.predict_one(user_id, j + 1)) for j in range(self.n_items) if not self.rated[u, j]]
        df = pd.DataFrame(rows, columns=["restaurant_id", "predicted_rating"])
        df["_r"] = df.predicted_rating.round(6)
        df = df.sort_values(["_r", "restaurant_id"], ascending=[False, True]).drop(columns="_r")
        return df.head(n).reset_index(drop=True)
