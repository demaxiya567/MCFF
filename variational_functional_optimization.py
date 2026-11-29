import numpy as np

class VariationalFunctionalOptimizer:

    def __init__(self, n_models=3, gamma=0.1, max_iter=200, tol=1e-6, seed=None):
        self.n_models = n_models
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.w = None
        self.hist = []

    def fit(self, preds, y, t=None):
        N, M, T = preds.shape
        if t is None:
            t = np.arange(T, dtype=float)
        dt = np.diff(t).mean()
        rng = np.random.default_rng(self.seed)
        w = np.ones(M) / M

        dpred = np.gradient(preds, dt, axis=-1)
        dy = np.gradient(y, dt, axis=-1)

        self.hist = []
        for it in range(self.max_iter):
            w0 = w.copy()
            for k in range(M):
                o = [j for j in range(M) if j != k]
                res = y - np.tensordot(w[o], preds[:, o, :], axes=([0], [1]))
                dres = dy - np.tensordot(w[o], dpred[:, o, :], axes=([0], [1]))
                num = (preds[:, k, :] * res).sum() + self.gamma * (dpred[:, k, :] * dres).sum()
                den = (preds[:, k, :]**2).sum() + self.gamma * (dpred[:, k, :]**2).sum()
                w[k] = max(0, num / max(den, 1e-12))
            w /= w.sum()
            d = np.abs(w - w0).max()
            self.hist.append(d)
            if d < self.tol:
                break
        self.w = w
        return self

    def predict(self, preds):
        if self.w is None:
            raise RuntimeError("fit first")
        return np.tensordot(self.w, preds, axes=([0], [1]))

    def fit_predict(self, preds, y, t=None):
        return self.fit(preds, y, t).predict(preds)
