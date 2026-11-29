import numpy as np

class TensorManifoldProjector:

    def __init__(self, k=8, lam=0.01, seed=None):
        self.k = k
        self.lam = lam
        self.seed = seed
        self.P = None
        self.fnames = []

    def fit(self, X, names=None):
        n, p = X.shape
        self.fnames = names or [f"f{i}" for i in range(p)]
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        kk = min(self.k, len(s))
        s2 = s[:kk] / (s[:kk]**2 + self.lam)
        self.P = Vt[:kk, :].T * s2[None, :]
        return self

    def transform(self, X):
        if self.P is None:
            raise RuntimeError("fit first")
        return X @ self.P

    def fit_transform(self, X, names=None):
        return self.fit(X, names).transform(X)
