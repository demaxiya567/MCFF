import numpy as np

class HamiltonianEigenvalueModulator:

    def __init__(self, reg=0.15, cutoff=0.05, seed=None):
        self.reg = reg
        self.cutoff = cutoff
        self.seed = seed
        self.evals = None
        self.R = None

    def fit(self, X):
        n, p = X.shape
        Xc = X - X.mean(0, keepdims=True)
        T = np.einsum("si,sj,sk->ijk", Xc, Xc, Xc) / n
        T2 = T.reshape(p, -1)
        G = T2 @ T2.T
        w = np.linalg.eigvalsh(G)
        thr = self.cutoff * np.max(np.abs(w))
        w[np.abs(w) < thr] = 0
        self.evals = w
        self.R = G
        return self

    def transform(self, X):
        if self.evals is None:
            self.fit(X)
        dom = self.evals[self.evals > 0]
        if len(dom) == 0:
            dom = np.ones(1) * 1e-3
        lam = self.reg * np.median(np.abs(dom))
        return X / (1 + lam)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    @property
    def rank(self):
        if self.evals is None:
            return 0
        return int((np.abs(self.evals) > 0).sum())
