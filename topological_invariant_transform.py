import numpy as np

class TopologicalInvariantTransformer:

    def __init__(self, dim=1, nstep=10, seed=None):
        self.dim = dim
        self.nstep = nstep
        self.seed = seed
        self.thresh = None

    def fit(self, X):
        n = X.shape[0]
        D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(-1))
        self.thresh = np.linspace(0, D.max(), self.nstep)
        return self

    def transform(self, X):
        if self.thresh is None:
            self.fit(X)
        n = X.shape[0]
        D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(-1))
        B = np.zeros((n, self.nstep))
        for i, eps in enumerate(self.thresh):
            B[:, i] = (D <= eps).sum(1) / n
        return np.hstack([X, B])

    def fit_transform(self, X):
        return self.fit(X).transform(X)
