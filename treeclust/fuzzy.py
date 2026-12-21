import numpy as np
from numpy.typing import NDArray
from skfuzzy.cluster import cmeans


def fuzzy_cluster_labels(features: NDArray, n_clusters: int, seed: int) -> NDArray:
    # Preserve the previous estimator's seeded, per-sample initialization.
    initial_memberships = np.random.default_rng(seed).uniform(
        size=(features.shape[0], n_clusters)
    )
    initial_memberships /= initial_memberships.sum(axis=1, keepdims=True)
    _, memberships, *_ = cmeans(
        features.T,
        c=n_clusters,
        m=2.0,
        error=1e-5,
        maxiter=150,
        init=initial_memberships.T,
    )
    return memberships.argmax(axis=0)
