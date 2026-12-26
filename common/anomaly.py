"""All scores increase with abnormality. No labels enter this module."""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM


def scores(train, queries, seed):
    yield "Mahalanobis", LedoitWolf().fit(train).mahalanobis(queries)
    for name, model in [
        ("IsolationForest", IsolationForest(n_estimators=300, random_state=seed, n_jobs=2)),
        ("OCSVM", OneClassSVM(nu=.05)),
        ("LOF", LocalOutlierFactor(n_neighbors=20, novelty=True)),
    ]:
        yield name, -model.fit(train).score_samples(queries)
    distances, _ = NearestNeighbors(n_neighbors=10).fit(train).kneighbors(queries)
    yield "KNN", distances.mean(axis=1)


def calibrate(values, n_cal):
    # Empirical upper-tail ranks make detector outputs comparable.
    reference = np.sort(values[:n_cal])
    return np.searchsorted(reference, values, side="left") / n_cal
