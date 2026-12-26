"""Compare each local descriptor to a modality-specific bank of normal vectors."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def neighbors(fit,query,k):
    # Shape: samples x regions x features. A table row has a single region.
    d=fit.shape[-1]
    scale=StandardScaler().fit(fit.reshape(-1,d))
    bank=scale.transform(fit.reshape(-1,d))
    index=NearestNeighbors(n_neighbors=k,algorithm="kd_tree").fit(bank)
    vectors=scale.transform(query.reshape(-1,d))
    return index.kneighbors(vectors)[0].reshape(*query.shape[:2],k)


def score_memory(fit,query):
    local=neighbors(fit,query,3).mean(2)
    return np.sort(local,axis=1)[:,-3:].mean(1),local
