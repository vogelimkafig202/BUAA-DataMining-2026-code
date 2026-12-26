"""Paired brightness changes on 600 images. Labels enter only after all fits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.data import course_data
from .run import DATA, OUT, describe

SEEDS = range(2026, 2031)
LEVELS = (10, 25, 40)


def perturb(pixels, gain, correct=False):
    raw = np.clip(pixels * gain, 0, 255).astype(np.uint8)
    if not correct or not raw.any():
        return raw
    return np.clip(raw * (128.0 / raw.mean()), 0, 255).astype(np.uint8)


def representations(images, gains):
    for correct in (False, True):
        color, gradient = map(np.stack, zip(*(
            describe(Image.fromarray(perturb(im, gain, correct)))
            for im, gain in zip(images, gains, strict=True)
        )))
        if not correct:
            yield "RGB", color
        yield "Normalized" if correct else "Combined", np.column_stack([color, gradient])


def main():
    OUT.mkdir(exist_ok=True)
    runs = []
    with course_data(DATA) as z, threadpool_limits(1):
        files = sorted(f for f in z.namelist() if f.startswith("Cluster/dataset/") and f.endswith(".png"))
        assert len(files) == 600
        images = []
        for f in files:
            with z.open(f) as stream, Image.open(stream) as im:
                images.append(np.asarray(im.convert("RGB").resize((128, 128))))
        for noise in SEEDS:
            direction = np.random.default_rng(noise).uniform(-1, 1, len(images))
            # At zero amplitude the five perturbations would be identical.
            for level in ((0, *LEVELS) if noise == SEEDS.start else LEVELS):
                for method, data in representations(images, 1 + (level / 100) * direction):
                    x = StandardScaler().fit_transform(data)
                    for seed in SEEDS:
                        pred = KMeans(6, n_init=20, random_state=seed).fit_predict(x)
                        runs.append((noise, level, method, seed, pred))
        labels = json.loads(z.read("Cluster/cluster_labels.json"))
    _, y = np.unique([labels[Path(f).name] for f in files], return_inverse=True)
    assert np.array_equal(np.bincount(y), [100] * 6)
    rows = []
    for noise, level, method, seed, pred in runs:
        cm = confusion_matrix(y, pred)
        correct = cm[linear_sum_assignment(-cm)].sum()
        rows.append(dict(noise=noise, level=level, method=method, seed=seed,
                         ACC=correct / len(y), ARI=adjusted_rand_score(y, pred)))
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "brightness.csv", index=False, lineterminator="\n")
    print(results.groupby(["level", "method"]).ACC.agg(["size", "mean", "std"]))


if __name__ == "__main__":
    main()
