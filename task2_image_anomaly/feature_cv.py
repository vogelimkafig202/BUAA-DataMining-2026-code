"""Matched local descriptors. Use only the two training folders per category."""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from common.data import course_data
from common.memory import score_memory
from .patch import extract
from .run import DATA, OUT


def directional(im):
    """9 unsigned orientation bins + gray mean, gray SD, gradient mean per patch."""
    gray = (np.asarray(im.convert("RGB").resize((256, 256)), dtype=float) / 255).mean(2)
    dy, dx = np.gradient(gray)
    mag = np.hypot(dx, dy)
    angle = (np.arctan2(dy, dx) % np.pi * 9 / np.pi).astype(int) % 9

    def blocks(a):
        return a.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(256, 256)

    hist = np.stack([blocks(mag * (angle == j)).sum(1) for j in range(9)], axis=1)
    hist /= np.linalg.norm(hist, axis=1, keepdims=True) + 1e-6
    return np.column_stack([hist, blocks(gray).mean(1), blocks(gray).std(1), blocks(mag).mean(1)])


def train_data(z, category):
    prefix = f"Image_Anomaly_Detection/{category}/train/"
    paths, labels, stats, gradients = [], [], [], []
    for label, name in enumerate(("good", "bad")):
        files = sorted(f for f in z.namelist() if f.startswith(prefix + name + "/") and f.endswith(".png"))
        assert len(files) == (200, 50)[label]
        for f in files:
            with z.open(f) as stream, Image.open(stream) as im:
                stats.append(extract(im))
                gradients.append(directional(im))
            paths.append(f)
            labels.append(label)
    return np.asarray(paths), np.asarray(labels), {"Stats": np.stack(stats), "Gradient": np.stack(gradients)}


def main():
    OUT.mkdir(exist_ok=True)
    rows, predictions = [], []
    with course_data(DATA) as z, threadpool_limits(1):
        for category in ("hazelnut", "zipper"):
            paths, y, features = train_data(z, category)
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
            for fold, (train, val) in enumerate(splitter.split(paths, y), 1):
                fit = train[y[train] == 0]
                assert len(fit) == 160 and np.bincount(y[val]).tolist() == [40, 10]
                for name, x in features.items():
                    scores, _ = score_memory(x[fit], x[val])
                    rows.append(dict(category=category, fold=fold, method=name,
                                     AP=average_precision_score(y[val], scores),
                                     AUC=roc_auc_score(y[val], scores)))
                    predictions.append(pd.DataFrame(dict(category=category, fold=fold, method=name,
                                                         path=paths[val], label=y[val], score=scores)))
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "feature_cv.csv", index=False, lineterminator="\n")
    pd.concat(predictions).to_csv(OUT / "feature_scores.csv", index=False, lineterminator="\n")
    print(results.groupby(["category", "method"])[["AP", "AUC"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
