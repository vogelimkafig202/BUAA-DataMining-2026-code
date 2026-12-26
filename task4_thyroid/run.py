from pathlib import Path
from common.data import course_data
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics as m
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from common.anomaly import scores, calibrate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "DM_2026_Dataset" / "thyroid.zip"
OUT = Path(__file__).parent / "results"


def detect(train, test, seed=2026):
    fit, cal = train_test_split(train, test_size=.2, random_state=seed)
    scaler = StandardScaler().fit(fit)
    query = scaler.transform(np.vstack([cal, test]))
    raw = dict(scores(scaler.transform(fit), query, seed))
    raw["MeanRank"] = np.mean([calibrate(v, len(cal)) for v in raw.values()], axis=0)
    for name, v in raw.items():
        for q in (.90, .95, .975, .99):
            cutoff = np.quantile(v[:len(cal)], q, method="higher")
            yield name, q, cutoff, v[len(cal):]


def evaluate(y, score, cutoff):
    pred = score > cutoff
    tn, fp, fn, tp = m.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(AP=m.average_precision_score(y, score), AUC=m.roc_auc_score(y, score),
                precision=m.precision_score(y, pred, zero_division=0),
                recall=m.recall_score(y, pred), F1=m.f1_score(y, pred),
                accuracy=m.accuracy_score(y, pred), TN=tn, FP=fp, FN=fn, TP=tp)


def main():
    OUT.mkdir(exist_ok=True)
    with course_data(DATA) as z:
        train, test = [pd.read_csv(z.open(f"thyroid/{part}-set.csv")) for part in ("train", "test")]
    y = test.pop("label").to_numpy()
    if not train.columns.equals(test.columns) or set(y) != {0, 1}:
        raise ValueError("Unexpected schema or labels")
    if not np.isfinite(np.vstack([train, test])).all():
        raise ValueError("Non-finite features")
    train.describe().T.to_csv(OUT / "train_stats.csv")
    rows, predictions = [], pd.DataFrame({"label": y})
    fig, (pr, roc) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    with threadpool_limits(limits=4):
        for name, q, cutoff, score in detect(train.to_numpy(), test.to_numpy()):
            rows.append(dict(model=name, q=q, cutoff=cutoff, **evaluate(y, score, cutoff)))
            if q == .95:
                predictions[name] = score
                predictions[name + "_pred"] = (score > cutoff).astype(int)
                p, r, _ = m.precision_recall_curve(y, score)
                pr.step(r, p, where="post", label=name)
                f, t, _ = m.roc_curve(y, score)
                roc.plot(f, t, label=name)
    pr.axhline(y.mean(), ls=":", color="grey")
    roc.plot([0, 1], [0, 1], ":", color="grey")
    pr.set(xlabel="Recall", ylabel="Precision", title="Thyroid | Precision-recall")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    roc.legend(loc="lower right")
    fig.savefig(OUT / "curves.png", dpi=180)
    plt.close(fig)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "sensitivity.csv", index=False)
    primary = results[results.q == .95]
    primary.to_csv(OUT / "metrics.csv", index=False)
    print(primary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
