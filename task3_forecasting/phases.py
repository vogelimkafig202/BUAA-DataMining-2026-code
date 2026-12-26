"""Retrospective diagnostics of archived one-step predictions, without retraining."""
import numpy as np
import pandas as pd
from .run import OUT, windows


def change_units(y, previous):
    """CO2 readings are recorded in tenths of a ppm. Preserve ties exactly."""
    readings = np.asarray([y, previous]) * 10
    rounded = np.rint(readings)
    if not np.allclose(rounded, readings, atol=1e-8, rtol=0):
        raise ValueError("Unexpected CO2 precision, expected tenths of a ppm")
    actual, last = rounded.astype(np.int64)
    return np.abs(actual - last)


def partition(y, previous, split):
    change = change_units(y, previous)
    threshold = np.quantile(change[split == 0], .90)
    return threshold / 10, change[split == 2] >= threshold


def diagnostics():
    x, y, time, split = windows()
    test = split == 2
    threshold, rapid = partition(y, x[:, -1, -1], split)
    frame = pd.read_csv(OUT / "ablation_predictions.csv", index_col=0, parse_dates=True)
    assert frame.index.equals(time[test])
    np.testing.assert_allclose(frame.actual, y[test], atol=1e-9, rtol=0)
    np.testing.assert_allclose(frame.previous, x[test, -1, -1], atol=1e-9, rtol=0)
    runs = pd.read_csv(OUT / "ablation.csv", float_precision="round_trip")
    assert len(runs) == 20 and not runs.duplicated(["model", "features", "seed"]).any()
    rows = []
    for name in ["previous", *[f"{r.model}_{r.features}_{r.seed}" for r in runs.itertuples()]]:
        if name == "previous":
            model, features, seed = "Persistence", "CO2", 0
        else:
            model, features, seed = name.split("_")
        error = frame[name].to_numpy() - y[test]
        for phase, mask in [("regular", ~rapid), ("rapid", rapid)]:
            rows.append(dict(model=model, features=features, seed=int(seed), phase=phase,
                             threshold_ppm=threshold, n=int(mask.sum()),
                             MAE=np.abs(error[mask]).mean(), RMSE=np.sqrt(np.mean(error[mask]**2))))
        if name != "previous":
            match = (runs.model == model) & (runs.features == features) & (runs.seed == int(seed))
            np.testing.assert_allclose(runs.loc[match, ["MAE", "RMSE"]].to_numpy()[0],
                                       [np.abs(error).mean(), np.sqrt(np.mean(error**2))])
            runs.loc[match, "rapid_MAE"] = rows[-1]["MAE"]
    return runs, pd.DataFrame(rows)


def summary(runs):
    grouped = runs.groupby(["model", "features"])[["val_RMSE", "MAE", "RMSE", "R2", "rapid_MAE"]]
    table = grouped.agg(["mean", "std"])
    table.columns = ["_".join(pair) for pair in table.columns]
    return table


def save_diagnostics():
    runs, results = diagnostics()
    stats = summary(runs)
    runs.to_csv(OUT / "ablation.csv", index=False, lineterminator="\n")
    stats.to_csv(OUT / "ablation_summary.csv", lineterminator="\n")
    results.to_csv(OUT / "phase_metrics.csv", index=False, lineterminator="\n")
    return runs, stats, results


def main():
    _, _, results = save_diagnostics()
    print(results.groupby(["model", "features", "phase"])[["threshold_ppm", "n", "MAE"]].mean())


if __name__ == "__main__":
    main()
