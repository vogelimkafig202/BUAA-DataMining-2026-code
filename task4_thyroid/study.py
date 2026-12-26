"""CPU replication across splits. Test labels are used only after scoring."""
import torch
from torch import nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from common.data import course_data
from common.anomaly import scores, calibrate
from .run import DATA, OUT, evaluate

SEEDS = range(2026, 2031)
TRANSFORMS = {"Standard": StandardScaler, "YeoJohnson": PowerTransformer}


def autoencoder(x, query, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 3),
                        nn.Linear(3, 12), nn.ReLU(), nn.Linear(12, 6))
    opt = torch.optim.Adam(net.parameters(), lr=.003, weight_decay=.0001)
    data = torch.tensor(x, dtype=torch.float32)
    losses = []
    for _ in range(80):
        total = 0
        for batch in data[torch.randperm(len(data))].split(128):
            opt.zero_grad()
            loss = (net(batch) - batch).square().mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        losses.append(total / len(data))
    with torch.no_grad():
        q = torch.tensor(query, dtype=torch.float32)
        return (net(q) - q).square().mean(1).numpy(), losses


def load():
    with course_data(DATA) as z:
        train, test = [pd.read_csv(z.open(f"thyroid/{p}-set.csv")) for p in ("train","test")]
    y = test.pop("label").to_numpy()
    assert test.columns.equals(train.columns) and set(y) == {0,1}
    assert np.isfinite(np.vstack([train,test])).all()
    return train.to_numpy(), test.to_numpy(), y


def main():
    OUT.mkdir(exist_ok=True)
    train, test, y = load()
    rows, history, examples = [], [], {}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            fit, cal = train_test_split(train, test_size=.2, random_state=seed)
            n = len(cal)
            for transform, factory in TRANSFORMS.items():
                scaler = factory().fit(fit)
                x = scaler.transform(fit)
                query = scaler.transform(np.vstack([cal, test]))
                raw = dict(scores(x, query, seed))
                raw["MeanRank"] = np.mean([calibrate(v, n) for v in raw.values()], axis=0)
                raw["AE"], loss = autoencoder(x, query, seed)
                history.extend((seed, transform, i, v) for i,v in enumerate(loss, 1))
                for model, values in raw.items():
                    assert np.isfinite(values).all()
                    if seed == SEEDS.start:
                        examples[transform + "_" + model] = values[n:]
                    for q in (.90, .95, .975, .99):
                        threshold = np.quantile(values[:n], q, method="higher")
                        rows.append(dict(seed=seed, transform=transform, model=model, q=q,
                                         cutoff=threshold, **evaluate(y, values[n:], threshold)))
    df = pd.DataFrame(rows)
    assert len(df)==280 and (df[["TN","FP","FN","TP"]].sum(axis=1)==len(y)).all()
    df.to_csv(OUT/"trials.csv", index=False)
    pd.DataFrame(history,columns=["seed","transform","epoch","loss"]).to_csv(OUT/"loss.csv",index=False)
    pd.DataFrame(examples).to_csv(OUT/"scores.csv",index=False)
    summary = df.groupby(["transform","model","q"])[["AP","AUC","precision","recall","F1","accuracy","FP","FN"]].agg(["mean","std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT/"summary.csv")
    print(summary.xs(.95,level="q").round(4).to_string())


if __name__ == "__main__":
    main()
