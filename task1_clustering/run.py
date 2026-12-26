"""Run with python -m task1_clustering.run [--deep]."""
import argparse
import hashlib
import json
from pathlib import Path
from common.data import course_data, crc
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize, StandardScaler
from sklearn import metrics
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent/"DM_2026_Dataset"/"Cluster.zip"
OUT = Path(__file__).parent/"results"


def describe(small):
    """48 RGB counts and 16 magnitude-weighted gradient counts."""
    color = np.array(small.histogram()).reshape(48, 16).sum(1)
    gray = np.asarray(small.convert("L"), dtype=float)
    dy, dx = np.gradient(gray)
    texture = np.histogram(np.arctan2(dy, dx), bins=16, range=(-np.pi, np.pi),
                           weights=np.hypot(dy, dx))[0]
    return color, texture


def features(deep):
    with course_data(DATA) as z:
        files = sorted(p for p in z.namelist() if p.startswith("Cluster/dataset/") and p.endswith(".png"))
        assert len(files)==600
        key = hashlib.sha256(str([(p,crc(z, p)) for p in files]).encode()).hexdigest()[:16]
        cache = ROOT/".cache"/f"cluster-v1-{key}-{deep}.npz"
        cache.parent.mkdir(exist_ok=True)
        if cache.exists():
            with np.load(cache) as a:
                return files, dict(a)
        if deep:
            import torch
            from torchvision.models import resnet18, ResNet18_Weights
            torch.set_num_threads(6)
            weights = ResNet18_Weights.DEFAULT
            local = cache.parent/Path(weights.url).name
            folder = cache.parent/"weights"
            if local.exists() and hashlib.sha256(local.read_bytes()).hexdigest().startswith("f37072fd"):
                folder = cache.parent
            state = torch.hub.load_state_dict_from_url(weights.url, model_dir=str(folder),
                                                       check_hash=True, weights_only=True)
            net = resnet18()
            net.load_state_dict(state)
            net.fc = torch.nn.Identity()
            net.eval()
            preprocess = weights.transforms()
        color, texture, vectors, batch = [], [], [], []
        for path in files:
            with z.open(path) as f:
                img = Image.open(f).convert("RGB")
            small = img.resize((128,128))
            hist, gradient = describe(small)
            color.append(hist)
            texture.append(gradient)
            if deep:
                batch.append(preprocess(img))
                if len(batch)==16 or path==files[-1]:
                    with torch.inference_mode():
                        vectors.append(net(torch.stack(batch)).numpy())
                    batch.clear()
        values = dict(Color=np.array(color), Texture=np.column_stack([color,texture]))
        if deep:
            values["ResNet18"] = np.vstack(vectors)
        np.savez(cache, **values)
        return files, values


def main(deep):
    OUT.mkdir(exist_ok=True)
    files, data = features(deep)
    runs = []
    for name, features_ in data.items():
        x = normalize(features_) if name=="ResNet18" else StandardScaler().fit_transform(features_)
        for dim in (0, 32):
            a = PCA(dim, svd_solver="full").fit_transform(x) if dim else x
            for seed in range(2026,2031):
                pred = KMeans(6, random_state=seed, n_init=20).fit_predict(a)
                runs.append((name, dim, seed, pred, metrics.silhouette_score(a,pred)))
    with course_data(DATA) as z:
        labels = json.loads(z.read("Cluster/cluster_labels.json"))
    classes,y = np.unique([labels[Path(p).name] for p in files],return_inverse=True)
    assert len(classes)==6 and (np.bincount(y)==100).all()
    rows = []
    fig, axes = plt.subplots(1,len(data),figsize=(5*len(data),4.3),layout="constrained")
    for name, dim, seed, pred, sil in runs:
        cm = metrics.confusion_matrix(y,pred)
        _, cols = linear_sum_assignment(-cm)
        cm = cm[:,cols]
        acc = cm.trace()/len(y)
        rows.append(dict(feature=name,pca=dim,seed=seed,ACC=acc,silhouette=sil,
                         ARI=metrics.adjusted_rand_score(y,pred),NMI=metrics.normalized_mutual_info_score(y,pred)))
        if seed==2026 and dim==0:
            ax = axes[list(data).index(name)]
            ax.imshow(cm,cmap="Blues",vmin=0,vmax=100)
            for (i,j), value in np.ndenumerate(cm):
                ax.text(j,i,str(value),ha="center",va="center",color="white" if value>60 else "black")
            ax.set(xticks=range(6),yticks=range(6),yticklabels=classes,title=f"{name} | ACC {acc:.1%}",
                   xlabel="Aligned cluster", ylabel="True class")
            ax.set_xticklabels(classes,rotation=40,ha="right")
    fig.savefig(OUT/"confusion.png",dpi=160)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"trials.csv",index=False)
    print(df.drop(columns="seed").groupby(["feature","pca"]).mean().round(4))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep",action="store_true")
    with threadpool_limits(limits=4):
        main(parser.parse_args().deep)
