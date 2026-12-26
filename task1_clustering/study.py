"""Ablations and robustness on the fixed cluster dataset."""
import json
from pathlib import Path
from common.data import course_data
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn import metrics
from threadpoolctl import threadpool_limits
from .run import features, DATA, OUT, plt


def main():
    OUT.mkdir(exist_ok=True)
    files, data = features(False)
    rng = np.random.default_rng(2026)
    extra = {name:[] for name in ("Gray","Light10","Light25","Light40")}
    with course_data(DATA) as z:
        for path in files:
            with z.open(path) as f:
                img = Image.open(f).convert("RGB").resize((128,128))
            extra["Gray"].append(np.array(img.convert("L").histogram()).reshape(16,16).sum(1))
            u = rng.uniform(-1,1)
            for level in (10,25,40):
                pixels = (np.asarray(img)*(1+u*level/100)).clip(0,255).astype("uint8")
                extra[f"Light{level}"].append(np.array(Image.fromarray(pixels).histogram()).reshape(48,16).sum(1))
    data["Gradient"] = data["Texture"][:,48:]
    data.update(extra)
    runs = []
    for name, values in data.items():
        x = StandardScaler().fit_transform(values)
        if name=="Texture":
            base = x
        for dim in ([0,2,4,8,16,32] if name=="Texture" else [0]):
            a = PCA(dim,svd_solver="full").fit_transform(x) if dim else x
            for seed in range(2026,2031):
                models = {"KMeans":KMeans(6,n_init=20,random_state=seed)}
                if name=="Texture" and dim==0:
                    models["GMM"] = GaussianMixture(6,covariance_type="diag",n_init=5,random_state=seed)
                    if seed==2026:
                        models["Ward"] = AgglomerativeClustering(6)
                for method, model in models.items():
                    pred = model.fit_predict(a)
                    runs.append((name,dim,seed,method,pred,metrics.silhouette_score(a,pred)))
    ks = []
    for k in range(2,11):
        for seed in range(2026,2031):
            km = KMeans(k,n_init=20,random_state=seed).fit(base)
            ks.append((k,seed,metrics.silhouette_score(base,km.labels_),km.inertia_))
    sweep = pd.DataFrame(ks,columns=["k","seed","silhouette","inertia"])
    sweep.to_csv(OUT/"clusters.csv",index=False)
    coords = [PCA(2).fit_transform(base),TSNE(random_state=2026,perplexity=30).fit_transform(base)]
    with course_data(DATA) as z:
        labels = json.loads(z.read("Cluster/cluster_labels.json"))
    names,y = np.unique([labels[Path(p).name] for p in files],return_inverse=True)
    rows=[]
    for name,dim,seed,method,pred,sil in runs:
        cm=metrics.confusion_matrix(y,pred)
        acc=cm[linear_sum_assignment(-cm)].sum()/len(y)
        rows.append((name,dim,seed,method,sil,acc,metrics.adjusted_rand_score(y,pred),metrics.normalized_mutual_info_score(y,pred)))
    df=pd.DataFrame(rows,columns=["feature","dim","seed","method","sil","ACC","ARI","NMI"])
    df.to_csv(OUT/"ablation.csv",index=False)
    avg=df.groupby(["feature","method","dim"])[["ACC","ARI","NMI","sil"]].mean()
    print(avg.round(4))
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for ax,xy,title in zip(axes[0],coords,["PCA","t-SNE"]):
        for i,label in enumerate(names):
            ax.scatter(*xy[y==i].T,s=10,alpha=.75,label=label)
        ax.set(title=title+" | RGB + gradients",xticks=[],yticks=[])
    axes[0,1].legend(fontsize=8,ncols=2)
    curve=sweep.groupby("k").silhouette.mean()
    print(curve)
    axes[1,0].plot(curve.index,curve,"o-",color="#186786")
    axes[1,0].set(xlabel="Clusters",ylabel="Mean silhouette",title="K-means | RGB + gradients")
    axes[1,1].plot([0,10,25,40],[avg.loc[(f,"KMeans",0),"ACC"] for f in ("Color","Light10","Light25","Light40")],"o-",color="#bb532b")
    axes[1,1].set(xlabel="Maximum brightness change (%)",ylabel="Mean ACC",ylim=(0,1.05),title="RGB | per-image brightness jitter")
    fig.savefig(OUT/"analysis.png",dpi=160)


if __name__=="__main__":
    with threadpool_limits(4):
        main()
