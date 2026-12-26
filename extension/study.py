"""Common unsupervised baselines, fixed train/calibration splits, no defect training."""
from pathlib import Path
from common.data import course_data
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from common.memory import neighbors
from task4_thyroid.study import load,evaluate
from task2_image_anomaly.optimize import read,DATA,ROOT,plt


def datasets():
    with course_data(DATA) as z:
        labels=json.loads(z.read(ROOT+"image_anomaly_labels.json"))
        for cat in ("hazelnut","zipper"):
            _,normal=read(z,cat,"train/good")
            paths,test=read(z,cat,"test")
            yield cat,normal,test,np.array([int(labels[p[len(ROOT):]]["label"]=="bad") for p in paths])
    x,t,y=load()
    yield "thyroid",x[:,None,:],t[:,None,:],y


def main():
    out=Path(__file__).parent/"results"
    out.mkdir(exist_ok=True)
    rows=[]
    for name,x,t,y in datasets():
        fit,cal=train_test_split(x,test_size=.2,random_state=2026)
        query=np.concatenate([cal,t])
        d=neighbors(fit,query,9)
        size=x.shape[-1]
        z=StandardScaler().fit(fit.reshape(-1,size)).transform(query.reshape(-1,size))
        methods={"Centroid":np.linalg.norm(z,axis=1).reshape(query.shape[:2])}
        methods.update({f"KNN{k}":d[:,:,:k].mean(2) for k in [1,3,9]})
        for method,local in methods.items():
            for pooling in (["top3","max","mean"] if name!="thyroid" else ["top3"]):
                scores={"top3":np.sort(local,axis=1)[:,-3:].mean(1),
                        "max":local.max(1),"mean":local.mean(1)}[pooling]
                for q in [.90,.95,.975]:
                    cutoff=np.quantile(scores[:len(cal)],q,method="higher")
                    rows.append(dict(category=name,method=method,pooling=pooling,q=q,cutoff=cutoff,
                                     **evaluate(y,scores[len(cal):],cutoff)))
    df=pd.DataFrame(rows)
    assert len(df)==84
    df.to_csv(out/"study.csv",index=False)
    primary=df.query("pooling=='top3' and q==0.95")
    print(primary[["category","method","AUC","AP","recall","F1"]].round(4).to_string(index=False))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,metric in zip(axes,["AP","recall"]):
        primary.pivot(index="category",columns="method",values=metric).plot.bar(ax=ax,rot=0,ylim=(0,1.05),legend=False)
        ax.set(title=metric,xlabel="")
    axes[1].legend(bbox_to_anchor=(1,1))
    fig.savefig(out/"methods.png",dpi=170)


if __name__=="__main__":
    with threadpool_limits(3):
        main()
