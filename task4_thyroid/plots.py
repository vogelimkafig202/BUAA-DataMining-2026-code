"""Generate report figures from the fixed experiment outputs."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .study import load, OUT, SEEDS
import matplotlib.pyplot as plt

BLUE, ORANGE = "#176584", "#cf542e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation":"left","axes.titleweight":"bold"})
train,test,y = load()
df = pd.read_csv(OUT/"trials.csv")
summary = pd.read_csv(OUT/"summary.csv")
scores = pd.read_csv(OUT/"scores.csv")
loss = pd.read_csv(OUT/"loss.csv")
main = df.query("seed==2026 and q==0.95")
assert len(df.drop_duplicates(["model","seed","transform","q"]))==280
assert len(loss)==800
for row in main.itertuples():
    v = scores[row.transform+"_"+row.model]
    assert np.array_equal(confusion_matrix(y,v>row.cutoff).ravel(),[row.TN,row.FP,row.FN,row.TP])


def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=170)
    plt.close(fig)


fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
for ax, metric in zip(axes,["AP","recall","F1"]):
    for offset, (label,c) in enumerate([("Standard",BLUE),("YeoJohnson",ORANGE)]):
        sub = summary.query("q==0.95 and transform==@label").sort_values("model")
        ix = np.arange(len(sub))
        ax.errorbar(sub[metric+"_mean"],ix+.2*offset,xerr=sub[metric+"_std"],fmt="o",
                    color=c,capsize=3,label=label)
    ax.set(yticks=ix+.1, yticklabels=sub.model if metric=="AP" else [""]*7,
           title=metric,xlim=(0,1.04))
    ax.grid(axis="x",alpha=.2)
axes[0].legend(loc="lower left",bbox_to_anchor=(0,-.28),ncols=2)
fig.suptitle("Five splits  |  Mean and sample SD  |  Calibration quantile 0.95")
save(fig,"comparison")

fig, (a,b,c,d) = plt.subplots(1,4,figsize=(15,3.8),layout="constrained")
fit,_ = train_test_split(train,test_size=.2,random_state=2026)
scaler = StandardScaler().fit(fit)
z = scaler.transform(fit)
a.boxplot(z,showfliers=False)
a.set(title="Normal fit set",xlabel="Feature (outliers hidden)",ylabel="Standardized value")
pc = PCA(2).fit(z)
xy = pc.transform(scaler.transform(test))
for cls,col,label in [(0,BLUE,"Normal"),(1,ORANGE,"Positive")]:
    b.scatter(*xy[y==cls].T,s=9,alpha=.55,c=col,label=label)
b.set(title="Test projection",xlabel="PC1",ylabel="PC2")
b.legend()
for key,col in [("Standard",BLUE),("YeoJohnson",ORANGE)]:
    h = loss[loss["transform"]==key].groupby("epoch").loss.mean()
    c.plot(h.index,h,color=col,label=key)
c.set(title="Autoencoder",xlabel="Epoch",ylabel="Mean training MSE",yscale="log")
c.legend()
sub = summary.query("model=='IsolationForest' and transform=='Standard'")
for key,col in [("precision",BLUE),("recall",ORANGE),("F1","#366941")]:
    d.plot(sub.q,sub[key+"_mean"],"o-",color=col,label=key)
d.set(title="Isolation Forest",xlabel="Calibration quantile",ylim=(0,1.05))
d.legend()
save(fig,"diagnostics")

fig, axes = plt.subplots(2,3,figsize=(12,6.6),layout="constrained")
for (a,b,c),key,model in zip(axes,["Standard","YeoJohnson"],["IsolationForest","OCSVM"]):
    row = main.query("transform==@key and model==@model").iloc[0]
    v = scores[key+"_"+model]
    edges = np.linspace(v.min(),v.max(),38)
    for cls,col,label in [(0,BLUE,"Normal"),(1,ORANGE,"Positive")]:
        a.hist(v[y==cls],bins=edges,color=col,alpha=.8,label=label)
    a.axvline(row.cutoff,color="black",ls="--")
    a.set(title=key+" / "+model,xlabel="Score | dashed = cutoff",ylabel="Count",yscale="log")
    a.legend()
    cm = confusion_matrix(y,v>row.cutoff)
    b.imshow(cm,cmap="Blues")
    for (i,j),v0 in np.ndenumerate(cm):
        b.text(j,i,str(v0),ha="center",va="center",color="white" if v0>1000 else "black",fontsize=13)
    b.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="True",title="Seed 2026")
    p,r,_ = precision_recall_curve(y,v)
    c.step(r,p,where="post",color=BLUE)
    c.axhline(y.mean(),color=ORANGE,ls=":")
    c.set(title=f"Precision-recall  |  AP {row.AP:.3f}",xlabel="Recall",ylabel="Precision")
save(fig,"decisions")
