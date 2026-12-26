"""Repeated training-only holdouts conditional on the fixed memory and k=m=3."""
from common.data import course_data
from sklearn.metrics import roc_curve
from common.memory import score_memory
from .optimize import read,DATA,OUT,np,pd,plt,train_test_split,evaluate


def main():
    OUT.mkdir(exist_ok=True)
    with course_data(DATA) as z:
        _,normal=read(z,"hazelnut","train/good")
        _,bad=read(z,"hazelnut","train/bad")
    fit,hold=train_test_split(normal,test_size=40,random_state=2026)
    score,_=score_memory(fit,np.concatenate([hold,bad]))
    y=np.r_[np.zeros(len(hold)),np.ones(len(bad))]
    rows=[]
    for seed in range(100):
        cal,val=train_test_split(np.arange(len(y)),stratify=y,test_size=.5,random_state=seed)
        f,t,thr=roc_curve(y[cal],score[cal],drop_intermediate=False)
        cutoff=thr[1:][np.argmax((t-f)[1:])]
        rows.append(dict(seed=seed,cutoff=cutoff,**evaluate(y[val],score[val],np.nextafter(cutoff,-np.inf))))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"stability.csv",index=False)
    print(df[["cutoff","F1","recall","precision"]].quantile([.10,.25,.50,.75,.90]))
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    axes[0].hist(df.cutoff,bins=16,color="#246889")
    axes[0].set(xlabel="Calibration threshold",ylabel="Splits")
    axes[1].scatter(df.cutoff,df.F1,alpha=.5,color="#ae482b")
    axes[1].set(xlabel="Calibration threshold",ylabel="Holdout F1")
    fig.savefig(OUT/"stability.png",dpi=160)


if __name__=="__main__":
    main()
