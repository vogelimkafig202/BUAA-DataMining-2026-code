"""Training-only selection of neighborhood, pooling, then operating point."""
import json
from common.data import course_data, crc
from PIL import Image
from sklearn.metrics import roc_curve, average_precision_score
from common.memory import neighbors
from .patch import extract
from .run import np,pd,plt,DATA,OUT,train_test_split,evaluate

ROOT="Image_Anomaly_Detection/"


def read(z,cat,split):
    files=sorted(p for p in z.namelist() if p.startswith(f"{ROOT}{cat}/{split}/") and p.endswith(".png"))
    cache=OUT.parents[1]/".cache"
    cache.mkdir(exist_ok=True)
    key=sum(crc(z, p)*(j+1) for j,p in enumerate(files))
    file=cache/f"patch-v1-{cat}-{key}.npy"
    if not file.exists():
        vectors=[]
        for p in files:
            with z.open(p) as f:
                vectors.append(extract(Image.open(f)))
        np.save(file,vectors)
    return files,np.load(file)


def pool(dist,k,top):
    return np.sort(dist[:,:,:k].mean(2),axis=1)[:,-top:].mean(1)


def main():
    OUT.mkdir(exist_ok=True)
    with course_data(DATA) as z:
        _,good=read(z,"hazelnut","train/good")
        _,bad=read(z,"hazelnut","train/bad")
        assert (len(good),len(bad))==(200,50)
        fit,hold=train_test_split(good,test_size=40,random_state=2026)
        bad1,bad2=train_test_split(bad,test_size=25,random_state=2026)
        y=np.r_[np.zeros(20),np.ones(25)]
        dist=neighbors(fit,np.concatenate([hold[:20],bad1,hold[20:],bad2]),9)
        trials=[]
        for k in [3,1,9]:
            for top in [3,1,8,16]:
                score=pool(dist[:45],k,top)
                trials.append(dict(k=k,top=top,AP=average_precision_score(y,score)))
        pd.DataFrame(trials).to_csv(OUT/"selection.csv",index=False)
        best=max(trials,key=lambda r:r["AP"])
        k,top=best["k"],best["top"]
        calibration=pool(dist[45:],k,top)
        f,t,threshold=roc_curve(y,calibration,drop_intermediate=False)
        cutoff=threshold[1:][np.argmax((t-f)[1:])]
        print(best,cutoff)
        paths,test=read(z,"hazelnut","test")
        score=pool(neighbors(fit,test,9),k,top)
        labels=json.loads(z.read(ROOT+"image_anomaly_labels.json"))
        truth=np.array([int(labels[p[len(ROOT):]]["label"]=="bad") for p in paths])
        result=dict(k=k,top=top,cutoff_inclusive=cutoff,**evaluate(truth,score,np.nextafter(cutoff,-np.inf)))
        print(result)
        pd.DataFrame([result]).to_csv(OUT/"optimized.csv",index=False)
        pd.DataFrame(dict(path=paths,label=truth,score=score,pred=(score>=cutoff).astype(int))).to_csv(OUT/"hazelnut_final.csv",index=False)
        fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
        for ax,v,lab,title in zip(axes,[calibration,score],[y,truth],["Calibration","Test"]):
            for i,c in enumerate(["#166682","#cc562f"]):
                a=np.sort(v[lab==i])
                ax.scatter(np.arange(len(a)),a,s=15,color=c,label=["Normal","Defect"][i])
            ax.axhline(cutoff,color="black",ls="--")
            ax.set(title=title,xlabel="Rank within class",ylabel="Anomaly score")
            ax.legend()
        fig.savefig(OUT/"calibration.png",dpi=170)


if __name__=="__main__":
    main()
