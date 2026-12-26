"""CPU image-level defect baselines. All splits come from the training folders."""
from pathlib import Path
from common.data import course_data
import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.svm import SVC, OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from task4_thyroid.run import evaluate, plt

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).parent/"results"
DATA=ROOT.parent/"DM_2026_Dataset"/"Image_Anomaly_Detection.zip"


def descriptor(image):
    gray=np.asarray(image.convert("L").resize((192,192)),dtype=float)/255
    dy,dx=np.gradient(gray)
    mag=np.hypot(dx,dy)
    angle=(np.arctan2(dy,dx)%np.pi*9/np.pi).astype(int)%9
    def blocks(a):
        return a.reshape(12,16,12,16).transpose(0,2,1,3).reshape(144,256)
    hist=np.stack([blocks(mag*(angle==j)).sum(1) for j in range(9)],axis=1)
    hist/=np.linalg.norm(hist,axis=1,keepdims=True)+1e-6
    return np.column_stack([hist,blocks(gray).mean(1),blocks(gray).std(1),blocks(mag).mean(1)])


def detect(good,bad,test):
    fit,cal=train_test_split(good,test_size=.2,random_state=2026)
    bad_fit,bad_cal=train_test_split(bad,test_size=.2,random_state=2026)
    query=np.concatenate([cal,test])
    # Largest three standardized block deviations from the normal template.
    z=(query-fit.mean(0))/(fit.std(0)+.02)
    local=np.sqrt((z*z).mean(2))
    yield "Local",np.sort(local,axis=1)[:,-3:].mean(1),len(cal)
    flat=lambda a:a.reshape(len(a),-1)
    scale=StandardScaler().fit(flat(fit))
    svm=OneClassSVM(nu=.05).fit(scale.transform(flat(fit)))
    yield "OCSVM",-svm.score_samples(scale.transform(flat(query))),len(cal)
    train=flat(np.concatenate([fit,bad_fit]))
    scale=StandardScaler().fit(train)
    clf=SVC(class_weight="balanced").fit(scale.transform(train),np.r_[np.zeros(len(fit)),np.ones(len(bad_fit))])
    values=clf.decision_function(scale.transform(flat(np.concatenate([cal,bad_cal,test]))))
    yield "SVC",values,len(cal)+len(bad_cal)


def main():
    OUT.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    rows=[]
    with course_data(DATA) as z:
        prefix="Image_Anomaly_Detection/"
        labels=json.loads(z.read(prefix+"image_anomaly_labels.json"))
        for cat,ax in zip(["hazelnut","zipper"],axes):
            def read(split):
                files=sorted(p for p in z.namelist() if p.startswith(prefix+cat+"/"+split+"/") and p.endswith(".png"))
                features=[]
                for p in files:
                    with z.open(p) as f:
                        features.append(descriptor(Image.open(f)))
                return files,np.array(features)
            _,good=read("train/good")
            _,bad=read("train/bad")
            paths,test=read("test")
            assert (len(good),len(bad))==(200,50)
            output=pd.DataFrame({"path":paths})
            for model,v,n in detect(good,bad,test):
                if model=="SVC":
                    f,t,thresholds=roc_curve(np.r_[np.zeros(40),np.ones(10)],v[:n])
                    cutoff=np.nextafter(thresholds[1:][np.argmax((t-f)[1:])],-np.inf)
                else:
                    cutoff=np.quantile(v[:n],.95,method="higher")
                score=v[n:]
                y=np.array([int(labels[p[len(prefix):]]["label"]=="bad") for p in paths])
                output[model]=score
                rows.append(dict(category=cat,model=model,cutoff=cutoff,**evaluate(y,score,cutoff)))
                p,r,_=precision_recall_curve(y,score)
                ax.step(r,p,where="post",label=model)
            output["label"]=y
            output.to_csv(OUT/f"{cat}.csv",index=False)
            ax.axhline(y.mean(),ls=":",color="gray")
            ax.set(title=cat,xlabel="Recall",ylabel="Precision")
            ax.legend()
    fig.savefig(OUT/"pr.png",dpi=150)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"metrics.csv",index=False)
    print(df.round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(4):
        main()
