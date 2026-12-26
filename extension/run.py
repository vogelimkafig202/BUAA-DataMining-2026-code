"""Run task2_image_anomaly.patch first to obtain the image metrics."""
import numpy as np
import pandas as pd
from common.memory import score_memory
from task4_thyroid.study import load,train_test_split,evaluate
from task2_image_anomaly.run import OUT as IMAGES,plt
from pathlib import Path


def main():
    train,test,y=load()
    fit,cal=train_test_split(train,test_size=.2,random_state=2026)
    values,_=score_memory(fit[:,None,:],np.vstack([cal,test])[:,None,:])
    cutoff=np.quantile(values[:len(cal)],.95,method="higher")
    thyroid=dict(category="thyroid",cutoff=cutoff,**evaluate(y,values[len(cal):],cutoff))
    results=pd.concat([pd.read_csv(IMAGES/"patch.csv"),pd.DataFrame([thyroid])],ignore_index=True)
    assert (results[["TN","FP","FN","TP"]].sum(axis=1).to_numpy()==[55,47,1933]).all()
    out=Path(__file__).parent/"results"
    out.mkdir(exist_ok=True)
    results.to_csv(out/"comparison.csv",index=False)
    print(results.round(4).to_string(index=False))
    ax=results.set_index("category")[["AUC","AP","recall","F1"]].plot.bar(rot=0,ylim=(0,1.2))
    ax.legend(ncols=4,loc="upper center")
    plt.tight_layout()
    plt.savefig(out/"comparison.png",dpi=160)


if __name__=="__main__":
    main()
