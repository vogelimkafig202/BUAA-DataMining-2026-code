"""Strictly causal one-step weather baselines, evaluated in ppm."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).parent/"results"
DATA=OUT.parents[2]/"DM_2026_Dataset"/"weather.csv"


def windows():
    df=pd.read_csv(DATA,parse_dates=["date"]).drop_duplicates().set_index("date").sort_index()
    assert df.index.is_unique and df.columns[-1]=="CO2 (ppm)" and df.shape[1]==21
    df=df.asfreq("10min").replace(-9999,np.nan)
    # Keep original targets. Only short input gaps can use past observations.
    x=np.lib.stride_tricks.sliding_window_view(df.ffill(limit=2).to_numpy(),12,axis=0)[:-1].transpose(0,2,1)
    y=df.iloc[12:,-1].to_numpy()
    ok=np.isfinite(x).all(axis=(1,2)) & np.isfinite(y)
    times=df.index[12:][ok]
    split=np.searchsorted(df.index[[int(len(df)*.7),int(len(df)*.85)]],times,side="right")
    return x[ok],y[ok],times,split


def main():
    OUT.mkdir(exist_ok=True)
    x,y,t,split=windows()
    fit=split==0
    assert x.shape[1:]==(12,21) and np.all(np.diff(split)>=0)
    scale=StandardScaler().fit(x[fit].reshape(-1,21))
    a=scale.transform(x.reshape(-1,21)).reshape(len(y),-1)
    last=x[:,-1,-1]
    forecasts={"Persistence":last}
    for name,model in [("Ridge",Ridge(alpha=10)),("HistGB",HistGradientBoostingRegressor(max_iter=100,
                        max_leaf_nodes=15,early_stopping=False,random_state=2026))]:
        model.fit(a[fit],y[fit]-last[fit])
        forecasts[name]=last+model.predict(a)
    rows=[]
    for i,title in [(1,"validation"),(2,"test")]:
        sel=split==i
        for name,v in forecasts.items():
            rows.append(dict(split=title,model=name,MAE=mean_absolute_error(y[sel],v[sel]),
                             RMSE=root_mean_squared_error(y[sel],v[sel]),R2=r2_score(y[sel],v[sel])))
    results=pd.DataFrame(rows)
    print(np.bincount(split),results.round(4))
    results.to_csv(OUT/"metrics.csv",index=False)
    output=pd.DataFrame(dict(actual=y,**forecasts),index=t)
    output[split==2].to_csv(OUT/"test.csv")
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained")
    sample=output[split==2].iloc[:288]
    sample.plot(ax=axes[0],ylabel="CO2 (ppm)",title="First 288 test targets")
    sample.drop(columns="actual").sub(sample.actual,axis=0).plot(ax=axes[1],ylabel="Error (ppm)")
    fig.savefig(OUT/"forecast.png",dpi=150)


if __name__=="__main__":
    with threadpool_limits(4):
        main()
