"""Paired feature ablation on a fixed time split."""
from .phases import partition, save_diagnostics
from .recurrent import train, torch, nn
from .run import (windows, OUT, np, pd, plt, StandardScaler, mean_absolute_error,
                  root_mean_squared_error,r2_score)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    x,y,t,s=windows()
    fit,val,test=[s==i for i in range(3)]
    last=x[:,-1,-1]
    a=StandardScaler().fit(x[fit].reshape(-1,21)).transform(x.reshape(-1,21)).reshape(x.shape)
    a=torch.tensor(a,dtype=torch.float32)
    delta=torch.tensor(y-last,dtype=torch.float32)
    rows=[]
    pred=pd.DataFrame(dict(actual=y[test],previous=last[test]),index=t[test])
    threshold, rapid = partition(y, last, s)
    for seed in range(2026,2031):
        for cls in (nn.GRU,nn.LSTM):
            for features,data in [("All",a),("CO2",a[:,:,-1:].contiguous())]:
                v,epoch,best,_=train(cls,data,delta,fit,val,test,last,seed)
                pred[f"{cls.__name__}_{features}_{seed}"]=v
                rows.append(dict(seed=seed,model=cls.__name__,features=features,epoch=epoch,
                                 val_RMSE=best,MAE=mean_absolute_error(y[test],v),
                                 RMSE=root_mean_squared_error(y[test],v),R2=r2_score(y[test],v),
                                 rapid_MAE=np.abs(y[test]-v)[rapid].mean()))
                pd.DataFrame(rows).to_csv(OUT/"ablation.csv",index=False,lineterminator="\n")
                print(seed,cls.__name__,features,epoch,flush=True)
    pred.to_csv(OUT/"ablation_predictions.csv",lineterminator="\n")
    df, stats, _ = save_diagnostics()
    print(stats.round(5).to_string(), rapid.sum(), threshold)
    fig,axes=plt.subplots(1,2,figsize=(8,4),layout="constrained",sharey=True)
    for ax,cls in zip(axes,["GRU","LSTM"]):
        table=df[df.model==cls].pivot(index="seed",columns="features",values="RMSE")
        for seed,r in table.iterrows():
            ax.plot(["CO2","All"],r[["CO2","All"]],"o-",label=str(seed))
        ax.set(title=cls,ylabel="Test RMSE (ppm)")
    axes[1].legend(bbox_to_anchor=(1,1))
    fig.savefig(OUT/"paired.png",dpi=170)


if __name__=="__main__":
    main()
