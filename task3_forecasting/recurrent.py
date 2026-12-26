"""Validation early stopping for one-step residual forecasts."""
from copy import deepcopy
import torch
from torch import nn
from .run import windows, OUT, np, pd, plt, StandardScaler, mean_absolute_error, root_mean_squared_error, r2_score


def train(cls,a,delta,fit,val,test,last,seed):
    torch.manual_seed(seed)
    name=cls.__name__
    net=nn.ModuleList([cls(a.shape[-1],32,batch_first=True),nn.Linear(32,1)])
    def predict(batch):
        return net[1](net[0](batch)[0][:,-1]).flatten()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    best=float("inf")
    history=[]
    for epoch in range(1,31):
        net.train()
        for idx in torch.randperm(int(fit.sum())).split(256):
            opt.zero_grad()
            loss=(predict(a[idx])-delta[idx]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            rmse=(predict(a[val])-delta[val]).square().mean().sqrt().item()
        history.append(rmse)
        if rmse<best:
            state=deepcopy(net.state_dict())
            best,step=rmse,epoch
        if epoch-step>=5:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        v=last[test]+predict(a[test]).numpy()
    return v,step,best,history


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    x,y,t,split=windows()
    fit,val,test=[split==i for i in range(3)]
    last=x[:,-1,-1]
    scale=StandardScaler().fit(x[fit].reshape(-1,21))
    a=torch.tensor(scale.transform(x.reshape(-1,21)).reshape(x.shape),dtype=torch.float32)
    delta=torch.tensor(y-last,dtype=torch.float32)
    rows=[]
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    output=pd.DataFrame({"actual":y[test]},index=t[test])
    for cls in [nn.GRU,nn.LSTM]:
        name=cls.__name__
        v,step,best,history=train(cls,a,delta,fit,val,test,last,2026)
        ax.plot(range(1,len(history)+1),history,label=name)
        output[name]=v
        rows.append(dict(model=name,epoch=step,val_RMSE=best,MAE=mean_absolute_error(y[test],v),
                         RMSE=root_mean_squared_error(y[test],v),R2=r2_score(y[test],v)))
    ax.set(xlabel="Epoch",ylabel="Validation RMSE (ppm)")
    ax.legend()
    fig.savefig(OUT/"training.png",dpi=160)
    output.to_csv(OUT/"neural_test.csv")
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"neural.csv",index=False)
    print(df.round(4))


if __name__=="__main__":
    main()
