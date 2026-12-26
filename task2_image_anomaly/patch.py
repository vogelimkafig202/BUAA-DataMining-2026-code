"""Position-independent local memory, fitted exclusively on normal images."""
from common.data import course_data, crc
from common.memory import score_memory
from .run import (np, pd, plt, OUT, DATA, Image, json, train_test_split,
                  StandardScaler, evaluate, threadpool_limits)


def extract(im):
    rgb=np.asarray(im.convert("RGB").resize((256,256)),dtype=float)/255
    def blocks(a):
        return a.reshape(16,16,16,16,-1).transpose(0,2,1,3,4).reshape(256,256,-1)
    pixels=blocks(rgb)
    gray=rgb.mean(2)
    grad=blocks(np.hypot(*np.gradient(gray)))
    return np.column_stack([pixels.mean(1),pixels.std(1),grad.mean(1),grad.std(1),
                            np.quantile(grad,.95,axis=1),blocks(gray).min(1),blocks(gray).max(1)])


def main():
    OUT.mkdir(exist_ok=True)
    rows=[]
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    with course_data(DATA) as z:
        root="Image_Anomaly_Detection/"
        labels=json.loads(z.read(root+"image_anomaly_labels.json"))
        for cat,axesrow in zip(["hazelnut","zipper"],axes):
            def read(split):
                paths=sorted(p for p in z.namelist() if p.startswith(root+cat+"/"+split+"/") and p.endswith(".png"))
                cache=OUT.parents[1]/".cache"
                cache.mkdir(exist_ok=True)
                key=sum(crc(z, p)*(j+1) for j,p in enumerate(paths))
                file=cache/f"patch-v1-{cat}-{key}.npy"
                if not file.exists():
                    vectors=[]
                    for p in paths:
                        with z.open(p) as f:
                            vectors.append(extract(Image.open(f)))
                    np.save(file,vectors)
                return paths,np.load(file)
            _,normal=read("train/good")
            paths,test=read("test")
            fit,cal=train_test_split(normal,test_size=.2,random_state=2026)
            values,distance=score_memory(fit,np.concatenate([cal,test]))
            cutoff=np.quantile(values[:len(cal)],.95,method="higher")
            scores=values[len(cal):]
            y=np.array([int(labels[p[len(root):]]["label"]=="bad") for p in paths])
            rows.append(dict(category=cat,cutoff=cutoff,**evaluate(y,scores,cutoff)))
            pd.DataFrame(dict(path=paths,label=y,score=scores)).to_csv(OUT/f"{cat}_patch.csv",index=False)
            for ax,i in zip(axesrow,np.argsort(-scores)[:3]):
                with z.open(paths[i]) as f:
                    ax.imshow(Image.open(f).resize((256,256)))
                ax.imshow(distance[len(cal)+i].reshape(16,16),cmap="inferno",alpha=.48,
                          extent=(-.5,255.5,255.5,-.5),vmin=0,vmax=distance[len(cal):].max())
                ax.set_title(f"{cat} {paths[i].split('/')[-1]} | y={y[i]} | {scores[i]:.2f}")
                ax.axis("off")
            print(cat,"mean RGB, train and test",normal[:,:,:3].mean((0,1)),test[:,:,:3].mean((0,1)))
    fig.savefig(OUT/"patch.png",dpi=160)
    result=pd.DataFrame(rows)
    print(result.round(4).to_string(index=False))
    result.to_csv(OUT/"patch.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(4):
        main()
