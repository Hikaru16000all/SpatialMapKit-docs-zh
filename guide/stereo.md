# Stereo-seq：小鼠嗅球单细胞 RNA 转移

## 导入软件包

用 SpatialMapKit 计算 RNA 相似度，用 Matplotlib 绘制细胞轮廓。

```python
from pathlib import Path
import os, sys, tempfile, json, subprocess, shutil, gzip
import numpy as np
import pandas as pd
import scipy.sparse as sp
import h5py
import matplotlib.pyplot as plt
import spatialmapkit as smk
print("SpatialMapKit", smk.__version__)
rng = np.random.default_rng(50)
cache = Path(os.getenv("SMK_RAW", "raw")).resolve()
cache.mkdir(exist_ok=True, parents=True)
run = Path(tempfile.mkdtemp(prefix="smk_", dir=".")).resolve()
print("Run folder", run.name)
%matplotlib inline

def fetch(name, url, size=None, interval=None):
    path = cache / name
    if not path.exists():
        part = run / (name + ".part")
        cmd = ["curl", "-fsSL", "--retry", "2", "--connect-timeout", "25"]
        if interval:
            cmd += ["--range", interval, "--max-filesize", str(size)]
        subprocess.run(cmd + [url, "-o", str(part)], check=True)
        if size and part.stat().st_size != size:
            raise ValueError(f"Size mismatch: {name}")
        shutil.move(part, path)
        print("Download", name)
    else:
        print("Cached file", name)
    if size and path.stat().st_size != size:
        raise ValueError(f"Check {name} version")
    return path
```

```text
SpatialMapKit 0.2.2
```

## 下载数据

STOmics 小鼠嗅球数据集的 adjusted CellBin 文件包含 Stereo-seq RNA 计数、细胞坐标和分割边界。

**数据来源与引用**　[STOmics mouse olfactory bulb dataset](https://en.stomics.tech/col1331/index.html)

下载厂商调整后的 CellBin 矩阵及细胞边界。

```python
gef=fetch("FP200009107_E414.adjusted.cellbin.gef","https://demo.stomicsdb.tech/FP200009107_E414_Mouse_Olfactory_Bulb_Stereo-seq_FF_V1.2_DAPI/outs/FP200009107_E414.adjusted.cellbin.gef",252430645)
```

## 读取与预处理

过滤前排除所有测试基因，保留其余转录本数至少为 420 的细胞。在 (5100, 7200) 附近选取 2,600 个目标细胞，从其余细胞中不重复抽取 12,000 个参考细胞。

```python
with h5py.File(gef) as f:
 g=f['cellBin']
 cells=g['cell'][:]
 symbols=pd.Index(g['gene'][:]['geneName'].astype(str))
 z=g['cellExp'][:]
X=sp.csr_matrix((z['count'].astype('int32'),z['geneID'],np.r_[cells['offset'],len(z)]),shape=(len(cells),len(symbols)))
coords=np.c_[cells['x'],cells['y']].astype(float)

held='Gphn Nrxn3 Ptn Mt3 Sparcl1 Gm42418 Itm2b Fth1 Tmsb4x Atp1b1 Cdk8 Malat1 Filip1l Apoe Ptgds Apod Gad1 Pcp4 Plp1 Snap25 Mbp Cst3 Gfap Aqp4 Omp Slc17a7 Th Calb1 Calb2 Gng13 Pvalb Cck Reln Tbr1 Camk2a Dcx Sox11 Rbfox3 S100b Nrn1 Stmn2 Cplx1 Slc6a1 Cnp Mog Syt1 Tuba1a Ckb'.split()
test=np.flatnonzero(symbols.isin(held))
train=np.flatnonzero(~symbols.isin(held))
assert symbols[test].is_unique
depth=X[:,train].sum(1).A1
d=np.linalg.norm(coords-[5100,7200],axis=1)
q=np.sort(np.argsort(np.where(depth>=420,d,np.inf))[:2600])
r=rng.choice(np.setdiff1d(np.flatnonzero(depth>=420),q),12000,replace=False)
ids=pd.Index(cells['id'].astype(str))
assert ids.is_unique and not np.intersect1d(q,r).size
genes=train[np.argsort(-X[r][:,train].sum(0).A1)[:1200]]
def frame(idx):
    return pd.DataFrame(X[idx][:,genes].toarray(),index=ids[idx])
Q,R=frame(q),frame(r)
print(Q.shape,R.shape,len(test))
```

```text
(2600, 1200) (12000, 1200) 48
```

## 查看组织

全貌图展示厂商的细胞分割，局部图显示目标细胞的总转录本数。

```python
import pandas as pd, numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap,Normalize
from PIL import Image
import tarfile,json
def bar(fig,ax,norm,cmap,label):
 c=fig.colorbar(mpl.cm.ScalarMappable(norm,cmap),ax=ax,orientation="horizontal",shrink=.73,pad=.025,aspect=25)
 c.outline.set_visible(False);c.ax.tick_params(labelsize=8,length=2);c.set_label(label,fontsize=9)
ink=LinearSegmentedColormap.from_list("ink",["#eff3ef","#99d7ca","#229a95","#134c65","#231839"])
amber=LinearSegmentedColormap.from_list("amber",["#fff6dd","#ffce59","#fa7344","#bb1949","#490540"])

import h5py
from PIL import ImageDraw

xy=np.c_[cells["x"],cells["y"]].astype(float)
with h5py.File(gef) as h:
 bounds=h["cellBin/cellBorder"][:]
start=xy.min(0)-40
extent=xy.max(0)+40-start
sc=2100/extent.max()
canvas=Image.new('RGB',tuple((extent*sc).astype(int)),'white')
draw=ImageDraw.Draw(canvas)
for v,c in zip(bounds,xy):
 poly=v[v[:,0]!=32767]
 if len(poly)>=3:draw.polygon(((poly+c-start)*sc).round().astype(int).ravel().tolist(),fill="#225565")
fig,axes=plt.subplots(1,2,figsize=(11,5.6),layout="constrained")
ax=axes[0]
ax.imshow(canvas,extent=(start[0],start[0]+extent[0],start[1]+extent[1],start[1]))
ax.set_title("Mouse olfactory bulb   /   38,627 segmented cells")
lo,hi=xy[q].min(0)-20,xy[q].max(0)+20
ax.add_patch(Rectangle(lo,*(hi-lo),fill=False,ec='#d65131',lw=2))
ax.axis("off")
ax=axes[1]
ps=[bounds[k][bounds[k][:,0]!=32767]+xy[k] for k in q]
vals=cells['expCount'][q]
norm=Normalize(0,vals.max())
ax.add_collection(PolyCollection(ps,facecolors=ink(norm(vals)),edgecolors='#596672',linewidths=.2))
ax.set(xlim=(lo[0],hi[0]),ylim=(hi[1],lo[1]))
ax.set_aspect("equal");ax.axis("off");ax.set_title("Selected region   /   2,600 cells")
bar(fig,ax,norm,ink,"RNA counts per segmented cell")
plt.show()
```

![Single-cell RNA transfer in the mouse olfactory bulb, figure 1](_static/stereo-figure-1.png)

## 运行映射

在共享的 24 维 RNA 空间计算余弦相似度。每个目标细胞取最相似的 40 个参考细胞，用温度为 0.07 的 softmax 转换为权重。一个参考细胞可用于多个目标细胞，空间坐标不参与权重计算。

```python
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from scipy.special import softmax
def transform(frame):
    z=np.log1p(1e4*normalize(frame.to_numpy(dtype=float),norm='l1'))
    return np.clip((z-z.mean(0))/np.maximum(z.std(0),.35),-4,4)
with threadpool_limits(limits=4):
    embedding=PCA(n_components=24,random_state=50).fit_transform(transform(pd.concat([Q,R])))
    scores,support=smk.methods.correlation_scores(embedding[:len(Q)],embedding[len(Q):],metric='cosine')
    scores=np.where(support,scores,-np.inf)
    idx=np.argpartition(-scores,39,axis=1)[:,:40]
    weights=softmax(np.take_along_axis(scores,idx,axis=1)/.07,axis=1)
assert np.allclose(weights.sum(1),1)
print(weights.shape)
```

```text
(2600, 40)
```

## 转移特征

对参考计数加权，逐细胞、逐基因生成预测值。目标细胞检出率超过 4% 的基因按单细胞 Spearman 相关性排序。视野、方法和基因均经过探索性筛选，参考与目标来自同一切片。

```python
assay=pd.DataFrame(X[:,test].toarray(),index=ids,columns=symbols[test])
obs=assay.loc[Q.index]
values=assay.loc[R.index].to_numpy()[idx]
pred=pd.DataFrame(np.einsum('ij,ijk->ik',weights,values),index=Q.index,columns=obs.columns)
eligible=obs.gt(0).mean()>.04
rho=obs.loc[:,eligible].corrwith(pred.loc[:,eligible],method='spearman').sort_values(ascending=False)
print(rho.head(10))
markers=['Apoe','Apod','Pcp4']
assert set(markers).issubset(rho.index) and not set(markers).intersection(symbols[genes])
print(rho.loc[markers])
```

```text
Apoe       0.755640
Apod       0.648641
Gm42418    0.629605
Pcp4       0.621280
Ptn        0.612332
Atp1b1     0.583435
Snap25     0.548517
Gad1       0.537337
Cdk8       0.535999
Ckb        0.494086
dtype: float64
Apoe    0.755640
Apod    0.648641
Pcp4    0.621280
dtype: float64
```

## 结果可视化

在相同轮廓上比较实测计数和预测期望值。每列在两行和两种视野下共用色标。第二张图放大同一批细胞，未做区域汇总或平滑。

```python
def compare(lower,upper):
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('counts',['#dadfe2','#59c5bb','#057881','#222255','#301137'])
    for j,g in enumerate(markers):
        norm=Normalize(0,pd.concat([obs[g],pred[g]]).quantile(.99),clip=True)
        for i,t in enumerate([obs,pred]):
            ax=axes[i,j]
            ax.add_collection(PolyCollection(ps,facecolors=cmap(norm(t[g].values)),edgecolors='none'))
            ax.set(xlim=(lower[0],upper[0]),ylim=(upper[1],lower[1]),title=g+[' / measured',' / predicted'][i])
            ax.set_aspect('equal')
            ax.axis('off')
        bar(fig,axes[:,j],norm,cmap,'Transcripts per cell · pooled P99 cap')
    plt.show()
compare(lo,hi)
```

![Single-cell RNA transfer in the mouse olfactory bulb, figure 2](_static/stereo-figure-2.png)

```python
compare(lo + (hi-lo)*[.24,.29],lo + (hi-lo)*[.62,.73])
```

![Single-cell RNA transfer in the mouse olfactory bulb, figure 3](_static/stereo-figure-3.png)
