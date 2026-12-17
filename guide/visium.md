# Visium 与 Xenium：乳腺肿瘤组织

## 导入软件包

导入读取数据所需的软件包，固定抽样随机种子。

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
import anndata as ad
import tarfile,json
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
```

```text
SpatialMapKit 0.2.2
```

## 下载数据

NCBI GEO 收录了乳腺肿瘤样本 P26 的 Visium 空间点位 RNA 计数和组织图像（GSM10145012），以及 Xenium 单细胞 RNA 计数（GSM10116355）。

**数据来源与引用**　[GEO GSM10145012 · Visium](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10145012) · [GEO GSM10116355 · Xenium](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10116355)

下载 Visium 和 Xenium 原始导出文件。

```python
def geo(name, size):
    sample=name.split('_')[0]
    url='https://ftp.ncbi.nlm.nih.gov/geo/samples/'+sample[:-3]+'nnn/'+sample+'/suppl/'+name
    return fetch(name,url,size)
prefix='GSM10145012_P26_Vis_'
raw=geo(prefix+'raw_feature_bc_matrix.h5',66238613)
positions=geo(prefix+'spatial_tissue_positions.csv.gz',188215)
image_file=geo(prefix+'spatial_aligned_tissue_image.jpg.gz',1582204)
factors=geo(prefix+'spatial_scalefactors_json.json.gz',201)
sc=geo('GSM10116355_P26_Xe5k_cell_feature_matrix.h5',167930832)
```

## 读取与预处理

按唯一基因标识符对齐并核对基因符号。过滤和特征选择前先留出整组测试基因。用配准图像的像素比例定位点位，求解器仅使用表达数据。相同的样本编号不能证明细胞一一对应。

```python
def counts(path):
    with h5py.File(path) as f:
        g=f['matrix']
        ids=pd.Index(g['barcodes'][:].astype(str))
        names=pd.Index(g['features/name'][:].astype(str))
        stable=pd.Index(g['features/id'][:].astype(str))
        keep=(g['features/feature_type'][:]==b'Gene Expression') & ~names.duplicated(False)
        matrix=sp.csr_matrix((g['data'][:].astype('int32'),g['indices'][:],g['indptr'][:]),shape=tuple(g['shape'][:][::-1]))
    assert stable.is_unique and ids.is_unique
    return ad.AnnData(matrix[:,keep],obs=pd.DataFrame(index=ids),var=pd.DataFrame({'symbol':names[keep]},index=stable[keep]))

spots=counts(raw)
cells=counts(sc)
shared=spots.var_names.intersection(cells.var_names)
symbols=spots.var.loc[shared,'symbol']
shared=shared[symbols.eq(cells.var.loc[shared,'symbol'])]
held='EPCAM KRT8 KRT19 KRT5 MUC1 ERBB2 CDH1 GATA3 FABP7 S100A8 S100A9 DCN LUM FN1 ACTA2 TAGLN VIM PECAM1 VWF CD74 HLA-DRA CD3E CD79A MS4A1 CD68 LYZ CXCL14 CXCL12 SFRP2 POSTN FAP'.split()
test=shared[symbols.loc[shared].isin(held)]
train=shared.difference(test,sort=False)
assert len(test)>20 and train.intersection(test).empty
scale=json.load(gzip.open(factors))
pos=pd.read_csv(positions,index_col='barcode')
xy=pos.loc[pos.in_tissue==1,['pxl_col_in_fullres','pxl_row_in_fullres']]*scale['regist_target_img_scalef']
window=(1840,1490,2560,2190)
x,y,u,w=window
field=xy[xy.iloc[:,0].between(x,u)&xy.iloc[:,1].between(y,w)]
query=spots[field.index].copy()
depth=cells[:,train].X.sum(1).A1
pool=np.flatnonzero(depth>=300)
reference=cells[rng.choice(pool,16000,replace=False)].copy()
total=reference[:,train].X.sum(0).A1
genes=train[np.argsort(-total.astype(float))[:1200]]
query=query[query[:,genes].X.sum(1).A1>=100].copy()
Q=query[:,genes].to_df()
R=reference[:,genes].to_df()
print(Q.shape,R.shape,len(test))
```

```text
(742, 1200) (16000, 1200) 31
```

## 查看组织

矩形圈出局部视野，底图来自数据提供方的配准图像。

```python
a=np.asarray(Image.open(gzip.open(image_file)).convert('RGB'))
def tissue(ax):
    ax.imshow(a)
    ax.set(xlim=(x,u),ylim=(w,y))
    ax.axis('off')
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
axes[0].imshow(a)
axes[0].set(xlim=(850,3850),ylim=(3900,780),title='P26 · breast tissue')
axes[0].add_patch(Rectangle((x,y),u-x,w-y,ec='#e96521',lw=2,fill=False))
axes[0].axis('off')
tissue(axes[1])
axes[1].set_title('Visium · selected field')
plt.show()
```

![Visium and Xenium in breast tissue, figure 1](_static/visium-figure-1.png)

## 运行映射

分别对两种技术的 RNA 数据进行标准化，再联合做主成分分析。SpatialMapKit 根据余弦相似度分配细胞。本例假设每个点位对应六个不同的参考细胞。

```python
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
def standardized(frame):
    z=np.log1p(1e4*normalize(frame.to_numpy(dtype=float),norm='l1'))
    return np.clip((z-z.mean(0))/np.maximum(z.std(0),.2),-4,4)

with threadpool_limits(limits=4):
    model=PCA(n_components=30,random_state=50)
    embedding=model.fit_transform(np.vstack([standardized(Q),standardized(R)]))
    scores,support=smk.methods.correlation_scores(embedding[:len(Q)],embedding[len(Q):],metric='cosine')
capacity=6
solution=smk.assign_spots(scores,support,Q.index,R.index,np.full(len(Q),capacity),capacity_source='user')
links=pd.DataFrame(solution.as_dict()['assignments'])
assert links.reference_id.is_unique and links.groupby('spatial_id').size().eq(capacity).all()
print(len(links))
```

```text
4452
```

## 转移特征

匹配完成后，按点位汇总参考细胞的留出基因计数。只考虑实测和预测检出率均至少为 10% 的基因，按 Spearman 相关性排序。特征和方法均经过探索性筛选。

```python
assay=reference[:,test].to_df()
pred=assay.loc[links.reference_id].groupby(links.spatial_id.to_numpy()).sum().loc[Q.index]
obs=query[:,test].to_df().loc[Q.index]
obs.columns=pred.columns=symbols.loc[test].to_numpy()
rho=pred.corrwith(obs,method='spearman').sort_values(ascending=False)
eligible=(obs.gt(0).mean()>=.1)&(pred.gt(0).mean()>=.1)
markers=rho[eligible].dropna().head(3).index.tolist()
assert len(markers)==3
print(rho.to_string(),markers)
```

```text
VIM        0.869705
EPCAM      0.764820
KRT5       0.701843
S100A8     0.681155
CDH1       0.672388
KRT19      0.640921
KRT8       0.632878
GATA3      0.585238
S100A9     0.444626
CD74       0.381037
ERBB2      0.356560
FABP7      0.351396
DCN        0.317143
LUM        0.298099
LYZ        0.277762
SFRP2      0.271965
MS4A1      0.225056
PECAM1     0.197303
CXCL12     0.195556
CXCL14     0.190888
TAGLN      0.187447
CD3E       0.180256
ACTA2      0.145662
CD68       0.145149
CD79A      0.105535
FN1        0.104550
FAP        0.092955
POSTN      0.058648
VWF        0.031620
MUC1      -0.005138
HLA-DRA         NaN ['VIM', 'EPCAM', 'KRT5']
```

## 结果可视化

两行分别为实测与预测 RNA。每幅图的对数计数按各自第 99 百分位缩放，适合比较空间分布，不能直接比较绝对测序深度。未平滑。

```python
def overlay(ax,frame,g,norm):
 co=xy.loc[frame.index].values
 r=scale["spot_diameter_fullres"]*scale["regist_target_img_scalef"]/2
 from matplotlib.collections import EllipseCollection
 v=frame[g].values
 colors=amber(norm(v));colors[:,3]=np.clip(np.where(v>0,.95,0),0,.95)
 ax.add_collection(EllipseCollection(2*r,2*r,0,units='xy',offsets=co,transOffset=ax.transData,facecolors=colors,linewidths=0))

fig,axes=plt.subplots(2,3,figsize=(12,8.3),layout='constrained')
for j,g in enumerate(markers):
 norm=Normalize(0,1)
 for i,t in enumerate([obs,pred]):
  ax=axes[i,j]
  tissue(ax)
  overlay(ax,np.log1p(t[[g]])/np.log1p(t[g].quantile(.99)),g,norm)
  if i==0:ax.set_title(g,style='italic',fontsize=15)
  if not j:ax.text(-.05,.5,['Measured RNA','Predicted RNA'][i],rotation=90,weight='bold',fontsize=13,transform=ax.transAxes,va="center")
bar(fig,axes.ravel(),norm,amber,'Relative log(1 + RNA counts)   /   fraction of panel P99')
plt.show()
```

![Visium and Xenium in breast tissue, figure 2](_static/visium-figure-2.png)
