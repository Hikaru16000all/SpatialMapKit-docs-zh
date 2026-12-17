# Visium HD：从空间网格到细胞

## 导入软件包

安装 bin2cell 0.3.5，为两个解压后的 Parquet 文件预留空间。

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
import bin2cell as b2c
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from PIL import Image
from matplotlib.patches import Rectangle,Patch
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import anndata as ad
import bin2cell as b2c
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from PIL import Image
from matplotlib.patches import Rectangle,Patch
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import anndata as ad
import bin2cell as b2c
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from PIL import Image
from matplotlib.patches import Rectangle,Patch
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import anndata as ad
import bin2cell as b2c
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from PIL import Image
from matplotlib.patches import Rectangle,Patch
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
```

```text
SpatialMapKit 0.2.2
```

## 下载数据

NCBI GEO 提供两份小鼠肾脏样本 47822-7 和 47822-8 的 Visium HD 数据，包括 2 µm 网格 RNA 计数、组织图像和细胞分割数据。

**数据来源与引用**　[GEO GSM10122934 · 47822-7](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122934) · [GEO GSM10122935 · 47822-8](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122935)

从 GEO 下载目标样本 47822-7 和参考样本 47822-8。

```python
sizes={
    "GSM10122934_47822-7_barcode_mappings.parquet.gz": 59949761,
    "GSM10122934_47822-7_cell_filtered_feature_cell_matrix.h5": 33584007,
    "GSM10122934_47822-7_square_002um_filtered_feature_bc_matrix.h5": 122760124,
    "GSM10122934_47822-7_square_002um_scalefactors_json.json.gz": 245,
    "GSM10122934_47822-7_square_002um_tissue_positions.parquet.gz": 166536871,
    "GSM10122934_47822-7_tissue_hires_image.png.gz": 21029818,
    "GSM10122935_47822-8_cell_filtered_feature_cell_matrix.h5": 59337925
}
def original(sample, suffix):
    accession=sample.split('_')[0]
    name=sample+'_'+suffix
    return fetch(name,'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10122nnn/'+accession+'/suppl/'+name,size=sizes[name])

sample='GSM10122934_47822-7'
source='GSM10122935_47822-8'
counts=original(sample,'square_002um_filtered_feature_bc_matrix.h5')
scale_path=original(sample,'square_002um_scalefactors_json.json.gz')
image_path=original(sample,'tissue_hires_image.png.gz')
mapping_path=original(sample,'barcode_mappings.parquet.gz')
position_path=original(sample,'square_002um_tissue_positions.parquet.gz')
check_path=original(sample,'cell_filtered_feature_cell_matrix.h5')
reference_path=original(source,'cell_filtered_feature_cell_matrix.h5')
```

## 读取与预处理

Bin2cell 按已发表的掩膜汇总计数，不重新分割。保留含 5–100 个网格的细胞，按质心划入 460 µm 视野。用公开的目标细胞矩阵统计每个视野中检出 Slc34a1、Slc12a1 和 Fxyd2 的细胞数，选择三者最小值最大的视野。这一步在匹配前完成，偏向三个基因都有信号的区域。跨边界细胞保留全部成员网格。与公开矩阵逐基因核对计数，两份样本均保留训练基因总计数为 50–3,000 的细胞。

```python
def read_counts(path, selected=None):
    with h5py.File(path) as h:
        g=h['matrix']
        names=pd.Index(g['features/name'][:].astype(str))
        ids=g['barcodes'][:]
        X=sp.csr_matrix((g['data'][:].astype(np.int32),g['indices'][:],g['indptr'][:]),
                        shape=tuple(g['shape'][:][::-1]))
        if selected is not None:
            ix=np.flatnonzero(pd.Index(ids).isin(selected.to_numpy(dtype=ids.dtype)))
            X,ids=X[ix],ids[ix]
    obj=ad.AnnData(X,obs=pd.DataFrame(index=ids.astype(str)),var=pd.DataFrame(index=names))
    obj.var_names_make_unique()
    return obj

def batches(path, columns):
    local=run/path.stem
    with gzip.open(path) as src,local.open('wb') as dst:
        shutil.copyfileobj(src,dst)
    for chunk in pq.ParquetFile(local).iter_batches(batch_size=250000,columns=columns):
        yield chunk.to_pandas()

# Keep whole cells, including those without published type annotations.
parts=[]
for a in batches(mapping_path,['square_002um','cell_id','in_cell']):
    a=a[a.in_cell & a.cell_id.notna()]
    z=a.cell_id.str.slice(7,16).astype(int)
    codes=a.square_002um
    block=pd.DataFrame({'id':z,'row':codes.str.slice(8,13).astype(int),'col':codes.str.slice(14,19).astype(int)})
    parts.append(block)
grid=pd.concat(parts,ignore_index=True)
summary=grid.groupby('id').agg(row=('row','mean'),col=('col','mean'),size=('id','size'))
summary=summary[summary['size'].between(5,100)]
tile=(summary[['row','col']]//230).astype(int)
# Choose a field by measured marker coexistence, before any mapping.
screen=read_counts(check_path)
available=pd.Index(screen.obs_names.str.slice(7,16).astype(int))
tile=tile.loc[tile.index.intersection(available)]
detected=screen[:,['Slc34a1','Slc12a1','Fxyd2']].to_df().set_axis(available).loc[tile.index].gt(0)
support=detected.groupby([tile.row,tile.col]).sum()
best=support.min(axis=1).idxmax()
chosen=tile.index[(tile.to_numpy()==best).all(1)]
local=grid[grid.id.isin(chosen)]
barcodes=['s_002um_%05d_%05d-1'%(r,c) for r,c in zip(local.row,local.col)]
membership=pd.DataFrame({'cell_id':['cellid_%09d-1'%i for i in local.id]},index=barcodes)
assert membership.index.is_unique
del grid,parts
print(len(chosen),best)
parts=[]
for a in batches(position_path,['barcode','array_col','array_row','pxl_col_in_fullres','pxl_row_in_fullres']):
    parts.append(a[a.barcode.isin(membership.index)])
positions=pd.concat(parts).set_index('barcode',verify_integrity=True).loc[membership.index]
positions['cell_id']=membership.cell_id
bins=read_counts(counts,positions.index)
bins.obs=positions.loc[bins.obs_names].copy()
bins.obsm['spatial']=bins.obs[['pxl_col_in_fullres','pxl_row_in_fullres']].to_numpy()
scale=json.load(gzip.open(scale_path))
assert scale['bin_size_um']==2
bins.uns['spatial']={sample:{'scalefactors':scale.copy()}}
codes,keys=pd.factorize(bins.obs.cell_id)
bins.obs['labels']=codes+1
cells=b2c.bin_to_cell(bins,labels_key='labels')
cells.obs_names=keys[cells.obs.object_id.to_numpy()-1].astype(str)
published=screen
assert cells.var_names.equals(published.var_names)
assert (cells.X-published[cells.obs_names].X).nnz==0
assert cells.obs_names.is_unique and cells.obs.bin_count.sum()==bins.n_obs
print(bins.shape,cells.shape)
```

```text
1440 (np.int64(3), np.int64(12))
```

```text
(32086, 19059) (1440, 19059)
```

```python
held='Kap Umod Gpx3 Aqp2 Aqp1 Egf Slc27a2 Pck1 Aldob Acsm2 Acy3 Tcn2 Lrp2 Miox Slc5a2 Calb1 Kcnj1 Slc12a3 Slc22a6 Clu Spp1 Atp6v1b1 Slc26a4 Krt8 Krt18 Igfbp7 Ass1'.split()
def training_depth(data):
    train=data.var_names.difference(held,sort=False)
    return data[:,train].X.sum(1).A1

reference=read_counts(reference_path)
depth=training_depth(reference)
pool=np.flatnonzero((depth>=50)&(depth<=3000))
reference=reference[rng.choice(pool,12000,replace=False)].copy()
reference.obs_names=source+':'+reference.obs_names
depth=training_depth(cells)
query=cells[(depth>=50)&(depth<=3000)].copy()
query.obs_names=sample+':'+query.obs_names
assert query.obs_names.intersection(reference.obs_names).empty
shared=reference.var_names.intersection(query.var_names).difference(held,sort=False)
total=reference[:,shared].X.sum(0).A1
genes=shared[np.argsort(-total)[:1500]]
query=query[query[:,genes].X.sum(1).A1>0].copy()
reference=reference[reference[:,genes].X.sum(1).A1>0].copy()
print(query.shape,reference.shape)
held=[g for g in held if g in query.var_names and g in reference.var_names]
assert not genes.intersection(held).size
print('Withheld genes:',held)
```

```text
(1213, 19059) (12000, 19059)
Withheld genes: ['Kap', 'Umod', 'Gpx3', 'Aqp2', 'Aqp1', 'Egf', 'Slc27a2', 'Pck1', 'Aldob', 'Acsm2', 'Acy3', 'Tcn2', 'Lrp2', 'Miox', 'Slc5a2', 'Calb1', 'Kcnj1', 'Slc12a3', 'Slc22a6', 'Clu', 'Spp1', 'Atp6v1b1', 'Slc26a4', 'Krt8', 'Krt18', 'Igfbp7', 'Ass1']
```

## 查看组织

将全分辨率质心坐标换算到原图坐标系。

```python
image=np.asarray(Image.open(gzip.open(image_path)))
xy=query.obsm['spatial']*scale['tissue_hires_scalef']
lo,hi=xy.min(0)-12,xy.max(0)+12
def tissue(ax):
    ax.imshow(image)
    ax.set(xlim=(lo[0],hi[0]),ylim=(hi[1],lo[1]))
    ax.axis('off')
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
axes[0].imshow(image)
axes[0].add_patch(Rectangle(lo,*(hi-lo),fill=False,color='#ffae2d',lw=2))
axes[0].set_title('Mouse kidney · Visium HD')
axes[0].axis('off')
tissue(axes[1])
axes[1].set_title('Selected field · registered image')
plt.show()
```

![Visium HD from bins to cells, figure 1](_static/hd-figure-1.png)

## 运行映射

从两个 RNA 矩阵排除整组测试基因。为每个重建细胞匹配不同的参考细胞，按样本给 ID 加前缀。

```python
problem=smk.Mapping(reference[:,genes].copy(),query[:,genes].copy(),task='cell_unique')
result=problem.prepare(features='shared').solve(method='cosine')
links=result.assignments.set_index('spatial_id').loc[query.obs_names]
assert links.reference_id.is_unique and len(links)==query.n_obs
display(links.head())
```

```text
reference_id  \
GSM10122934_47822-7:cellid_000207833-1  GSM10122935_47822-8:cellid_000073027-1
GSM10122934_47822-7:cellid_000206197-1  GSM10122935_47822-8:cellid_000115880-1
GSM10122934_47822-7:cellid_000207685-1  GSM10122935_47822-8:cellid_000174227-1
GSM10122934_47822-7:cellid_000206452-1  GSM10122935_47822-8:cellid_000052373-1
GSM10122934_47822-7:cellid_000207243-1  GSM10122935_47822-8:cellid_000010266-1

                                           score
GSM10122934_47822-7:cellid_000207833-1  0.259699
GSM10122934_47822-7:cellid_000206197-1  0.312159
GSM10122934_47822-7:cellid_000207685-1  0.328684
GSM10122934_47822-7:cellid_000206452-1  0.320207
GSM10122934_47822-7:cellid_000207243-1  0.355857
```

## 转移特征

匹配完成后再转移。按单细胞 Spearman 相关性对留出基因排序，展示两侧检出率均至少为 8% 的前三个基因。这一探索性筛选偏向恢复效果较好的示例。

```python
obs=query[:,held].to_df()
pred=result.transfer(reference[:,held].to_df()).to_df().loc[query.obs_names]
np.testing.assert_allclose(pred,reference[links.reference_id,held].to_df())
rho=pred.corrwith(obs,method='spearman').sort_values(ascending=False)
eligible=(obs.gt(0).mean()>=.08)&(pred.gt(0).mean()>=.08)
markers=rho[eligible].dropna().head(3).index.tolist()
assert len(markers)==3
print(rho,markers)
```

```text
Kap         0.714665
Gpx3        0.590686
Umod        0.497196
Slc27a2     0.488835
Egf         0.418460
Acy3        0.375373
Acsm2       0.340360
Ass1        0.305377
Pck1        0.303282
Aldob       0.299610
Miox        0.296654
Aqp2        0.278267
Lrp2        0.272563
Slc5a2      0.263950
Slc22a6     0.182011
Tcn2        0.152616
Kcnj1       0.106197
Aqp1        0.097633
Igfbp7      0.093787
Spp1        0.070919
Atp6v1b1    0.055701
Krt8        0.011102
Krt18      -0.001652
Slc26a4    -0.003701
Calb1      -0.005506
Clu        -0.007513
Slc12a3    -0.018475
dtype: float64 ['Kap', 'Gpx3', 'Umod']
```

## 结果可视化

每个细胞的着色范围由其原始网格构成，相邻细胞可能同色。下行为转移计数，零值保留组织底图。未平滑。

```python
ids=query.obs_names.str.split(':').str[-1]
owner=pd.Index(ids).get_indexer(bins.obs.cell_id)
keep=owner>=0
centers=bins.obsm['spatial'][keep]*scale['tissue_hires_scalef']
side=scale['spot_diameter_fullres']*scale['tissue_hires_scalef']
polys=centers[:,None,:]+side*np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
def paint(ax,colors):
    tissue(ax)
    ax.add_collection(PolyCollection(polys,facecolors=colors[owner[keep]],edgecolors='none',antialiased=False))
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
paint(axes[0],plt.get_cmap('tab20')(np.arange(query.n_obs)%20))
axes[0].set_title('Bin2cell · reconstructed cell footprints')
scores=links.score.to_numpy()
norm=Normalize(0,1)
paint(axes[1],plt.get_cmap('viridis')(norm(scores)))
axes[1].set_title('RNA matching · cosine similarity')
fig.colorbar(plt.cm.ScalarMappable(norm,cmap='viridis'),ax=axes[1],shrink=.65)
plt.show()
fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
for j,g in enumerate(markers):
    norm=Normalize(0,max(1,np.log1p(pd.concat([obs[g],pred[g]]).quantile(.99))),clip=True)
    for i,t in enumerate([obs,pred]):
        colors=plt.get_cmap('autumn')(norm(np.log1p(t[g])))
        colors[t[g]==0,3]=0
        paint(axes[i,j],colors)
        axes[i,j].set_title(g+[' / measured',' / predicted'][i])
    fig.colorbar(plt.cm.ScalarMappable(norm,cmap='autumn'),ax=axes[:,j],orientation='horizontal',label='log(1 + cell counts) · P99 cap')
plt.show()
```

![Visium HD from bins to cells, figure 2](_static/hd-figure-2.png)

![Visium HD from bins to cells, figure 3](_static/hd-figure-3.png)
