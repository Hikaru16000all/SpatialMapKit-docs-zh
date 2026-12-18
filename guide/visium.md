# Visium 核位置推断

## 导入软件包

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
plt.rcParams['figure.dpi']=140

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
import tifffile
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from skimage.segmentation import find_boundaries
```

```text
SpatialMapKit 0.3.0
```

## 下载数据

使用 [10x Genomics 乳腺癌 Visium 切片及原始 H&E 图像](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0)，以独立的[乳腺癌单细胞 RNA 数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5966804)作为参考。

```python
name='V1_Breast_Cancer_Block_A_Section_1'
url='https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/'+name+'/'+name+'_'
raw=fetch(name+'_filtered_feature_bc_matrix.h5',url+'filtered_feature_bc_matrix.h5',28201028)
archive=fetch(name+'_spatial.tar.gz',url+'spatial.tar.gz',9960960)
filename='GSM5966804_CID4660_CID4664_CID4676_RNA_Counts.tar.gz'
sc=fetch(filename,'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5966nnn/GSM5966804/suppl/'+filename,243347798)
tiff = Path(os.environ['SMK_HE']) if 'SMK_HE' in os.environ else fetch(name+'_image.tif',url+'image.tif',1763006484)
assert tiff.stat().st_size == 1763006484
```

## 读取与预处理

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

held='EPCAM KRT8 KRT18 KRT19 KRT14 KRT5 MUC1 ERBB2 CDH1 TACSTD2 GATA3 SCGB2A2 FABP7 S100A8 S100A9 COL1A1 COL3A1 COL1A2 DCN LUM SPARC FN1 ACTA2 TAGLN VIM PECAM1 VWF CD74 HLA-DRA CD3D CD3E CD79A MS4A1 CD68 LYZ C1QA C1QB APOE IGKC JCHAIN IGHG1 IGHA1 CXCL14 CXCL12 MGP SFRP2 POSTN FAP FABP4 ADIPOQ SCD KRT7 KRT17 KRT16 KRT15 KRT23 KRT6A KRT81 KRT80 PIGR COL6A1 COL6A2 COL5A1 COL6A3 COL4A1 COL14A1 C3 CXCL13 IGHG3 IGHM IGLC2 IGHA2 IGHG4 IGHG2 B2M HLA-DRB1 S100P AGR2 TFF1 TFF3 AZGP1 FASN FDCSP MMP11 MMP2 MMP9 THBS1'.split()
import scipy.io as sio
with tarfile.open(sc) as t:
    def member(name):
        return gzip.open(t.extractfile('RNA/filtered_feature_bc_matrix/'+name+'.gz'))
    features=pd.read_csv(member('features.tsv'),sep='\t',header=None)
    ids=pd.read_csv(member('barcodes.tsv'),header=None)[0]
    matrix=sio.mmread(member('matrix.mtx')).T.tocsr()
names=pd.Index(features[1].str.removeprefix('GRCh38_'))
valid=features[1].str.startswith('GRCh38_').values & (features[2].values=='Gene Expression') & ~names.duplicated(False)
reference=ad.AnnData(matrix[:,valid],obs=pd.DataFrame(index='sc_'+ids.astype(str)),var=pd.DataFrame(index=names[valid]))
del matrix
query=read_counts(raw)
shared=reference.var_names.intersection(query.var_names)
held=[g for g in held if g in shared]
training=shared.difference(held,sort=False)
training=training[~training.str.startswith(('MT-','RPL','RPS'))]
depth=reference[:,training].X.sum(1).A1
pool=np.flatnonzero(depth>=250)
reference=reference[pool].copy()
total=reference[:,training].X.sum(0).A1
genes=training[np.argsort(-total)[:1500]]
assert len(held)>=30 and not genes.intersection(held).size
with tarfile.open(archive) as t:
    loc=pd.read_csv(t.extractfile('spatial/tissue_positions_list.csv'),header=None,index_col=0)
    sf=json.load(t.extractfile('spatial/scalefactors_json.json'))['tissue_hires_scalef']
pixels=loc.loc[query.obs_names,[5,4]]*sf
window=(1010,530,1650,1170)
use=pixels[5].between(window[0],window[2])&pixels[4].between(window[1],window[3])
query=query[use.to_numpy()].copy()
Q=query[:,genes].to_df()
R=reference[:,genes].to_df()
R=R.loc[R.sum(1)>0]
assert Q.sum(1).gt(0).all() and len(R)>=3*len(Q)
print(Q.shape,R.shape)
reference=reference[R.index].copy()
reference.obs['cell_type']=KMeans(8,n_init=5,random_state=50).fit_predict(normalize(R)).astype(str)
query.obsm['spatial']=loc.loc[query.obs_names,[5,4]].to_numpy(dtype=float)
query.obs[['array_row','array_col']]=loc.loc[query.obs_names,[2,3]].to_numpy()
```

```text
(934, 1500) (6170, 1500)
```

## 查看组织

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

with tarfile.open(archive) as t:
 a=np.asarray(Image.open(t.extractfile("spatial/tissue_hires_image.png")))
 scale=json.load(t.extractfile("spatial/scalefactors_json.json"))
 pos=pd.read_csv(t.extractfile("spatial/tissue_positions_list.csv"),header=None,index_col=0)
xy=pos.loc[pos[1]==1,[5,4]]*scale["tissue_hires_scalef"]
print(xy.shape,scale)
def tissue(ax):
 ax.imshow(a,interpolation="nearest")
 ax.set(xlim=(xy[5].min()-80,xy[5].max()+80),ylim=(xy[4].max()+80,xy[4].min()-80))
 ax.axis("off")
def overlay(ax,frame,g,norm):
 co=xy.loc[frame.index].values
 r=scale["spot_diameter_fullres"]*scale["tissue_hires_scalef"]/2
 from matplotlib.collections import EllipseCollection
 v=frame[g].values
 colors=ink(norm(v));colors[:,3]=.98
 ax.add_collection(EllipseCollection(3.25*r,3.25*r,0,units='xy',offsets=co,transOffset=ax.transData,facecolors=colors,linewidths=0))
assert Q.index.isin(xy.index).all()
fig,axes=plt.subplots(1,2,figsize=(10,5))
ax=axes[0]
tissue(ax)
ax.set_title('Human breast carcinoma · Visium')
x,y,u,w=window
ax.add_patch(Rectangle((x,y),u-x,w-y,ec='cyan',lw=1.8,fill=False))

def tissue(ax):
 ax.imshow(a,interpolation="nearest")
 ax.set(xlim=(x-12,u+12),ylim=(w+12,y-12))
 ax.axis('off')
tissue(axes[1])
axes[1].set_title('Selected field')
plt.show()
query.uns['spatial']={name:{'scalefactors':scale}}
left,top,right,bottom=np.rint((np.array(window)+[-12,-12,12,12])/sf).astype(int)
crop=tifffile.memmap(tiff,mode='r')[top:bottom,left:right,:3]
segmentation=smk.pp.segment_cells(query,method='stardist',image=crop,
    scale=1,origin=(left,top),n_tiles=(12,12,1))
mid_y,mid_x=np.array(crop.shape[:2])//2
ys,xs=slice(mid_y-740,mid_y+740),slice(mid_x-740,mid_x+740)
detail=crop[ys,xs]
edges=find_boundaries(segmentation.labels[ys,xs],mode='inner')
outlined=detail.copy()
outlined[edges]=[0,245,220]
fig,axes=plt.subplots(1,2,figsize=(11,5))
for ax,img,title in zip(axes,[detail,outlined],['H&E','StarDist nuclei']):
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(title)
plt.show()
capacity=smk.pp.estimate_cells_per_spot(query,method='segmentation',segmentation=segmentation)
fig,ax=plt.subplots(figsize=(6,5))
tissue(ax)
ax.images[0].set_alpha(.35)
coords=xy.loc[query.obs_names].values
dots=ax.scatter(*coords.T,c=np.asarray(capacity),s=25,cmap='viridis')
fig.colorbar(dots,ax=ax,label='Nuclei per spot',shrink=.8)
plt.show()
print(query.n_obs,capacity.sum())
```

```text
(3798, 2) {'spot_diameter_fullres': 177.48170171293427, 'tissue_hires_scalef': 0.08250825, 'fiducial_diameter_fullres': 286.70121045935537, 'tissue_lowres_scalef': 0.024752475}
```

![Visium 核位置推断 图 1](_static/visium-figure-1.png)

![Visium 核位置推断 图 2](_static/visium-figure-2.png)

![Visium 核位置推断 图 3](_static/visium-figure-3.png)

```text
934 3834
```

## 运行映射

```python
def center(frame):
    rna=np.log1p(frame.div(frame.sum(1),axis=0)*10000)
    return (rna-rna.mean()).to_numpy(dtype='float32')

st=query[:,genes].copy()
ref=reference[:,genes].copy()
st.X,ref.X=center(Q),center(R)
def centered_cosine(problem):
    return smk.methods.correlation_scores(problem.spatial.X,problem.reference.X,metric='cosine')

if 'centered_cosine' not in {m['id'] for m in smk.methods.list()}:
    smk.methods.register('centered_cosine',adapter=centered_cosine,
                     version='1',tasks=['spot_capacity'])
result=(smk.Mapping(ref,st,task='spot_capacity')
        .prepare(features=genes,capacity=capacity,transform=None)
        .solve(method='centered_cosine',seed=50))
labels, sizes = np.unique(segmentation.labels, return_counts=True)
positive = labels > 0
area = pd.Series(sizes[positive], index=labels[positive].astype(str))
depth = reference[:, genes].to_df().sum(axis=1)
assert not set(held).intersection(genes)
refined = result.refine_coordinates(
    segmentation=segmentation, method='neighborhood_area', semantics='similarity',
    object_area=area, reference_depth=depth,
)
assert refined.refinement_method.eq('neighborhood_area').all()
print(refined.location_status.value_counts().to_string())
assert refined.spatial_id.equals(result.assignments.spatial_id)
assert refined.nucleus_id.is_unique and refined.nucleus_id.notna().all()
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for ax,title in zip(axes,['Assigned spot centers','Inferred coordinates']):
    ax.imshow(detail,extent=(left+xs.start,left+xs.stop,top+ys.stop,top+ys.start))
    ax.set_autoscale_on(False)
    ax.axis('off')
    ax.set_title(title)
spot_xy=loc.loc[refined.spatial_id,[5,4]].to_numpy()
axes[0].scatter(*spot_xy.T,s=16,color='cyan')
cluster = refined.cell_type.astype(int)
axes[1].scatter(refined.x, refined.y, c=cluster, cmap='tab10', vmin=0, vmax=9,
                s=13, edgecolors='white', linewidths=.35)
plt.show()
```

```text
location_status
inferred    3834
```

![Visium 核位置推断 图 4](_static/visium-figure-4.png)

## 转移特征

```python
prediction=result.transfer(reference[:,held].to_df(),reduce='sum')
valid=prediction.obs.prediction_valid
obs=query[valid,held].to_df()
pred=prediction[valid].to_df()
assert obs.index.equals(pred.index)
```

## 结果可视化

```python
examples = ['B2M','GATA3','MGP']
assert set(examples) <= set(held) and not set(examples).intersection(genes)
fig,axes=plt.subplots(2,3,figsize=(13,9),layout='constrained')
for j,g in enumerate(examples):
    for i,frame in enumerate([obs,pred]):
        ax=axes[i,j]
        tissue(ax)
        ax.images[0].set_alpha(.32)
        values=np.sqrt(frame[[g]])
        overlay(ax,values,g,Normalize(0,float(values[g].quantile(.99)),clip=True))
        ax.set_title(g+('  ·  Measured' if i==0 else '  ·  Predicted'))
bar(fig,axes.ravel().tolist(),Normalize(0,1),ink,'Relative expression   ·   square root of counts / panel P99')
plt.show()
```

![Visium 核位置推断 图 5](_static/visium-figure-5.png)
