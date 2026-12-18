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

使用 [10x Genomics 小鼠肾脏 Visium 数据](https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Kidney/V1_Mouse_Kidney_spatial.tar.gz)的计数矩阵、空间坐标及全分辨率 H&E 图像，以另一只小鼠的[肾脏 Visium HD 细胞级表达矩阵（GEO GSM10122935）](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122935)作为参考。

```python
name='V1_Mouse_Kidney'
url='https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/'+name+'/'+name+'_'
raw=fetch(name+'_filtered_feature_bc_matrix.h5',url+'filtered_feature_bc_matrix.h5',11944462)
archive=fetch(name+'_spatial.tar.gz',url+'spatial.tar.gz',7991948)
tiff=fetch(name+'_image.tif',url+'image.tif',383393847)
filename='GSM10122935_47822-8_cell_filtered_feature_cell_matrix.h5'
sc=fetch(filename,'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10122nnn/GSM10122935/suppl/'+filename,59337925)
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

held='Kap Umod Gpx3 Aqp2 Aqp1 Egf Slc27a2 Pck1 Aldob Acsm2 Acy3 Tcn2 Lrp2 Miox Slc5a2 Calb1 Kcnj1 Slc12a3 Slc22a6 Clu Spp1 Atp6v1b1 Slc26a4 Krt8 Krt18 Igfbp7 Ass1 Fxyd2 Fth1 Selenop Atp1a1 Atp1b1 Itm2b Chpt1 Prdx5 Gpx1 Slc34a1 Cyp4b1 Akr1a1'.split()
reference=read_counts(sc)
query=read_counts(raw)
shared=reference.var_names.intersection(query.var_names)
held=[g for g in held if g in shared]
training=shared.difference(held,sort=False)
training=training[~training.str.replace(r'-[0-9]+$', '', regex=True).isin(held)]
training=training[~training.str.startswith(('mt-','Rpl','Rps'))]
depth=reference[:,training].X.sum(1).A1
pool=np.argsort(-depth.astype(float))[:12000]
reference=reference[pool].copy()
total=reference[:,training].X.sum(0).A1
genes=training[np.argsort(-total)[:1000]]
assert len(held)>=30 and not genes.intersection(held).size
with tarfile.open(archive) as t:
    loc=pd.read_csv(t.extractfile('spatial/tissue_positions_list.csv'),header=None,index_col=0)
    sf=json.load(t.extractfile('spatial/scalefactors_json.json'))['tissue_hires_scalef']
pixels=loc.loc[query.obs_names,[5,4]]*sf
window=(735,730,1375,1370)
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
(783, 1000) (12000, 1000)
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
ax.set_title('Mouse kidney · Visium')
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
from skimage.color import rgb2hed
crop=tifffile.imread(tiff,key=0)[top:bottom,left:right,:3]
h=rgb2hed(crop)[:,:,0]
nuclear=np.clip(255*h/np.quantile(h,.998),0,255).astype('uint8')
mask_file=os.getenv('SMK_KIDNEY_CPSAM_MASK')
if mask_file:
    mask=np.load(mask_file)['labels']
else:
    from cellpose.models import CellposeModel
    detector=CellposeModel(gpu=True,pretrained_model='cpsam_v2')
    mask=detector.eval(nuclear,diameter=14,batch_size=8,min_size=25)[0]
assert mask.shape==crop.shape[:2]
segmentation=smk.pp.segment_cells(query,method='mask',labels=mask,
                                  scale=1,origin=(left,top))
mid_y,mid_x=np.array(crop.shape[:2])//2
ys,xs=slice(mid_y-420,mid_y+420),slice(mid_x-420,mid_x+420)
detail=crop[ys,xs]
edges=find_boundaries(segmentation.labels[ys,xs],mode='inner')
outlined=detail.copy()
outlined[edges]=[0,245,220]
fig,axes=plt.subplots(1,2,figsize=(11,5))
for ax,img,title in zip(axes,[detail,outlined],['H&E','Cellpose-SAM nuclei']):
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(title)
plt.show()
nuclei=smk.pp.estimate_cells_per_spot(query,method='segmentation',segmentation=segmentation)
capacity=smk.pp.estimate_cells_per_spot(query,method='cytospace',features=genes)
print('Nuclei in spots:', nuclei.sum())
fig,ax=plt.subplots(figsize=(6,5))
tissue(ax)
ax.images[0].set_alpha(.35)
coords=xy.loc[query.obs_names].values
dots=ax.scatter(*coords.T,c=np.asarray(nuclei),s=25,cmap='viridis')
fig.colorbar(dots,ax=ax,label='Nuclei per spot',shrink=.8)
plt.show()
print(query.n_obs,capacity.sum())
```

```text
(1438, 2) {'spot_diameter_fullres': 89.45675017406688, 'tissue_hires_scalef': 0.17699115, 'fiducial_diameter_fullres': 144.50705797349266, 'tissue_lowres_scalef': 0.053097345}
```

![Visium 核位置推断 图 1](_static/visium-figure-1.png)

![Visium 核位置推断 图 2](_static/visium-figure-2.png)

```text
Nuclei in spots: 2321
```

![Visium 核位置推断 图 3](_static/visium-figure-3.png)

```text
783 3552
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
        .prepare(features=genes,capacity=capacity,capacity_source='cytospace_rna_estimate',transform=None)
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
located=refined.dropna(subset=['nucleus_id'])
assert located.nucleus_id.is_unique
assert refined.loc[refined.nucleus_id.isna(),['x','y']].isna().all().all()
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for ax,title in zip(axes,['Assigned spot centers','Inferred coordinates']):
    ax.imshow(detail,extent=(left+xs.start,left+xs.stop,top+ys.stop,top+ys.start))
    ax.set_autoscale_on(False)
    ax.axis('off')
    ax.set_title(title)
spot_xy=loc.loc[refined.spatial_id,[5,4]].to_numpy()
axes[0].scatter(*spot_xy.T,s=16,color='cyan')
cluster = located.cell_type.astype(int)
axes[1].scatter(located.x, located.y, c=cluster, cmap='tab10', vmin=0, vmax=9,
                s=13, edgecolors='white', linewidths=.35)
plt.show()
```

```text
location_status
inferred     1826
unmatched    1726
```

![Visium 核位置推断 图 4](_static/visium-figure-4.png)

## 转移特征

```python
prediction=result.transfer(reference[:,held].to_df(),reduce='sum')
valid=prediction.obs.prediction_valid
obs=query[valid,held].to_df()
pred=prediction[valid].to_df()
assert obs.index.equals(pred.index)

print(f'{valid.sum()} / {len(valid)} spots with predictions')
```

```text
782 / 783 spots with predictions
```

## 结果可视化

```python
examples = ['Gpx3','Kap','Umod']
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
