# ATAC 转移：黑色素瘤基因活性

## 导入软件包

准备 Python 环境。安装 R、Matrix 和 SeuratObject，确保可通过 PATH 调用 Rscript。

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

eSpatial 的 Slide-tags 数据提供人黑色素瘤配对的细胞核 RNA 计数、ATAC 峰计数及空间坐标。基因注释来自 UCSC RefSeq（hg38）。

**数据来源与引用**　[eSpatial Slide-tags collection](https://github.com/xmuhuanglab/eSpatial/tree/2b481448c5ad733387baa36d0fbc5ebc3fb24a91/Data) · [UCSC hg38 RefSeq](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz) · [Russell 等，Nature，2024](https://doi.org/10.1038/s41586-023-06837-4)

下载 eSpatial Slide-tags 数据与 UCSC hg38 RefSeq 注释。

```python
base="https://raw.githubusercontent.com/xmuhuanglab/eSpatial/2b481448c5ad733387baa36d0fbc5ebc3fb24a91/Data/"
rna=fetch("slide.rds",base+"exp.mat.rds",16235642)
peaks=fetch("cre.mat.rds",base+"cre.mat.rds",6348649)
coords=fetch("cells.coordinates.rds",base+"cells.coordinates.rds",40609)
annotation=fetch("refGene.txt.gz","https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz")
```

## 读取与预处理

按细胞核 ID 对齐 RNA、ATAC 峰和坐标。对每个基因，汇总峰中点落在最长编码转录本及其上游 2 kb 范围内的计数，按每万个峰计数归一化。用固定随机种子划分符合条件的细胞核。

```python
import scipy.io as io

rcode = """
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(SeuratObject))
args=commandArgs(TRUE)
rna=readRDS(args[1])
peaks=readRDS(args[2])
coord=Embeddings(readRDS(args[3]))
ids=colnames(rna)
stopifnot(!anyDuplicated(ids),setequal(ids,colnames(peaks)),setequal(ids,rownames(coord)))
writeMM(rna,"rna.mtx")
writeMM(peaks[,ids],"peaks.mtx")
writeLines(rownames(rna),"genes.txt")
writeLines(rownames(peaks),"peaks.txt")
write.csv(coord[ids,],"xy.csv")
"""
script = run/"extract.R"
script.write_text(rcode,encoding="utf8")
subprocess.run(["Rscript",str(script),str(rna),str(peaks),str(coords)],cwd=run,check=True)
xy = pd.read_csv(run/"xy.csv",index_col=0)
X = io.mmread(run/"rna.mtx", spmatrix=True).T.tocsr()
A = io.mmread(run/"peaks.mtx", spmatrix=True).T.tocsr()
genes = pd.Index((run/"genes.txt").read_text().splitlines())
regions = pd.Series((run/"peaks.txt").read_text().splitlines()).str.rsplit("-",n=2,expand=True)
midpoint = (regions[1].astype(int)+regions[2].astype(int))//2
assert X.shape[0]==A.shape[0]==len(xy)
print(X.shape,A.shape)
```

```text
(1992, 36601) (1992, 53401)
```

```python
markers=["AHCYL2","POLR2F","MAML3"]
ref = pd.read_csv(annotation,sep="\t",header=None,low_memory=False)
scores={}
depth = A.sum(axis=1).A1
for gene in markers:
    rows = ref[(ref[12]==gene)&ref[1].str.startswith("NM_")]
    feat = rows.loc[(rows[5]-rows[4]).idxmax()]
    left = feat[4] - (2000 if feat[3]=="+" else 0)
    right = feat[5] + (2000 if feat[3]=="-" else 0)
    mask = regions[0].eq(feat[2]) & midpoint.ge(left) & midpoint.lt(right)
    assert mask.sum()>=2
    scores[gene]=A[:,mask.to_numpy()].sum(1).A1*1e4/np.where(depth>0,depth,np.nan)
activity=pd.DataFrame(scores,index=xy.index)
rows = rng.permutation(np.flatnonzero((depth>0)&(X.sum(1).A1>0)))
q,r = rows[:len(rows)//3],rows[len(rows)//3:]
cols = np.argsort(-X[r].sum(0).A1.astype(float))[:1200]
df = pd.DataFrame(X[:,cols].toarray().astype(int),index=xy.index,columns=genes[cols])
Q,R = df.iloc[q],df.iloc[r]
assay,truth=activity.iloc[r],activity.iloc[q]
title="Slide-tags melanoma"
all_xy=xy.copy()
```

```python
genes = Q.columns.intersection(R.columns, sort=False)
genes = genes[(R[genes].sum() > 0) & (Q[genes].sum() > 0)]
Q, R = Q[genes], R[genes]
Q, R = Q.loc[Q.sum(axis=1)>0], R.loc[R.sum(axis=1)>0]
xy = xy.loc[Q.index].copy()
xy.columns = ["x", "y"]
assert Q.index.is_unique and R.index.is_unique and Q.columns.is_unique
assert Q.index.intersection(R.index).empty
assert len(R) >= len(Q) > 0 and np.isfinite(xy.values).all()
print("Query, reference, shared features", len(Q), len(R), len(genes))
display(Q.iloc[:3,:5])
```

```text
Query, reference, shared features 664 1328 1200
```

```text
MALAT1  B2M  HLA-B  CD63  NEAT1
AATCCCTGTCGCAAAC-1     540  276    105   158    165
CTATTCAGTGCTAGCG-1     128   24      8     1      7
GGGCATGAGTGAACCT-1      49   14      4     2      2
```

## 查看组织

在完整空间坐标图中定位目标细胞核。

```python
fig,ax=plt.subplots(figsize=(6,5))
ax.scatter(*all_xy.values.T,s=5,color='#b4bcc8',label='All nuclei')
ax.scatter(*xy.values.T,s=6,color='#007778',label='Query')
ax.set_aspect('equal')
ax.legend()
plt.show()
```

![ATAC transfer in Slide-tags melanoma, figure 1](_static/atac-figure-1.png)

## 运行映射

仅用 RNA 为每个目标细胞核匹配一个不同的参考细胞核。

```python
import anndata as ad

ref = ad.AnnData(R)
st = ad.AnnData(Q)
st.obsm["spatial"] = xy.to_numpy()
problem = smk.Mapping(ref, st, task="cell_unique")
prepared = problem.prepare(features="shared")
result = prepared.solve(method="cosine")
m = result.assignments.set_index("spatial_id").loc[Q.index]
assert m.reference_id.is_unique and m.reference_id.isin(R.index).all()
assert len(m) == len(Q)
out = run / "result"
out.mkdir()
m.to_csv(out / "mapping.csv")
display(m.head())
```

```text
reference_id     score
AATCCCTGTCGCAAAC-1  TGATGAACAATTTGGT-1  0.930625
CTATTCAGTGCTAGCG-1  CTGTTCATCAACAAGG-1  0.762971
GGGCATGAGTGAACCT-1  CCACTTGGTGTCACGG-1  0.649812
CCTGAATAGCTATTGA-1  TCCTGTTCATAATTGC-1  0.715248
TGCGGTTCAGAAATGC-1  TTGTTGTTCCGCACAA-1  0.825902
```

## 转移特征

转移探索性选出的三个靶标，并核对匹配来源的数值。

```python
pred = result.transfer(assay.loc[R.index], reduce="mean").to_df().loc[Q.index, markers]
np.testing.assert_allclose(pred, assay.loc[m.reference_id, markers], atol=1e-6)
obs = truth.loc[Q.index, markers]

print(pred.corrwith(obs,method="spearman"))
```

```text
AHCYL2    0.614677
POLR2F    0.546538
MAML3     0.466338
dtype: float64
```

## 结果可视化

每列使用由实测和预测值共同确定的色标。灰色表示活性为零，每个点代表一个细胞核，未平滑。活性由 ATAC 计数推导。

```python
from matplotlib.colors import Normalize
fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True,layout='constrained')
for j,g in enumerate(markers):
    norm=Normalize(0,np.log1p(pd.concat([obs[g],pred[g]]).quantile(.99)),clip=True)
    for i,frame in enumerate([obs,pred]):
        ax=axes[i,j]
        values=frame[g].to_numpy()
        palette=plt.get_cmap('inferno')
        colors=palette(norm(np.log1p(values)))
        colors[values==0]=[.77,.81,.85,1]
        ax.scatter(*xy.values.T,color=colors,s=18,linewidths=0)
        im=plt.cm.ScalarMappable(norm=norm,cmap=palette)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(g+['  /  measured','  /  transferred'][i])
    fig.colorbar(im,ax=axes[:,j],orientation='horizontal',shrink=.78,label='log(1 + gene activity) · P99 cap')
plt.show()
```

![ATAC transfer in Slide-tags melanoma, figure 2](_static/atac-figure-2.png)
