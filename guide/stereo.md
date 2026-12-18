# Stereo-seq：小鼠嗅球单细胞 RNA 转移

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
SpatialMapKit 0.3.1.dev0
```

## 下载数据

STOmics 小鼠嗅球数据集的 adjusted CellBin 文件包含 Stereo-seq RNA 计数、细胞坐标和分割边界。

**数据来源与引用**　[STOmics mouse olfactory bulb dataset](https://en.stomics.tech/col1331/index.html)

下载厂商调整后的 CellBin 矩阵及细胞边界。

```python
gef = fetch(
    "FP200009107_E414.adjusted.cellbin.gef",
    "https://demo.stomicsdb.tech/FP200009107_E414_Mouse_Olfactory_Bulb_Stereo-seq_FF_V1.2_DAPI/outs/FP200009107_E414.adjusted.cellbin.gef",
    252430645,
)
```

## 读取与预处理

```python
with h5py.File(gef) as f:
    g = f["cellBin"]
    cells = g["cell"][:]
    symbols = pd.Index(g["gene"][:]["geneName"].astype(str))
    z = g["cellExp"][:]
X = sp.csr_matrix(
    (z["count"].astype("int32"), z["geneID"], np.r_[cells["offset"], len(z)]),
    shape=(len(cells), len(symbols)),
)
coords = np.c_[cells["x"], cells["y"]].astype(float)

held = "Gphn Nrxn3 Ptn Mt3 Sparcl1 Gm42418 Itm2b Fth1 Tmsb4x Atp1b1 Cdk8 Malat1 Filip1l Apoe Ptgds Apod Gad1 Pcp4 Plp1 Snap25 Mbp Cst3 Gfap Aqp4 Omp Slc17a7 Th Calb1 Calb2 Gng13 Pvalb Cck Reln Tbr1 Camk2a Dcx Sox11 Rbfox3 S100b Nrn1 Stmn2 Cplx1 Slc6a1 Cnp Mog Syt1 Tuba1a Ckb".split()
test = np.flatnonzero(symbols.isin(held))
train = np.flatnonzero(~symbols.isin(held))
assert symbols[test].is_unique
depth = X[:, train].sum(1).A1
d = np.linalg.norm(coords - [5100, 7200], axis=1)
q = np.sort(np.argsort(np.where(depth >= 420, d, np.inf))[:2600])
r = rng.choice(np.setdiff1d(np.flatnonzero(depth >= 420), q), 12000, replace=False)
ids = pd.Index(cells["id"].astype(str))
assert ids.is_unique and not np.intersect1d(q, r).size
genes = train[np.argsort(-X[r][:, train].sum(0).A1)[:1200]]


def frame(idx):
    return pd.DataFrame(X[idx][:, genes].toarray(), index=ids[idx])


Q, R = frame(q), frame(r)
print(Q.shape, R.shape, len(test))
```

```text
(2600, 1200) (12000, 1200) 48
```

## 查看组织

```python
# GEF 中的 CellBin 轮廓以细胞中心为相对原点。
xy = np.c_[cells["x"], cells["y"]].astype(float)
with h5py.File(gef) as h:
    borders = h["cellBin/cellBorder"][:]
footprints = smk.pl.cellbin_field(xy, borders, q, cells["expCount"], ids=ids, title="Mouse olfactory bulb")
plt.show()
```

![Stereo-seq：小鼠嗅球单细胞 RNA 转移 图 1](_static/stereo-figure-1.png)

## 运行映射

```python
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from scipy.special import softmax


def transform(frame):
    z = np.log1p(1e4 * normalize(frame.to_numpy(dtype=float), norm="l1"))
    return np.clip((z - z.mean(0)) / np.maximum(z.std(0), 0.35), -4, 4)
```

**按相似度给候选细胞加权**

```python
with threadpool_limits(limits=4):
    embedding = PCA(n_components=24, random_state=50).fit_transform(
        transform(pd.concat([Q, R]))
    )
    scores, support = smk.methods.correlation_scores(
        embedding[: len(Q)], embedding[len(Q) :], metric="cosine"
    )
    scores = np.where(support, scores, -np.inf)
    idx = np.argpartition(-scores, 39, axis=1)[:, :40]
    weights = softmax(np.take_along_axis(scores, idx, axis=1) / 0.07, axis=1)
```

```python
assert np.allclose(weights.sum(1), 1)
print(weights.shape)
```

```text
(2600, 40)
```

## 转移特征

```python
assay = pd.DataFrame(X[:, test].toarray(), index=ids, columns=symbols[test])
obs = assay.loc[Q.index]
values = assay.loc[R.index].to_numpy()[idx]
```

**使用相同权重转移表达**

```python
pred = pd.DataFrame(
    np.einsum("ij,ijk->ik", weights, values), index=Q.index, columns=obs.columns
)
```

```python
markers = ["Apoe", "Apod", "Pcp4"]
assert set(markers).issubset(obs.columns) and obs.index.equals(pred.index)
assert set(markers).isdisjoint(symbols[genes])
```

## 结果可视化

```python
# 查询细胞按 GEF 选区的顺序排列。
lo, hi = xy[q].min(0) - 20, xy[q].max(0) + 20
style = dict(footprints=footprints, transform="linear", cmap="teal")
smk.pl.spatial_compare(obs, pred, markers, bounds=(*lo, *hi), **style)
plt.show()
```

![Stereo-seq：小鼠嗅球单细胞 RNA 转移 图 2](_static/stereo-figure-2.png)

```python
zoom = (* (lo + (hi - lo) * [0.24, 0.29]), * (lo + (hi - lo) * [0.62, 0.73]))
smk.pl.spatial_compare(obs, pred, markers, bounds=zoom, **style)
plt.show()
```

![Stereo-seq：小鼠嗅球单细胞 RNA 转移 图 3](_static/stereo-figure-3.png)
