# 快速入门 · Visium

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


import anndata as ad
import tarfile, json
import pandas as pd, numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
import tarfile, json


def bar(fig, ax, norm, cmap, label):
    c = fig.colorbar(
        mpl.cm.ScalarMappable(norm, cmap),
        ax=ax,
        orientation="horizontal",
        shrink=0.73,
        pad=0.025,
        aspect=25,
    )
    c.outline.set_visible(False)
    c.ax.tick_params(labelsize=8, length=2)
    c.set_label(label, fontsize=9)


ink = LinearSegmentedColormap.from_list(
    "ink", ["#eff3ef", "#99d7ca", "#229a95", "#134c65", "#231839"]
)
amber = LinearSegmentedColormap.from_list(
    "amber", ["#fff6dd", "#ffce59", "#fa7344", "#bb1949", "#490540"]
)
```

```text
SpatialMapKit 0.3.0
```

## 下载数据

NCBI GEO 收录了乳腺肿瘤样本 P26 的 Visium 空间点位 RNA 计数和组织图像（GSM10145012），以及 Xenium 单细胞 RNA 计数（GSM10116355）。

**数据来源与引用**　[GEO GSM10145012 · Visium](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10145012) · [GEO GSM10116355 · Xenium](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10116355)

下载 Visium 和 Xenium 原始导出文件。

```python
def geo(name, size):
    sample = name.split("_")[0]
    url = (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/"
        + sample[:-3]
        + "nnn/"
        + sample
        + "/suppl/"
        + name
    )
    return fetch(name, url, size)


prefix = "GSM10145012_P26_Vis_"
raw = geo(prefix + "raw_feature_bc_matrix.h5", 66238613)
positions = geo(prefix + "spatial_tissue_positions.csv.gz", 188215)
image_file = geo(prefix + "spatial_aligned_tissue_image.jpg.gz", 1582204)
factors = geo(prefix + "spatial_scalefactors_json.json.gz", 201)
sc = geo("GSM10116355_P26_Xe5k_cell_feature_matrix.h5", 167930832)
```

## 读取与预处理

```python
def counts(path):
    with h5py.File(path) as f:
        g = f["matrix"]
        ids = pd.Index(g["barcodes"][:].astype(str))
        names = pd.Index(g["features/name"][:].astype(str))
        stable = pd.Index(g["features/id"][:].astype(str))
        keep = (
            g["features/feature_type"][:] == b"Gene Expression"
        ) & ~names.duplicated(False)
        matrix = sp.csr_matrix(
            (g["data"][:].astype("int32"), g["indices"][:], g["indptr"][:]),
            shape=tuple(g["shape"][:][::-1]),
        )
    assert stable.is_unique and ids.is_unique
    return ad.AnnData(
        matrix[:, keep],
        obs=pd.DataFrame(index=ids),
        var=pd.DataFrame({"symbol": names[keep]}, index=stable[keep]),
    )


spots = counts(raw)
cells = counts(sc)
shared = spots.var_names.intersection(cells.var_names)
symbols = spots.var.loc[shared, "symbol"]
shared = shared[symbols.eq(cells.var.loc[shared, "symbol"])]
held = "EPCAM KRT8 KRT19 KRT5 MUC1 ERBB2 CDH1 GATA3 FABP7 S100A8 S100A9 DCN LUM FN1 ACTA2 TAGLN VIM PECAM1 VWF CD74 HLA-DRA CD3E CD79A MS4A1 CD68 LYZ CXCL14 CXCL12 SFRP2 POSTN FAP".split()
test = shared[symbols.loc[shared].isin(held)]
train = shared.difference(test, sort=False)
assert len(test) > 20 and train.intersection(test).empty
scale = json.load(gzip.open(factors))
pos = pd.read_csv(positions, index_col="barcode")
xy = (
    pos.loc[pos.in_tissue == 1, ["pxl_col_in_fullres", "pxl_row_in_fullres"]]
    * scale["regist_target_img_scalef"]
)
window = (1840, 1490, 2560, 2190)
x, y, u, w = window
field = xy[xy.iloc[:, 0].between(x, u) & xy.iloc[:, 1].between(y, w)]
query = spots[field.index].copy()
depth = cells[:, train].X.sum(1).A1
pool = np.flatnonzero(depth >= 300)
reference = cells[rng.choice(pool, 5000, replace=False)].copy()
total = reference[:, train].X.sum(0).A1
genes = train[np.argsort(-total.astype(float))[:1200]]
query = query[query[:, genes].X.sum(1).A1 >= 100].copy()
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

query.obsm["spatial"] = xy.loc[query.obs_names].to_numpy()
with threadpool_limits(limits=2):
    z = TruncatedSVD(20, random_state=50).fit_transform(
        normalize(reference[:, genes].X)
    )
    labels = KMeans(8, n_init=5, random_state=50).fit_predict(z)
reference.obs["cell_type"] = ["cluster" + str(i) for i in labels]
assert not genes.intersection(test).size
print(query.shape, reference.shape)
```

```text
(742, 37062) (5000, 5101)
```

## 查看组织

```python
# 这里使用 P26 的图像比例与裁剪范围。更换切片时需重新确定边界。
a = np.asarray(Image.open(gzip.open(image_file)).convert("RGB"))


def tissue(ax):
    ax.imshow(a)
    ax.set(xlim=(x, u), ylim=(w, y))
    ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
axes[0].imshow(a)
axes[0].set(xlim=(850, 3850), ylim=(3900, 780), title="P26 · breast tissue")
axes[0].add_patch(Rectangle((x, y), u - x, w - y, ec="#e96521", lw=2, fill=False))
axes[0].axis("off")
tissue(axes[1])
axes[1].set_title("Visium · selected field")
plt.show()
```

![快速入门 · Visium 图 1](_static/quick-figure-1.png)

## 运行映射

**设置每个 spot 的容量**

```python
capacity = smk.pp.estimate_cells_per_spot(query, method="cytospace", features=genes)
```

**将参考细胞映射到空间位置**

```python
mapping = smk.Mapping(reference, query, task="spot_capacity")
result = mapping.prepare(features=genes, capacity=capacity).solve(method="cytospace")
```

```python
print(len(result.assignments))
```

```text
3334
```

## 转移特征

```python
markers = ["VIM", "EPCAM", "KRT5"]
obs = query[:, test].to_df()
```

**重建留出基因表达**

```python
prediction = result.reconstruct(features=list(test), reduce="sum")
```

```python
pred = prediction.to_df()
missing = ~prediction.obs.prediction_valid
pred.loc[missing, :] = np.nan
obs.columns = pred.columns = symbols.loc[test].to_numpy()
assert obs.index.equals(pred.index) and set(markers).issubset(obs.columns)
```

## 结果可视化

```python
# 实测与预测使用同一视野和坐标范围。
def overlay(ax, frame, g, norm):
    co = xy.loc[frame.index].values
    r = scale["spot_diameter_fullres"] * scale["regist_target_img_scalef"] / 2
    from matplotlib.collections import EllipseCollection

    v = frame[g].values
    colors = amber(norm(v))
    colors[:, 3] = np.clip(np.where(v > 0, 0.95, 0), 0, 0.95)
    ax.add_collection(
        EllipseCollection(
            2 * r,
            2 * r,
            0,
            units="xy",
            offsets=co,
            transOffset=ax.transData,
            facecolors=colors,
            linewidths=0,
        )
    )


fig, axes = plt.subplots(2, 3, figsize=(12, 8.3), layout="constrained")
for j, g in enumerate(markers):
    norm = Normalize(0, 1)
    for i, t in enumerate([obs, pred]):
        ax = axes[i, j]
        tissue(ax)
        if i == 1 and missing.any():
            ax.scatter(
                *xy.loc[pred.index[missing]].values.T,
                marker="x",
                s=14,
                c="navy",
                label="Unassigned",
            )
            ax.legend(loc="lower right", fontsize=7)
        overlay(ax, np.log1p(t[[g]].dropna()) / np.log1p(t[g].quantile(0.99)), g, norm)
        if i == 0:
            ax.set_title(g, style="italic", fontsize=15)
        if not j:
            ax.text(
                -0.05,
                0.5,
                ["Measured RNA", "Predicted RNA"][i],
                rotation=90,
                weight="bold",
                fontsize=13,
                transform=ax.transAxes,
                va="center",
            )
    bar(fig, axes[:, j], norm, amber, "Relative log RNA / panel P99")
plt.show()
```

![快速入门 · Visium 图 2](_static/quick-figure-2.png)
