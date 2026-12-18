# 蛋白质转移：肾癌组织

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
SpatialMapKit 0.3.0
```

## 下载数据

来自 10x Genomics 的人肾癌 Xenium 数据，包含单细胞 RNA 和抗体计数、细胞边界及 DAPI 图像（CC BY 4.0）。

**数据来源与引用**　[10x Genomics Xenium human renal carcinoma dataset](https://www.10xgenomics.com/datasets/xenium-protein-ffpe-human-renal-carcinoma)

通过 HTTP 范围请求读取 10x 原始压缩包中的指定文件。用 SMK_RAW 指定缓存位置，两个成像文件共约 740 MB。

```python
import struct, zlib

url = "https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_outs.zip"


def member(name, start, length, size):
    path = cache / name
    if not path.exists():
        record = fetch(
            name + ".record", url, length, f"{start}-{start + length - 1}"
        ).read_bytes()
        assert record[:4] == b"PK\x03\x04"
        n, extra = struct.unpack_from("<HH", record, 26)
        assert record[30 : 30 + n].decode().endswith(name)
        body = record[30 + n + extra :]
        data = zlib.decompress(body, -15) if record[8] == 8 else body[:size]
        assert len(data) == size
        path.write_bytes(data)
    else:
        print("Cached file", name)
    assert path.stat().st_size == size
    return path


counts = member("cell_feature_matrix.h5", 18829403953, 31752502, 32075495)
cells = member("cells.csv.gz", 18861156455, 26252398, 26951367)
```

```python
import tifffile, zlib, struct
from xml.etree import ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def extract_member(path, key, start, size, expected):
    if path.exists() and path.stat().st_size == expected:
        return path

    def chunk(i):
        left = start + i * 3000000
        right = min(start + size + 200, left + 3000000)
        name = f"{path.name}.{i:04d}.part"
        part = run / name
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "-r",
                f"{left}-{right - 1}",
                "--max-filesize",
                str(right - left),
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        assert part.stat().st_size == right - left
        return part

    dec = zlib.decompressobj(-15)
    with ThreadPoolExecutor(6) as pool, path.open("xb") as f:
        for i, part in enumerate(
            pool.map(chunk, range((size + 200 + 2999999) // 3000000))
        ):
            data = part.read_bytes()
            if i == 0:
                n, extra = struct.unpack_from("<HH", data, 26)
                assert data[30 : 30 + n].decode() == key
                data = data[30 + n + extra :]
            f.write(dec.decompress(data))
        assert dec.eof and f.tell() == expected
    return path


dapi = extract_member(
    cache / "ch0000_dapi.ome.tif",
    "morphology_focus/ch0000_dapi.ome.tif",
    6060896169,
    699043725,
    699058463,
)
boundary_file = extract_member(
    cache / "cells.parquet", "cell_boundaries.parquet", 35637498251, 39674111, 40493144
)
with tifffile.TiffFile(dapi) as tif:
    pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
    pixel_size = float(pixels.attrib["PhysicalSizeX"])
    assert float(pixels.attrib["PhysicalSizeY"]) == pixel_size == 0.2125
    height, width = tif.pages[0].shape
    overview = tif.pages[0].pages[3].asarray(maxworkers=2)
print(overview.shape, pixel_size)
```

```text
(1708, 3375) 0.2125
```

## 读取与预处理

```python
def tenx(path):
    with h5py.File(path) as h:
        g = h["matrix"]
        X = sp.csr_matrix(
            (g["data"][:].astype("int32"), g["indices"][:], g["indptr"][:]),
            shape=tuple(g["shape"][:][::-1]),
        )
        return (
            X,
            pd.Index(g["barcodes"][:].astype(str)),
            pd.Index(g["features/name"][:].astype(str)),
            g["features/feature_type"][:].astype(str),
        )


def panel(X, ids, features, rows, cols):
    return pd.DataFrame(
        X[rows][:, cols].toarray(), index=ids[rows], columns=features[cols]
    )


X, ids, names, kinds = tenx(counts)
coords = pd.read_csv(
    cells, usecols=["cell_id", "x_centroid", "y_centroid"], index_col="cell_id"
).loc[ids]
rna = np.where(kinds == "Gene Expression")[0]
adt = np.where(kinds == "Protein Expression")[0]
ok = np.asarray(X[:, rna].sum(1)).ravel() > 0
dist = np.linalg.norm(coords.to_numpy() - coords.median().to_numpy(), axis=1)
q = np.argsort(np.where(ok, dist, np.inf))[:600]
r = rng.choice(np.flatnonzero(ok & (dist > dist[q].max() + 100)), 2000, replace=False)
Q, R = [panel(X, ids, names, rows, rna) for rows in (q, r)]
xy = coords.loc[Q.index]
assay = None
title = "Xenium RCC"
markers = ["HLA-DR", "CD45", "CD68"]
assay, truth = [panel(X, ids, names, rows, adt)[markers] for rows in (r, q)]
```

```python
genes = Q.columns.intersection(R.columns, sort=False)
genes = genes[(R[genes].sum() > 0) & (Q[genes].sum() > 0)]
Q, R = Q[genes], R[genes]
Q, R = Q.loc[Q.sum(axis=1) > 0], R.loc[R.sum(axis=1) > 0]
xy = xy.loc[Q.index].copy()
xy.columns = ["x", "y"]
assert Q.index.is_unique and R.index.is_unique and Q.columns.is_unique
assert Q.index.intersection(R.index).empty
assert len(R) >= len(Q) > 0 and np.isfinite(xy.values).all()
print("Query, reference, shared features", len(Q), len(R), len(genes))
display(Q.iloc[:3, :5])
```

```text
Query, reference, shared features 600 2000 403
```

```text
ABCC11  ACE2  ACKR1  ACTA2  ACTG2
jffdliib-1       0     0      0      0      0
jffdmgnc-1       0     3      0      4      4
jffdfgfd-1       0     0      0      0      0
```

## 查看组织

```python
# 按像素读取肾癌 DAPI 局部图像。实测和转移蛋白使用同一视野。
import tifffile, numpy as np
from PIL import Image


def read_crop(path, box):
    x0, y0, x1, y1 = box
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert 0 <= x0 < x1 <= page.imagewidth and 0 <= y0 < y1 <= page.imagelength
        tw, th = page.tilewidth, page.tilelength
        ncols = (page.imagewidth + tw - 1) // tw
        crop = np.zeros((y1 - y0, x1 - x0), page.dtype)
        for j in range(y0 // th, (y1 - 1) // th + 1):
            for i in range(x0 // tw, (x1 - 1) // tw + 1):
                k = j * ncols + i
                tif.filehandle.seek(page.dataoffsets[k])
                buf = tif.filehandle.read(page.databytecounts[k])
                tile = page.decode(buf, k)[0][0, :, :, 0]
                l, t = max(i * tw, x0), max(j * th, y0)
                r, b = min((i + 1) * tw, x1), min((j + 1) * th, y1)
                crop[t - y0 : b - y0, l - x0 : r - x0] = tile[
                    t - j * th : b - j * th, l - i * tw : r - i * tw
                ]
    return crop


import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import PolyCollection
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle


def tissue(ax, signal, extent):
    gray = np.clip(signal.astype(float) / np.percentile(signal, 99.8), 0, 1)
    ax.imshow(
        gray,
        extent=extent,
        vmin=0,
        vmax=1,
        origin="upper",
        cmap=LinearSegmentedColormap.from_list(
            "dapi", ["#061026", "#385a99", "#edfaff"]
        ),
    )
    ax.set_aspect("equal")
    ax.axis("off")


box = np.array([5830, 2330, 6260, 2760])
px = np.rint(box / pixel_size).astype(int)
crop = read_crop(dapi, px)
extent = px[[0, 2, 3, 1]] * pixel_size


context = np.array([5500, 2050, 6580, 3040])
roi = np.rint(context / pixel_size).astype(int)
zoom = read_crop(dapi, roi)
fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.85, 1]}, layout="constrained"
)
tissue(axes[0], overview, [0, width * pixel_size, height * pixel_size, 0])
tissue(axes[1], zoom, roi[[0, 2, 3, 1]] * pixel_size)
for ax, rect, title in zip(
    axes, [context, box], ["Renal carcinoma  /  DAPI", "Query field  /  DAPI"]
):
    x, y, u, v = rect
    ax.add_patch(Rectangle((x, y), u - x, v - y, fill=False, lw=1.5, ec="#ffbc57"))
    ax.set_title(title, weight="bold")
plt.show()
```

![蛋白质转移：肾癌组织 图 1](_static/protein-figure-1.png)

## 运行映射

```python
import anndata as ad

ref = ad.AnnData(R)
st = ad.AnnData(Q)
st.obsm["spatial"] = xy.to_numpy()
```

**将参考细胞映射到空间位置**

```python
problem = smk.Mapping(ref, st, task="cell_unique")
prepared = problem.prepare(features="shared")
result = prepared.solve(method="cosine")
```

```python
m = result.assignments.set_index("spatial_id").loc[Q.index]
assert m.reference_id.is_unique and m.reference_id.isin(R.index).all()
assert len(m) == len(Q)
out = run / "result"
out.mkdir()
m.to_csv(out / "mapping.csv")
display(m[["reference_id"]].head())
```

```text
reference_id
jffdliib-1   lppobgkl-1
jffdmgnc-1   jjdlnkfi-1
jffdfgfd-1   ihkglidh-1
dheiaeag-1   cooiciib-1
jffdnkck-1   mglolmni-1
```

## 转移特征

**按参考细胞 ID 转移特征**

```python
pred = (
    result.transfer(assay.loc[R.index, markers], reduce="mean")
    .to_df()
    .loc[Q.index, markers]
)
```

```python
np.testing.assert_allclose(pred, assay.loc[m.reference_id, markers], atol=1e-6)
obs = truth.loc[Q.index, markers]
```

## 结果可视化

```python
# 实测与预测使用同一视野和坐标范围。
boundaries = pd.read_parquet(boundary_file)
selected = boundaries[boundaries.cell_id.isin(obs.index)]
lookup = {
    key: g[["vertex_x", "vertex_y"]].to_numpy()
    for key, g in selected.groupby("cell_id")
}
polys = [lookup[key] for key in obs.index]
assert len(polys) == len(obs) and obs.index.equals(pred.index)


def scale_bar(ax):
    ax.plot([5843, 5893], [2743, 2743], color="white", lw=2)
    ax.text(5843, 2734, "50 µm", color="white", fontsize=8)


cmap = LinearSegmentedColormap.from_list(
    "protein", ["#2b3578", "#0089a2", "#48d4b6", "#ffe770", "#ff823b"]
)
fig, axes = plt.subplots(2, 3, figsize=(13, 9.4), layout="constrained")
for j, gene in enumerate(["CD45", "CD68", "HLA-DR"]):
    norm = Normalize(0, np.log1p(max(obs[gene].max(), pred[gene].max())))
    for i, frame in enumerate([obs, pred]):
        ax = axes[i, j]
        tissue(ax, crop, extent)
        signal = np.log1p(frame[gene].to_numpy())
        colors = cmap(norm(signal))
        colors[:, 3] = 0.72 * (signal > 0)
        ax.add_collection(
            PolyCollection(
                polys, facecolors=colors, edgecolors="#93b3c455", linewidths=0.15
            )
        )
        scale_bar(ax)
        if i == 0:
            ax.set_title(gene, fontsize=16, weight="bold")
        if j == 0:
            ax.text(
                -0.04,
                0.5,
                ["Measured protein", "Transferred protein"][i],
                rotation=90,
                weight="bold",
                fontsize=13,
                va="center",
                ha="center",
                transform=ax.transAxes,
            )
    bar = fig.colorbar(
        ScalarMappable(norm, cmap),
        ax=axes[:, j],
        orientation="horizontal",
        shrink=0.72,
        pad=0.02,
        aspect=24,
    )
    bar.set_label("log(1 + antibody count)")
    bar.outline.set_visible(False)
plt.show()
```

![蛋白质转移：肾癌组织 图 2](_static/protein-figure-2.png)
