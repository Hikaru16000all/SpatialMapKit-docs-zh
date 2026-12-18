# Visium HD：从空间网格到细胞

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
import bin2cell as b2c
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from PIL import Image
```

```text
SpatialMapKit 0.3.1.dev0
```

## 下载数据

NCBI GEO 提供两份小鼠肾脏样本 47822-7 和 47822-8 的 Visium HD 数据，包括 2 µm 网格 RNA 计数、组织图像和细胞分割数据。

**数据来源与引用**　[GEO GSM10122934 · 47822-7](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122934) · [GEO GSM10122935 · 47822-8](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122935)

从 GEO 下载目标样本 47822-7 和参考样本 47822-8。

```python
sizes = {
    "GSM10122934_47822-7_barcode_mappings.parquet.gz": 59949761,
    "GSM10122934_47822-7_cell_filtered_feature_cell_matrix.h5": 33584007,
    "GSM10122934_47822-7_square_002um_filtered_feature_bc_matrix.h5": 122760124,
    "GSM10122934_47822-7_square_002um_scalefactors_json.json.gz": 245,
    "GSM10122934_47822-7_square_002um_tissue_positions.parquet.gz": 166536871,
    "GSM10122934_47822-7_tissue_hires_image.png.gz": 21029818,
    "GSM10122935_47822-8_cell_filtered_feature_cell_matrix.h5": 59337925,
}


def original(sample, suffix):
    accession = sample.split("_")[0]
    name = sample + "_" + suffix
    return fetch(
        name,
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10122nnn/"
        + accession
        + "/suppl/"
        + name,
        size=sizes[name],
    )


sample = "GSM10122934_47822-7"
source = "GSM10122935_47822-8"
counts = original(sample, "square_002um_filtered_feature_bc_matrix.h5")
scale_path = original(sample, "square_002um_scalefactors_json.json.gz")
image_path = original(sample, "tissue_hires_image.png.gz")
mapping_path = original(sample, "barcode_mappings.parquet.gz")
position_path = original(sample, "square_002um_tissue_positions.parquet.gz")
check_path = original(sample, "cell_filtered_feature_cell_matrix.h5")
reference_path = original(source, "cell_filtered_feature_cell_matrix.h5")
```

## 读取与预处理

```python
def read_counts(path, selected=None):
    with h5py.File(path) as h:
        g = h["matrix"]
        names = pd.Index(g["features/name"][:].astype(str))
        ids = g["barcodes"][:]
        X = sp.csr_matrix(
            (g["data"][:].astype(np.int32), g["indices"][:], g["indptr"][:]),
            shape=tuple(g["shape"][:][::-1]),
        )
        if selected is not None:
            ix = np.flatnonzero(pd.Index(ids).isin(selected.to_numpy(dtype=ids.dtype)))
            X, ids = X[ix], ids[ix]
    obj = ad.AnnData(
        X, obs=pd.DataFrame(index=ids.astype(str)), var=pd.DataFrame(index=names)
    )
    obj.var_names_make_unique()
    return obj


def batches(path, columns):
    local = run / path.stem
    with gzip.open(path) as src, local.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    for chunk in pq.ParquetFile(local).iter_batches(batch_size=250000, columns=columns):
        yield chunk.to_pandas()


parts = []
for a in batches(mapping_path, ["square_002um", "cell_id", "in_cell"]):
    a = a[a.in_cell & a.cell_id.notna()]
    z = a.cell_id.str.slice(7, 16).astype(int)
    codes = a.square_002um
    block = pd.DataFrame(
        {
            "id": z,
            "row": codes.str.slice(8, 13).astype(int),
            "col": codes.str.slice(14, 19).astype(int),
        }
    )
    parts.append(block)
grid = pd.concat(parts, ignore_index=True)
summary = grid.groupby("id").agg(
    row=("row", "mean"), col=("col", "mean"), size=("id", "size")
)
summary = summary[summary["size"].between(5, 100)]
tile = (summary[["row", "col"]] // 230).astype(int)
screen = read_counts(check_path)
available = pd.Index(screen.obs_names.str.slice(7, 16).astype(int))
tile = tile.loc[tile.index.intersection(available)]
best = (3, 12)
chosen = tile.index[(tile.to_numpy() == best).all(1)]
local = grid[grid.id.isin(chosen)]
barcodes = ["s_002um_%05d_%05d-1" % (r, c) for r, c in zip(local.row, local.col)]
membership = pd.DataFrame(
    {"cell_id": ["cellid_%09d-1" % i for i in local.id]}, index=barcodes
)
assert membership.index.is_unique
del grid, parts
print(len(chosen), best)
parts = []
for a in batches(
    position_path,
    ["barcode", "array_col", "array_row", "pxl_col_in_fullres", "pxl_row_in_fullres"],
):
    parts.append(a[a.barcode.isin(membership.index)])
positions = (
    pd.concat(parts).set_index("barcode", verify_integrity=True).loc[membership.index]
)
positions["cell_id"] = membership.cell_id
bins = read_counts(counts, positions.index)
bins.obs = positions.loc[bins.obs_names].copy()
bins.obsm["spatial"] = bins.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
scale = json.load(gzip.open(scale_path))
assert scale["bin_size_um"] == 2
bins.uns["spatial"] = {sample: {"scalefactors": scale.copy()}}
codes, keys = pd.factorize(bins.obs.cell_id)
centers = bins.obs.groupby("cell_id")[
    ["pxl_col_in_fullres", "pxl_row_in_fullres"]
].mean()
centers.columns = ["x", "y"]
segmentation = smk.pp.segment_cells(
    bins, method="centroids", centroids=centers.loc[keys], scale=1
)
labels = segmentation.centroids.index.get_indexer(bins.obs.cell_id) + 1
assert np.array_equal(labels, codes + 1)
bins.obs["labels"] = labels
cells = b2c.bin_to_cell(bins, labels_key="labels")
cells.obs_names = keys[cells.obs.object_id.to_numpy() - 1].astype(str)
published = screen
assert cells.var_names.equals(published.var_names)
assert (cells.X - published[cells.obs_names].X).nnz == 0
assert cells.obs_names.is_unique and cells.obs.bin_count.sum() == bins.n_obs
print(bins.shape, cells.shape)
```

```text
1440 (3, 12)
```

```text
(32086, 19059) (1440, 19059)
```

```python
held = "Kap Umod Gpx3 Aqp2 Aqp1 Egf Slc27a2 Pck1 Aldob Acsm2 Acy3 Tcn2 Lrp2 Miox Slc5a2 Calb1 Kcnj1 Slc12a3 Slc22a6 Clu Spp1 Atp6v1b1 Slc26a4 Krt8 Krt18 Igfbp7 Ass1".split()


def training_depth(data):
    train = data.var_names.difference(held, sort=False)
    return data[:, train].X.sum(1).A1


reference = read_counts(reference_path)
depth = training_depth(reference)
pool = np.flatnonzero((depth >= 50) & (depth <= 3000))
reference = reference[rng.choice(pool, 12000, replace=False)].copy()
reference.obs_names = source + ":" + reference.obs_names
depth = training_depth(cells)
query = cells[(depth >= 50) & (depth <= 3000)].copy()
query.obs_names = sample + ":" + query.obs_names
assert query.obs_names.intersection(reference.obs_names).empty
shared = reference.var_names.intersection(query.var_names).difference(held, sort=False)
total = reference[:, shared].X.sum(0).A1
genes = shared[np.argsort(-total)[:1500]]
query = query[query[:, genes].X.sum(1).A1 > 0].copy()
reference = reference[reference[:, genes].X.sum(1).A1 > 0].copy()
print(query.shape, reference.shape)
held = [g for g in held if g in query.var_names and g in reference.var_names]
assert not genes.intersection(held).size
print("Withheld genes:", held)
```

```text
(1213, 19059) (12000, 19059)
Withheld genes: ['Kap', 'Umod', 'Gpx3', 'Aqp2', 'Aqp1', 'Egf', 'Slc27a2', 'Pck1', 'Aldob', 'Acsm2', 'Acy3', 'Tcn2', 'Lrp2', 'Miox', 'Slc5a2', 'Calb1', 'Kcnj1', 'Slc12a3', 'Slc22a6', 'Clu', 'Spp1', 'Atp6v1b1', 'Slc26a4', 'Krt8', 'Krt18', 'Igfbp7', 'Ass1']
```

## 查看组织

```python
# 将小鼠肾脏选区换算为 hires 图像像素。
image = np.asarray(Image.open(gzip.open(image_path)))
factor = scale["tissue_hires_scalef"]
xy = query.obsm["spatial"] * factor
bounds = (* (xy.min(0) - 12), * (xy.max(0) + 12))
smk.pl.tissue(image, bounds=bounds, titles=("Mouse kidney / Visium HD", "Selected field"))
plt.show()
```

![Visium HD：从空间网格到细胞 图 1](_static/hd-figure-1.png)

## 运行映射

**将参考细胞映射到空间位置**

```python
problem = smk.Mapping(
    reference[:, genes].copy(), query[:, genes].copy(), task="cell_unique"
)
result = problem.prepare(features="shared").solve(method="cosine")
```

```python
links = result.assignments.set_index("spatial_id").loc[query.obs_names]
assert links.reference_id.is_unique and len(links) == query.n_obs
display(links[["reference_id"]].head())
```

```text
reference_id
GSM10122934_47822-7:cellid_000207833-1  GSM10122935_47822-8:cellid_000073027-1
GSM10122934_47822-7:cellid_000206197-1  GSM10122935_47822-8:cellid_000115880-1
GSM10122934_47822-7:cellid_000207685-1  GSM10122935_47822-8:cellid_000174227-1
GSM10122934_47822-7:cellid_000206452-1  GSM10122935_47822-8:cellid_000052373-1
GSM10122934_47822-7:cellid_000207243-1  GSM10122935_47822-8:cellid_000010266-1
```

## 转移特征

```python
obs = query[:, held].to_df()
```

**按参考细胞 ID 转移特征**

```python
pred = result.transfer(reference[:, held].to_df()).to_df().loc[query.obs_names]
```

```python
np.testing.assert_allclose(pred, reference[links.reference_id, held].to_df())
markers = ["Kap", "Gpx3", "Umod"]
assert set(markers).issubset(obs.columns) and obs.index.equals(pred.index)
```

## 结果可视化

```python
# 用重建细胞 ID 的后缀关联原始 bin。
ids = query.obs_names.to_series().str.split(":").str[-1]
footprints = smk.pl.bin_footprints(bins, ids, side=scale["spot_diameter_fullres"], scale=factor)
smk.pl.footprint_scores(footprints, links.score, image=image, bounds=bounds, title="Cosine similarity")
plt.show()

smk.pl.spatial_compare(obs, pred, markers, footprints=footprints,
                       image=image, bounds=bounds, cmap="autumn")
plt.show()
```

![Visium HD：从空间网格到细胞 图 2](_static/hd-figure-2.png)

![Visium HD：从空间网格到细胞 图 3](_static/hd-figure-3.png)
