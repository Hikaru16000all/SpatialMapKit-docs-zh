# Visium HD：从空间网格到细胞

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
from PIL import Image
import gzip
```

## 下载数据

NCBI GEO 提供两份小鼠肾脏样本 47822-7 和 47822-8 的 Visium HD 数据，包括 2 µm 网格 RNA 计数、组织图像和细胞分割数据。

**数据来源与引用**　[GEO GSM10122934 · 47822-7](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122934) · [GEO GSM10122935 · 47822-8](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10122935)

从 GEO 下载目标样本 47822-7 和参考样本 47822-8。

```python
files = smk.datasets.visium_hd_kidney()
```

## 读取与预处理

```python
published = smk.io.read_10x_counts(files.published)
bins = smk.io.read_hd_bins(
    files.counts, files.mapping, files.positions, files.scale,
    published=published, library=files.sample, tile_index=(3, 12), tile_size=230,
)
cells = smk.pp.reconstruct_cells(bins, published=published)
print(bins.shape, cells.shape)
```

```text
(32086, 19059) (1440, 19059)
```

```python
reference, query, genes, held = smk.pp.prepare_cells(
    smk.io.read_10x_counts(files.reference), cells, heldout=files.heldout,
    sample=files.sample, source=files.source, depth_range=(50, 3000),
    n_reference=12000, n_genes=1500, seed=50,
)
print(query.shape, reference.shape)
```

```text
(1213, 19059) (12000, 19059)
```

## 查看组织

```python
# 将小鼠肾脏选区换算为 hires 图像像素。
scale = bins.uns["spatial"][files.sample]["scalefactors"]
image = np.asarray(Image.open(gzip.open(files.image)))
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
