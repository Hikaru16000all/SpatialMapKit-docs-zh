# Stereo-seq：小鼠嗅球单细胞 RNA 转移

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
```

## 下载数据

STOmics 小鼠嗅球数据集的 adjusted CellBin 文件包含 Stereo-seq RNA 计数、细胞坐标和分割边界。

**数据来源与引用**　[STOmics mouse olfactory bulb dataset](https://en.stomics.tech/col1331/index.html)

下载厂商调整后的 CellBin 矩阵及细胞边界。

```python
files = smk.datasets.stereo_bulb()
```

## 读取与预处理

```python
cells = smk.io.read_cellbin(files.gef)
q, r, genes, test = smk.pp.select_cellbin(
    cells, heldout=files.heldout, center=(5100, 7200), min_counts=420,
    n_query=2600, n_reference=12000, n_genes=1200, seed=50,
)
query, reference = cells[q], cells[r]
print(query.n_obs, reference.n_obs, len(test))
```

```text
2600 12000 48
```

## 查看组织

```python
# GEF 中的 CellBin 轮廓以细胞中心为相对原点。
xy = cells.obsm["spatial"]
footprints = smk.pl.cellbin_field(
    xy, cells.obsm["borders"], q, cells.obs["expCount"],
    ids=cells.obs_names, title="Mouse olfactory bulb",
)
plt.show()
```

![Stereo-seq：小鼠嗅球单细胞 RNA 转移 图 1](_static/stereo-figure-1.png)

## 运行映射

**按相似度给候选细胞加权**

```python
result = (
    smk.Mapping(reference, query, task="cell_weighted")
    .prepare(features=genes)
    .solve(method="pca_knn", n_components=24, n_neighbors=40, temperature=0.07, seed=50)
)
```

```python
print(result.weights.shape)
```

```text
(2600, 12000)
```

## 转移特征

**按邻居权重重建留出基因表达**

```python
obs, pred = result.expression_frames(test)
```

```python
markers = ["Apoe", "Apod", "Pcp4"]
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
