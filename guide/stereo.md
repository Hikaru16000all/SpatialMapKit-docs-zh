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
Q, R = cells[q, genes].to_df(), cells[r, genes].to_df()
print(Q.shape, R.shape, len(test))
```

```text
(2600, 1200) (12000, 1200) 48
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
assay = cells[:, test].to_df()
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
assert set(markers).isdisjoint(genes)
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
