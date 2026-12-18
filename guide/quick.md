# 快速入门 · Visium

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

NCBI GEO 收录了乳腺肿瘤样本 P26 的 Visium 空间点位 RNA 计数和组织图像（GSM10145012），以及 Xenium 单细胞 RNA 计数（GSM10116355）。

**数据来源与引用**　[GEO GSM10145012 · Visium](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10145012) · [GEO GSM10116355 · Xenium](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM10116355)

下载 Visium 和 Xenium 原始导出文件。

```python
files = smk.datasets.visium_p26()
```

## 读取与预处理

```python
spots = smk.io.read_10x_rna(files.counts)
cells = smk.io.read_10x_rna(files.reference)
xy, scale = smk.io.read_spot_positions(files.positions, files.scale)
window = (1840, 1490, 2560, 2190)

reference, query, genes, test = smk.pp.prepare_spots(
    spots, cells, xy, bounds=window, heldout=files.heldout,
    n_reference=5000, n_genes=1200, min_reference=300, min_spot=100, seed=50,
)
reference.obs["cell_type"] = smk.pp.cluster_reference(reference, genes, n_clusters=8)
print(query.shape, reference.shape)
```

```text
(742, 37062) (5000, 5101)
```

## 查看组织

```python
# 这些边界使用 P26 配准图像的像素坐标。
image = np.asarray(Image.open(gzip.open(files.image)).convert("RGB"))
smk.pl.tissue(image, bounds=window, context=(850, 780, 3850, 3900),
              titles=("P26 / Breast tissue", "Visium / Selected field"))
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
obs.columns = pred.columns = spots.var.loc[test, "symbol"].to_numpy()
assert obs.index.equals(pred.index) and set(markers).issubset(obs.columns)
```

## 结果可视化

```python
diameter = scale["spot_diameter_fullres"] * scale["regist_target_img_scalef"]
smk.pl.spatial_compare(obs, pred, markers, xy=xy, diameter=diameter,
                       image=image, bounds=window, cmap="YlOrRd", scale="panel")
plt.show()
```

![快速入门 · Visium 图 2](_static/quick-figure-2.png)
