# 蛋白质转移：肾癌组织

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
```

## 下载数据

来自 10x Genomics 的人肾癌 Xenium 数据，包含单细胞 RNA 和抗体计数、细胞边界及 DAPI 图像（CC BY 4.0）。

**数据来源与引用**　[10x Genomics Xenium human renal carcinoma dataset](https://www.10xgenomics.com/datasets/xenium-protein-ffpe-human-renal-carcinoma)

通过 HTTP 范围请求读取 10x 原始压缩包中的指定文件。用 SMK_RAW 指定缓存位置，两个成像文件共约 740 MB。

```python
files = smk.datasets.xenium_kidney()
```

```python
overview, pixel_size, (height, width) = smk.io.read_ome_overview(files.dapi, level=3)
print(overview.shape, pixel_size)
```

```text
(1708, 3375) 0.2125
```

## 读取与预处理

```python
cells = smk.io.read_xenium_assays(files.counts, files.cells)
query, reference = smk.pp.spatial_split(
    cells, n_query=600, n_reference=2000, gap=100, seed=50
)
markers = ["HLA-DR", "CD45", "CD68"]
assay, truth = reference.obsm["protein"], query.obsm["protein"]
```

```python
Q, R, xy = smk.pp.align_rna(query, reference)
print(Q.shape, R.shape)
display(Q.iloc[:3, :5])
```

```text
(600, 403) (2000, 403)
```

```text
ABCC11  ACE2  ACKR1  ACTA2  ACTG2
jffdliib-1       0     0      0      0      0
jffdmgnc-1       0     3      0      4      4
jffdfgfd-1       0     0      0      0      0
```

## 查看组织

```python
# 肾癌 DAPI 视野以微米为单位，读取图像前先换算成像素。
box = np.array([5830, 2330, 6260, 2760])
px = np.rint(box / pixel_size).astype(int)
crop = smk.pl.read_crop(files.dapi, px)
extent = px[[0, 2, 3, 1]] * pixel_size
smk.pl.tissue(crop, bounds=box, extent=extent, overview=overview,
              overview_extent=(0, width * pixel_size, height * pixel_size, 0),
              titles=("Renal carcinoma / DAPI", "Query field / DAPI"))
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
# 细胞轮廓与图像范围都使用微米坐标。
cells = smk.pl.outlines(pd.read_parquet(files.boundaries), ids=obs.index)
smk.pl.spatial_compare(obs, pred, ["CD45", "CD68", "HLA-DR"], footprints=cells,
                       image=crop, extent=extent, scale_bar=50, unit="antibody count",
                       cmap="fluorescence", percentile=100, alpha=0.72)
plt.show()
```

![蛋白质转移：肾癌组织 图 2](_static/protein-figure-2.png)
