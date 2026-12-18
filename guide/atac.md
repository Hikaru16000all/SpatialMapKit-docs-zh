# ATAC 转移：黑色素瘤基因活性

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
```

## 下载数据

eSpatial 的 Slide-tags 数据提供人黑色素瘤配对的细胞核 RNA 计数、ATAC 峰计数及空间坐标。基因注释来自 UCSC RefSeq（hg38）。

**数据来源与引用**　[eSpatial Slide-tags collection](https://github.com/xmuhuanglab/eSpatial/tree/2b481448c5ad733387baa36d0fbc5ebc3fb24a91/Data) · [UCSC hg38 RefSeq](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz) · [Russell 等，Nature，2024](https://doi.org/10.1038/s41586-023-06837-4)

下载 eSpatial Slide-tags 数据与 UCSC hg38 RefSeq 注释。

```python
files = smk.datasets.slide_tags()
```

## 读取与预处理

```python
data = smk.io.read_slide_tags(files.rna, files.peaks, files.coords)
all_xy = pd.DataFrame(data.obsm["spatial"], index=data.obs_names)
print(data.shape, data.obsm["peaks"].shape)
```

```text
(1992, 36601) (1992, 53401)
```

```python
markers = ["AHCYL2", "POLR2F", "MAML3"]
activity = smk.pp.gene_activity_from_refseq(data, files.annotation, markers, upstream=2000)
query, reference = smk.pp.split_paired_rna(data, activity, n_genes=1200, seed=50)
assay, truth = activity.loc[reference.obs_names], activity.loc[query.obs_names]
```

```python
Q, R, xy = smk.pp.align_rna(query, reference)
print(Q.shape, R.shape)
display(Q.iloc[:3, :5])
```

```text
(664, 1200) (1328, 1200)
```

```text
MALAT1  B2M  HLA-B  CD63  NEAT1
AATCCCTGTCGCAAAC-1     540  276    105   158    165
CTATTCAGTGCTAGCG-1     128   24      8     1      7
GGGCATGAGTGAACCT-1      49   14      4     2      2
```

## 查看组织

```python
# Slide-tags 提供细胞核坐标。这里用全部核标示取样范围。
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(*all_xy.values.T, s=5, color="#b4bcc8", label="All nuclei")
ax.scatter(*xy.values.T, s=6, color="#007778", label="Query")
ax.set_aspect("equal")
ax.legend()
plt.show()
```

![ATAC 转移：黑色素瘤基因活性 图 1](_static/atac-figure-1.png)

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
AATCCCTGTCGCAAAC-1  TGATGAACAATTTGGT-1
CTATTCAGTGCTAGCG-1  CTGTTCATCAACAAGG-1
GGGCATGAGTGAACCT-1  CCACTTGGTGTCACGG-1
CCTGAATAGCTATTGA-1  TCCTGTTCATAATTGC-1
TGCGGTTCAGAAATGC-1  TTGTTGTTCCGCACAA-1
```

## 转移特征

**按参考细胞 ID 转移特征**

```python
pred = result.transfer(assay.loc[R.index], reduce="mean").to_df().loc[Q.index, markers]
```

```python
np.testing.assert_allclose(pred, assay.loc[m.reference_id, markers], atol=1e-6)
obs = truth.loc[Q.index, markers]
```

## 结果可视化

```python
# Slide-tags 坐标使用原始纵轴方向。
smk.pl.spatial_compare(obs, pred, markers, xy=xy, invert_y=False,
                       unit="gene activity", labels=("Measured", "Transferred"))
plt.show()
```

![ATAC 转移：黑色素瘤基因活性 图 2](_static/atac-figure-2.png)
