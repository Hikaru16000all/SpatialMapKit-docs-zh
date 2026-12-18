# MERFISH：小鼠视觉皮层

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
```

## 下载数据

Allen VISp 的 SpaceTx 数据包含小鼠视觉皮层 MERFISH 单细胞 RNA 计数、细胞坐标和拼接的 DAPI 投影图。

**数据来源与引用**　[Allen VISp SpaceTx release](https://github.com/spacetx-spacejam/data)

从同一样本读取表达和影像数据。

```python
files = smk.datasets.merfish_visp()
```

## 读取与预处理

```python
table, field = smk.io.read_merfish_image(files.counts, files.image, size=(1956, 2150))
```

```python
pixels = smk.pp.register_dapi(
    table[["x_um", "y_um"]].to_numpy(), field, n_fit=1500,
    bounds=[(1.055, 1.145), (1.07, 1.15), (-8, 115), (-4, 130)],
)
```

```python
markers = ["Gad2", "Slc17a7"]
st, ref, q, assay = smk.pp.prepare_merfish(
    table, features=table.columns[2:table.columns.get_loc("area")],
    heldout=markers, n_query=799, seed=50,
)
print(st.shape, ref.shape)
```

```text
(799, 266) (1577, 266)
```

## 查看组织

```python
contrast = (0, np.percentile(field, 99.7))
smk.pl.tissue(field, contrast=contrast, titles=["VISp / DAPI"])
plt.show()
```

![MERFISH：小鼠视觉皮层 图 1](_static/merfish-figure-1.png)

## 运行映射

**将参考细胞映射到空间位置**

```python
result = smk.Mapping(ref, st).prepare().solve(method="cosine")
```

## 转移特征

```python
measured = assay.loc[st.obs_names]
```

**按参考细胞 ID 转移特征**

```python
predicted = result.transfer_frame(assay)
```

## 结果可视化

```python
# 在配准的 DAPI 视野内圈出表达相应基因的细胞。
smk.pl.marker_overlay(measured, predicted, markers, xy=pixels[q], image=field,
                      contrast=contrast, colors=["#ffba39", "#33eabb"], title="VISp / DAPI")
plt.show()
```

![MERFISH：小鼠视觉皮层 图 2](_static/merfish-figure-2.png)
