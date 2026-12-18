# CosMx：肺癌组织跨视野映射

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
```

## 下载数据

NanoString CosMx 的 Lung5 第 2 次重复提供福尔马林固定、石蜡包埋的非小细胞肺癌组织单细胞 RNA 计数、荧光图和分割掩膜。

**数据来源与引用**　[Squidpy 收录的 NanoString Lung5 数据说明](https://squidpy.scverse.org/en/stable/notebooks/tutorials/tutorial_nanostring.html) · [He 等，Nature Biotechnology，2022](https://doi.org/10.1038/s41587-022-01483-z)

从同一样本读取表达及影像。下载计数表前 25 MB 获取前两个视野，并用完整元数据核对细胞 ID。

```python
files = smk.datasets.cosmx_lung()
```

## 读取与预处理

```python
df, metadata, image, mask = smk.io.read_cosmx_fields(
    files.counts, files.metadata, files.image, files.mask, fovs=(1, 2), partial=True
)
```

```python
markers = ["EPCAM", "CD74"]
st, ref, q, r, qids = smk.pp.prepare_cosmx(
    df, metadata, query_fov=1, reference_fov=2, heldout=markers
)
print(st.shape, ref.shape)
```

```text
(2302, 958) (3664, 958)
```

## 查看组织

```python
smk.pl.tissue(image, titles=["Lung5 / FOV 1"])
plt.show()
```

![CosMx：肺癌组织跨视野映射 图 1](_static/cosmx-figure-1.png)

## 运行映射

**将参考细胞映射到空间位置**

```python
result = smk.Mapping(ref, st).prepare().solve(method="cosine")
```

## 转移特征

**按参考细胞 ID 转移特征**

```python
pred = result.transfer_frame(r, features=markers)
```

```python
print(st.shape, ref.shape)
```

```text
(2302, 958) (3664, 958)
```

## 结果可视化

```python
# qids 将第一个视野的细胞关联到掩膜中的原始标签。
smk.pl.spatial_compare(q, pred, markers, image=image, mask=mask, mask_ids=qids,
                       cmap="autumn", percentile=100, labels=("Measured", "Transferred"))
plt.show()
```

![CosMx：肺癌组织跨视野映射 图 2](_static/cosmx-figure-2.png)
