# CosMx：肺癌组织跨视野映射

## 导入软件包

```python
from pathlib import Path
import os

raw = Path(os.environ.get("SMK_RAW", "raw")).resolve()
raw.mkdir(exist_ok=True, parents=True)
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
```

## 下载数据

NanoString CosMx 的 Lung5 第 2 次重复提供福尔马林固定、石蜡包埋的非小细胞肺癌组织单细胞 RNA 计数、荧光图和分割掩膜。

**数据来源与引用**　[Squidpy 收录的 NanoString Lung5 数据说明](https://squidpy.scverse.org/en/stable/notebooks/tutorials/tutorial_nanostring.html) · [He 等，Nature Biotechnology，2022](https://doi.org/10.1038/s41587-022-01483-z)

从同一样本读取表达及影像。下载计数表前 25 MB 获取前两个视野，并用完整元数据核对细胞 ID。

```python
base = "https://nanostring-public-share.s3.us-west-2.amazonaws.com/SMI/Lung5_Rep2/"
files = [
    "CellComposite/CellComposite_F001.jpg",
    "CellLabels/CellLabels_F001.tif",
    "Lung5_Rep2_metadata_file.csv",
    "Lung5_Rep2_exprMat_file.csv",
]


def fetch(name):
    out = raw / name.split("/")[-1]
    if not out.exists():
        opts = ["-r", "0-24999999"] if "exprMat" in name else []
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", *opts, base + name, "-o", str(out)],
            check=True,
        )
    return out


with ThreadPoolExecutor(4) as pool:
    background, labels, meta, counts = list(pool.map(fetch, files))
```

## 读取与预处理

```python
from PIL import Image
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
import spatialmapkit as smk
from anndata import AnnData

image = np.asarray(Image.open(background).convert("RGB"))
mask = tifffile.imread(labels)
assert image.shape[:2] == mask.shape
metadata = pd.read_csv(meta)
a = metadata.loc[metadata.fov.eq(1) & metadata.cell_ID.gt(0)]
x = a.CenterX_local_px.to_numpy()
y = mask.shape[0] - 1 - a.CenterY_local_px.to_numpy()
agreement = (mask[y, x] == a.cell_ID.to_numpy()).mean()
assert agreement > 0.99
print(len(a), agreement)
```

```text
2304 0.9991319444444444
```

```python
import io

prefix = counts.read_bytes()
df = pd.read_csv(io.BytesIO(prefix[: prefix.rfind(b"\n")]))
df = df.loc[df.fov.isin([1, 2]) & df.cell_ID.gt(0)].set_index(
    ["fov", "cell_ID"], verify_integrity=True
)
expected = metadata[metadata.fov.isin([1, 2]) & metadata.cell_ID.gt(0)]
assert set(df.index) == set(zip(expected.fov, expected.cell_ID))
genes = df.columns[
    ~df.columns.str.match(
        "^(NegPrb|Negative|SystemControl|FalseCode|Blank)", case=False
    )
]
markers = ["EPCAM", "CD74"]
train = genes.difference(markers, sort=False)
df = df[df[train].sum(1) > 0]
q, r = df.loc[1].copy(), df.loc[2].copy()
qids = q.index.to_numpy(dtype=int)
q.index = "f1_" + q.index.astype(str)
r.index = "f2_" + r.index.astype(str)
used = train[(q[train].sum(0) > 0) & (r[train].sum(0) > 0)]
st, ref = AnnData(q[used]), AnnData(r[used])
st.obsm["spatial"] = (
    a.set_index("cell_ID").loc[qids, ["CenterX_local_px", "CenterY_local_px"]].values
)
```

## 查看组织

```python
# 这里的 Lung5 第一个视野使用对应的形态图和视野内局部坐标。
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
ax.imshow(image)
ax.set_title("Lung5  /  FOV 1    ·    original morphology composite")
ax.axis("off")

plt.show()
```

![CosMx：肺癌组织跨视野映射 图 1](_static/cosmx-figure-1.png)

## 运行映射

**将参考细胞映射到空间位置**

```python
run = smk.Mapping(ref, st).prepare().solve()
```

## 转移特征

**按参考细胞 ID 转移特征**

```python
pred = run.transfer(r[markers]).to_df()
```

```python
print(st.shape, ref.shape)
```

```text
(2302, 958) (3664, 958)
```

## 结果可视化

```python
# 实测与预测使用同一视野和坐标范围。
fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), layout="constrained")
for j, g in enumerate(markers):
    norm = Normalize(0, np.log1p(max(q[g].max(), pred[g].max())))
    for i, frame in enumerate([q, pred]):
        ax = axes[i, j]
        values = np.zeros(mask.max() + 1)
        values[qids] = np.log1p(frame[g].values)
        color = plt.cm.autumn(norm(values), bytes=True)
        color[:, 3] = np.where(values > 0, 200, 0)
        ax.imshow(image)
        ax.imshow(color[mask], interpolation="nearest")
        ax.set_title(g + ("  /  measured" if i == 0 else "  /  transferred"))
        ax.axis("off")
    fig.colorbar(
        ScalarMappable(norm, cmap="autumn"),
        ax=axes[:, j],
        orientation="horizontal",
        label="log(1 + RNA count)",
        shrink=0.7,
        pad=0.03,
    )
plt.show()
```

![CosMx：肺癌组织跨视野映射 图 2](_static/cosmx-figure-2.png)
