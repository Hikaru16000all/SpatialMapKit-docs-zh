# MERFISH：小鼠视觉皮层

## 导入软件包

```python
from pathlib import Path
import os, subprocess

raw = Path(os.environ.get("SMK_RAW", "raw")).resolve()
raw.mkdir(exist_ok=True, parents=True)


def download(filename, url, size=None):
    path = raw / filename
    if not path.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(path)], check=True
        )
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected file size for {filename}")
    return path


import numpy as np
import pandas as pd
import tifffile
from PIL import Image
import spatialmapkit as smk
from anndata import AnnData
from scipy.ndimage import map_coordinates
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt
```

## 下载数据

Allen VISp 的 SpaceTx 数据包含小鼠视觉皮层 MERFISH 单细胞 RNA 计数、细胞坐标和拼接的 DAPI 投影图。

**数据来源与引用**　[Allen VISp SpaceTx release](https://github.com/spacetx-spacejam/data)

从同一样本读取表达和影像数据。

```python
base = "https://s3.amazonaws.com/starfish.data.spacetx/spacejam2/MERFISH_Allen_VISp/"
file = download("fixed_1001844875.csv", base + "fixed_1001844875.csv", 1536640)
photo = download("DAPI_Overview.tif", base + "DAPI_Overview.tif", 841150632)
```

## 读取与预处理

```python
table = pd.read_csv(file)
xy = table[["x_um", "y_um"]].to_numpy()
tissue = Image.fromarray(tifffile.imread(photo)).resize(
    (1956, 2150), Image.Resampling.BOX
)
field = np.array(tissue)
assert len(table) == 2399
```

```python
fit = np.random.default_rng(7).choice(len(xy), 1500, replace=False)
test = np.setdiff1d(np.arange(len(xy)), fit)
u = xy - xy.min(0)


def project(v):
    sx, sy, dx, dy = v
    return u / [sx, sy] + [dx, dy]


def brightness(v, ids):
    return map_coordinates(field, project(v)[ids, ::-1].T, order=1).mean()


v = differential_evolution(
    lambda v: -brightness(v, fit),
    [(1.055, 1.145), (1.07, 1.15), (-8, 115), (-4, 130)],
    seed=42,
    popsize=12,
    maxiter=100,
).x
controls = [brightness(v + [0, 0, d, 0], test) for d in [-20, 20]]
print(v, brightness(v, test), controls)
assert brightness(v, test) > 1.5 * max(controls)
pixels = project(v)
```

```text
[1.07839569 1.07868533 7.36163481 7.87802944] 8698.362625139043 [np.float64(3326.436040044494), np.float64(3151.845383759733)]
```

```python
panel = table.columns[2 : table.columns.get_loc("area")]
markers = ["Gad2", "Slc17a7"]
train = panel.difference(markers, sort=False)
counts = table[train].copy()
counts.index = "cell_" + table.index.astype(str)
eligible = np.flatnonzero(counts.sum(1).values > 0)
print("Excluded for zero training counts:", len(table) - len(eligible))
ids = np.random.default_rng(50).permutation(eligible)
q, r = ids[:799], ids[799:]
st, ref = AnnData(counts.iloc[q]), AnnData(counts.iloc[r])
st.obsm["spatial"] = xy[q]
```

```text
Excluded for zero training counts: 23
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
run = smk.Mapping(ref, st).prepare().solve()
```

## 转移特征

```python
assay = table[markers].set_axis(counts.index)
measured = assay.loc[st.obs_names]
```

**按参考细胞 ID 转移特征**

```python
predicted = run.transfer(assay.loc[ref.obs_names]).to_df()
```

## 结果可视化

```python
# 在配准的 DAPI 视野内圈出表达相应基因的细胞。
smk.pl.marker_overlay(measured, predicted, markers, xy=pixels[q], image=field,
                      contrast=contrast, colors=["#ffba39", "#33eabb"], title="VISp / DAPI")
plt.show()
```

![MERFISH：小鼠视觉皮层 图 2](_static/merfish-figure-2.png)
