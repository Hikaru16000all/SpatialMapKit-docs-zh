# 连续细胞坐标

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
window = (1840, 1490, 2130, 1780)

reference, query, genes, test = smk.pp.prepare_spots(
    spots, cells, xy, bounds=window, heldout=files.heldout,
    n_reference=1250, n_genes=1200, min_reference=300, min_spot=100, seed=50,
)
reference.obs["cell_type"] = smk.pp.cluster_reference(reference, genes, n_clusters=8)
print(query.shape, reference.shape)
```

```text
(127, 37062) (1250, 5101)
```

## 查看组织

```python
# 这些边界使用 P26 配准图像的像素坐标。
image = np.asarray(Image.open(gzip.open(files.image)).convert("RGB"))
smk.pl.tissue(image, bounds=window, context=(850, 780, 3850, 3900),
              titles=("P26 / Breast tissue", "Visium / Selected field"))
plt.show()
```

![连续细胞坐标 图 1](_static/coordinates-figure-1.png)

## 运行映射

保留 Tangram Refinement 的细胞分配与位置概率。所有方法都只使用训练基因。

```python
capacity = smk.pp.estimate_cells_per_spot(query, method="cytospace", features=genes)
```

```python
problem = smk.Mapping(reference, query, task="spot_capacity").prepare(
    features=genes, capacity=capacity,
)
```

```python
result = problem.solve(method="tangram_refinement", seed=42)
print(len(result.assignments), result.assignments.spatial_id.nunique())
```

```text
570 127
```

## 推断连续坐标

本例需要私有坐标运行环境。将 `SMK_COORDINATE_ROOT` 指向含 `methods` 和 `software` 的根目录，`SMK_NATIVE_PYTHON` 指向运行器解释器，`SMK_TANGRAM_REFINEMENT_PYTHON` 指向 refined-tangram 解释器。CMAP 和 CellTrek 使用 Rscript。可用 `SMK_CELERY_PYTHON` 等变量单独设置方法环境。

半径仅用来标记超出原 Visium 捕获圆的位置。坐标保留配准图像像素单位，不做核匹配。

```python
diameter = scale["spot_diameter_fullres"] * scale["regist_target_img_scalef"]
locate = result.refine_coordinates
options = dict(seed=50, radius=diameter / 2)
runs = {}
```

### 默认 spot 中心与实验性 MSR

默认返回每个细胞所属 spot 的中心。MSR 利用映射分数和邻近 spot 的 RNA 表达估计偏移，保持原有归属。捕获区域直径与坐标须使用相同单位。核分割可选。若提供配准核位置，`constraint="soft"` 让坐标靠近候选核，`constraint="hard"` 在核数量允许时进行一对一匹配。

MSR 适合探索 spot 内可能的细胞排布。在三个 Xenium 数据集构建的模拟 spot 中，连续 MSR 的平均定位误差未低于 spot 中心，核匹配命中率接近随机水平。推断位置无法证实真实细胞身份或细胞间接触。

```python
assigned = locate()
msr = locate(method="msr", spot_diameter=diameter)
assert assigned[["reference_id", "spatial_id"]].equals(msr[["reference_id", "spatial_id"]])
print(msr.location_status.value_counts().to_dict())
```

```text
{'inferred': 553, 'low_information': 17}
```

```python
centers = pd.DataFrame(query.obsm["spatial"], index=query.obs_names, columns=["x", "y"])
highlight = ["CTGACGTCCTGGTTGG-1", "AAGTCGTTAATGCAGG-1", "CGAGTCGCACGCAGTA-1"]
smk.pl.coordinate_maps(
    centers, {"Assigned centers": assigned, "MSR (inferred)": msr}, image=image, bounds=(1790, 1440, 2180, 1830),
    highlight=highlight, diameter=diameter, um_per_unit=55 / diameter, scale_bar=100,
)
plt.show()
```

![连续细胞坐标 图 2](_static/coordinates-figure-2.png)

### 从 spot 出发

CMAP 和 CellRefiner 利用受力推断位置，SWOT 在圆内采样，SpaTrio 使用表达相关性，密度梯度将同一 spot 的细胞整体平移。

```python
runs["CMAP"] = locate(method="cmap", **options)
runs["CellRefiner"] = locate(method="cellrefiner", **options)
runs["SWOT"] = locate(method="swot", **options)
runs["SpaTrio"] = locate(method="spatrio", **options)
runs["Density gradient"] = locate(method="density", **options)
```

### 加权坐标

沿用历史实验的 STEM 加权方式，用保留的 Tangram Refinement 概率计算 spot 坐标的加权平均。这里没有训练 STEM 模型。

```python
runs["STEM weighting"] = locate(method="stem", **options)
```

### 全视野预测

这些模型在所选视野中从空间 RNA 学习位置，预测坐标可能远离原 spot。

```python
runs["CeLEry"] = locate(method="celery", **options)
runs["CellTrek"] = locate(method="celltrek", **options)
runs["scSpace"] = locate(method="scspace", **options)
```

## 对照同一视野

每幅图用相同颜色追踪来自三个 spot 的细胞。多个细胞重合时可能只显示一个点。这张切片没有独立验证的细胞身份真值。

```python
smk.pl.coordinate_maps(
    centers, runs, image=image, bounds=(1790, 1440, 2180, 1830),
    highlight=highlight, diameter=diameter, um_per_unit=55 / diameter, scale_bar=100,
)
plt.show()
```

![连续细胞坐标 图 3](_static/coordinates-figure-3.png)
