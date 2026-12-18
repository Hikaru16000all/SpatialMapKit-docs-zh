# 每个 spot 的细胞数估计与点内定位

一个 Visium spot 收集到的 RNA 可能来自多个细胞。先数一数捕获圆内有几个细胞核，估计这个 spot 能分配几个参考细胞。再把这些细胞逐一匹配到核上，推断它们在圆内的位置。

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
import tifffile
plt.rcParams["figure.dpi"] = 140
```

## 下载数据

本教程使用 [10x Genomics 成年小鼠脑冠状切片 1](https://www.10xgenomics.com/datasets/adult-mouse-brain-section-1-coronal-stains-dapi-anti-neu-n-1-standard-1-1-0) 的 Visium RNA 计数和配准的 DAPI、NeuN 荧光图像。独立的海马结构区（HPF）单细胞参考数据来自 [Allen 脑细胞图谱](https://alleninstitute.github.io/abc_atlas_access/) WMB-10Xv3（2023 年 6 月版，见 [Yao 等，Nature](https://doi.org/10.1038/s41586-023-06812-z)）。

```python
files = smk.datasets.visium_brain(annotations=False)
```

## 读取与预处理

```python
section = smk.io.read_visium_section(files.counts, files.archive, library=files.library)
train, test = smk.pp.select_rna_panel(section, heldout=files.heldout, n_genes=1200)
left, top, right, bottom = 9800, 4250, 16500, 10350
region = smk.pp.crop_spots(section, (left, top, right, bottom), margin=200)

allen = smk.io.read_hpf(files.reference, train.append(test), cache=files.subset)
symbols = section.var["symbol"]
reference, query = smk.pp.training_pair(allen, region, train, test, symbols=symbols)
genes, held = symbols.loc[train].to_numpy(), symbols.loc[test].to_numpy()
panel = region[:, ~region.var.symbol.isin(files.heldout)].copy()
print(query.shape, reference.shape, len(held))
```

```text
(543, 1295) (30000, 1295) 95
```

## 查看组织

```python
# DAPI 掩膜和 spot 中心须使用同一原图裁剪范围。
dapi = tifffile.memmap(files.image, page=0, mode="r")[top:bottom, left:right]
neun = tifffile.memmap(files.image, page=1, mode="r")[top:bottom, left:right]
scale = query.uns["spatial"][files.library]["scalefactors"]
um_per_px = 55 / scale["spot_diameter_fullres"]
extent = (left, right, bottom, top)


overview = smk.pl.composite(*[tifffile.memmap(files.image, page=i, mode="r")[::16, ::16] for i in (0, 1)])
background = smk.pl.composite(dapi[::4, ::4], neun[::4, ::4])
smk.pl.tissue(background, bounds=(left, top, right, bottom), extent=extent,
              overview=overview, overview_extent=(0, 24240, 24240, 0),
              um_per_unit=um_per_px, scale_bars=(1000, 250),
              titles=("Adult mouse brain / Visium", "Hippocampus / DAPI + NeuN"))
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 1](_static/localization-figure-1.png)

## 分割细胞核

```python
# 该掩膜缓存、像素直径和裁剪范围仅适用于本例海马视野。
segmentation = smk.pp.segment_cells(
    query, method="cellpose_sam", model="cpsam_v2", image=dapi,
    origin=(left, top), scale=1, diameter=25, min_size=65, batch_size=8,
    cache=files.cache / "HPF_cpsam_v2_d25_min65.npz",
)
smk.pl.nuclear_outlines(dapi, segmentation.labels, bounds=(800, 1260, 1480, 1920),
                         um_per_unit=um_per_px, scale_bar=25, title="Cellpose-SAM nuclei")
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 2](_static/localization-figure-2.png)

## 估计每个 spot 的细胞数

区域总数决定一共分配多少细胞，逐点计数决定每个 spot 能容纳几个细胞。后续映射使用核计数，其他方法在同一区域单独演示。

### 核分割

以核质心是否落在捕获圆内为准。圆内有 7 个核质心，就给这个 spot 分配 7 个参考细胞。没有检测到核的 spot 保持空白。

```python
capacity = smk.pp.estimate_cells_per_spot(
    query, method="segmentation", segmentation=segmentation
)
```

```python
print("Nuclei inside spots:", capacity.sum())
print("Spots without nuclei:", int((capacity == 0).sum()))


sid = "CCGGCGCATATTGGAT-1"
centers = pd.DataFrame(query.obsm["spatial"], index=query.obs_names, columns=["x", "y"])
geometry = dict(image=dapi, origin=(left, top), diameter=scale["spot_diameter_fullres"],
                um_per_unit=um_per_px, contrast=(2200, 105000))
smk.pl.nuclear_capacity(centers, capacity, segmentation.centroids, spot=sid,
                        overview=background, scale_bar=10, **geometry)
plt.show()
```

```text
Nuclei inside spots: 4303
Spots without nuclei: 18
```

![每个 spot 的细胞数估计与点内定位 图 3](_static/localization-figure-3.png)

### CytoSPACE

把归一化后取对数的 RNA 表达量求和，再线性换算成细胞数。默认把平均 RNA 含量对应到 5 个细胞，最后向下取整。 空间计数保留除留出基因外的全部基因，方便 CellMap 筛选低方差基因。

```python
estimate = smk.pp.estimate_cells_per_spot
estimates = {"segmentation": capacity}
estimates["cytospace"] = estimate(panel, method="cytospace", mean_cell_numbers=5)
print(estimates["cytospace"].head(3))
```

```text
AAACAGAGCGACTCCT-1    3
AAAGGGATGTAGCAAG-1    7
AAAGTCACTGATGTAA-1    4
Name: capacity, dtype: int64
```

### Cell2Spatial

结合 RNA 总计数和检出的基因数，用综合得分靠前的 spot 作参照，估计每个 spot 有 1 到 10 个细胞。

```python
estimates["cell2spatial"] = estimate(panel, method="cell2spatial")
print(estimates["cell2spatial"].head(3))
```

```text
AAACAGAGCGACTCCT-1     4
AAAGGGATGTAGCAAG-1    10
AAAGTCACTGATGTAA-1     6
Name: capacity, dtype: int64
```

### CellMap

汇总在各 spot 间表达波动小的基因。若某个 spot 的这类计数是平均值的两倍，估计细胞数也约为设定均值的两倍。

```python
estimates["cellmap"] = estimate(panel, method="cellmap", mean_cell_numbers=5)
print(estimates["cellmap"].head(3))
```

```text
AAACAGAGCGACTCCT-1    3
AAAGGGATGTAGCAAG-1    8
AAAGTCACTGATGTAA-1    4
Name: capacity, dtype: int64
```

### SWOT

未检出的基因占比越低，通常估计的细胞越多。这个比例受基因面板影响，固定随机种子可复现两端的随机取值。

```python
estimates["swot"] = estimate(panel, method="swot", seed=42)
print(estimates["swot"].head(3))
```

```text
AAACAGAGCGACTCCT-1    4
AAAGGGATGTAGCAAG-1    5
AAAGTCACTGATGTAA-1    3
Name: capacity, dtype: int64
```

### Tangram

按 RNA 总计数占比分配细胞。这里只借用分割得到的区域总数，拥有 2% RNA 的 spot 约分到 2% 的细胞。

```python
N = int(capacity.sum())
estimates["tangram"] = estimate(panel, method="tangram", total=N)
assert estimates["tangram"].sum() == N
print(estimates["tangram"].head(3))
```

```text
AAACAGAGCGACTCCT-1     5
AAAGGGATGTAGCAAG-1    16
AAAGTCACTGATGTAA-1     6
Name: capacity, dtype: int64
```

### SpaOTsc

比较每个 spot 和参考细胞中哪些基因表达高于中位数，汇总相关性得到各 spot 的相对权重。本例由 Cell2Spatial 提供总细胞数。 SpaOTsc 只用共有基因，因此直接传入之前算好的总数。若两者使用相同基因面板，可用 `total_method="cell2spatial"` 现场计算。

```python
estimates["spaotsc"] = estimate(
    query[:, genes],
    method="spaotsc",
    reference=reference,
    total=int(estimates["cell2spatial"].sum()),
)
assert estimates["spaotsc"].sum() == estimates["cell2spatial"].sum()
print(estimates["spaotsc"].head(3))
```

```text
AAACAGAGCGACTCCT-1    6
AAAGGGATGTAGCAAG-1    6
AAAGTCACTGATGTAA-1    6
Name: capacity, dtype: int64
```

### 固定数量与自定义数量

可以为每个 spot 指定同一个整数，也可以传入按 spot ID 索引的计数表。这里将核计数倒序传入，检查按 ID 对齐后的结果。

```python
estimates["fixed"] = estimate(panel, method="fixed", values=5)
estimates["custom"] = estimate(panel, method="custom", values=capacity.iloc[::-1])
assert estimates["custom"].equals(capacity)
table = pd.DataFrame(
    {key: value.to_numpy() for key, value in estimates.items()}, index=panel.obs_names
)
assert all(v.index.equals(panel.obs_names) for v in estimates.values())
print(table.iloc[:4].T.assign(total=table.sum()).to_string())
```

```text
AAACAGAGCGACTCCT-1  AAAGGGATGTAGCAAG-1  AAAGTCACTGATGTAA-1  AAATAACCATACGGGA-1  total
segmentation                   2                  20                   7                   2   4303
cytospace                      3                   7                   4                   4   2454
cell2spatial                   4                  10                   6                   6   3269
cellmap                        3                   8                   4                   4   2722
swot                           4                   5                   3                   5   1605
tangram                        5                  16                   6                   7   4303
spaotsc                        6                   6                   6                   6   3269
fixed                          5                   5                   5                   5   2715
custom                         2                  20                   7                   2   4303
```

## 运行映射

**将参考细胞映射到空间位置**

```python
result = (
    smk.Mapping(reference, query, task="spot_capacity")
    .prepare(features=genes, capacity=capacity)
    .solve(method="centered_cosine", seed=50)
)
```

```python
print(f"{len(result.assignments):,} cells assigned to {(capacity > 0).sum()} spots")
```

```text
4,303 cells assigned to 525 spots
```

## 推断细胞在 spot 内的位置

映射可以告诉我们哪些细胞属于同一个 spot。要把这些细胞分别对应到图中的细胞核，还需要额外线索。以下三种实验性方法都固定原来的 spot 归属，每个核最多分配一次。未匹配的细胞保留空坐标。

### 坐标代表什么？

原项目有八种坐标策略。五种从已分配的 spot 出发，三种直接预测整张切片上的位置。另有一项实验对空间坐标做加权平均。九种调用都无需提供分割核，完整示例见《连续细胞坐标》。

#### 从已分配的 spot 出发

| 策略 | 如何确定位置 | 使用时要注意什么 |
| --- | --- | --- |
| [CMAP](https://github.com/SuoLab-GZLab/CMAP) | 根据表达相似性构造弹簧力，合成各方向的作用力。 | 邻近表达提供方向，目标位置未必有核。 |
| [CellRefiner](https://github.com/XiangyuKuang/cellrefiner) | 把细胞看作粒子，合成吸引力、排斥力和指向所属 spot 的约束力。 | 相对排列合理时，整体方向仍可能有误。 |
| [SWOT](https://github.com/GaoLabXDU/SWOT) | 随机采样方向和半径，让位置均匀覆盖圆形区域。 | 可生成一种可能的布局，无法据此认定具体核的身份。 |
| [SpaTrio](https://github.com/ZJUFanLab/SpaTrio) | 用细胞与邻近位置表达谱的相关性对坐标加权。 | 加权位置可能落在两个核之间。 |
| 密度梯度 | 根据周围 spot 的细胞数，把中心向密度较高的一侧移动。 | 可用于组织边界。同一 spot 内的细胞共享一个偏移量，无法彼此区分。 |

#### 在整张切片上预测位置

- **[CeLEry](https://github.com/QihuangZhang/CeLEry)** 从空间 RNA 学习坐标。原来的直接预测不使用 spot 归属。另一个实验比较了保留原预测、截断到 spot 边界，以及用双曲正切或指数权重向中心回拉四种处理。
- **[CellTrek](https://github.com/navinlabcode/CellTrek)** 将参考细胞和空间数据联合嵌入。项目在共享空间中用随机森林预测坐标。
- **[scSpace](https://github.com/ZJUFanLab/scSpace)** 通过迁移成分分析对齐两种数据，再用实测位置训练神经网络。
- **[STEM](https://github.com/WhirlFirst/STEM) 坐标加权**是单独的实验。把每个细胞对各 spot 的分数归一化后加权坐标。例如两个位置等权时，结果是两者的中点。只保留最终分配的 spot 无法还原这一步。

#### 匹配到分割核

例如，`native.solve(method="cellrefiner")` 返回细胞与 spot 的配对，另行调用 `result.refine_coordinates(method="cellrefiner")` 即可运行粒子模型。只有二值配对时，可结合核面积和 RNA 总量使用 `area_rank`。另外两种方法还需要候选分数。下面用同一批分配和分割核分别演示三种调用。

### 邻域方向

如果一个细胞与东侧邻近 spot 的表达也很相似，就优先匹配偏东的核。需要保留候选分数并指定含义，本例分数越高表示越相似。

```python
direction = result.refine_coordinates(segmentation, method="neighborhood")
```

```python
print(direction.location_status.value_counts().to_string())
```

```text
location_status
inferred     4302
ambiguous       1
```

### 面积排序

在每个 spot 内把 RNA 总量较高的细胞优先配给面积较大的核。这个假设无需邻域分数，但 RNA 总量与核面积未必同步变化。

```python
by_area = result.refine_coordinates(segmentation, method="area_rank")
```

```python
print(by_area.location_status.value_counts().to_string())
```

```text
location_status
inferred           4194
ambiguous            66
low_information      43
```

### 邻域方向与面积排序

同时考虑核与推断目标位置的距离，以及 RNA 总量和核面积的排名差。下图使用这种联合匹配的结果。

```python
refined = result.refine_coordinates(segmentation, method="neighborhood_area")
```

```python
print(refined.location_status.value_counts())
```

```text
location_status
inferred    4303
Name: count, dtype: int64
```

### 对照同一 spot 的定位结果

在三幅图中追踪同一个编号。DAPI 图像和核质心保持不变。同一个核上的编号发生变化，表示不同方法把它配给了不同的参考细胞。编号代表推断的配对，真实细胞身份未知。

```python
runs = {"Neighborhood": direction, "Area rank": by_area, "Joint": refined}
smk.pl.compare_localizations(centers, runs, spot=sid, scale_bar=10, **geometry)
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 4](_static/localization-figure-4.png)

### 从 spot 中心到推断的细胞核位置

```python
# 在海马视野内选取四个相邻 spot。
selected = centers[centers.x.between(10700, 11100) & centers.y.between(5500, 6190)].sort_values("y")
smk.pl.within_spot(selected, refined, bounds=(10570, 5460, 11180, 6270),
                   colors=["#52e6ff", "#ffb451", "#f484ce", "#9bea7a"], scale_bar=25, **geometry)
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 5](_static/localization-figure-5.png)
