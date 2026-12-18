# 如何选择映射方法

下列 24 种方法中，有 3 种可在新会话中直接通过 `smk.Mapping` 求解。本例在同一 Visium 视野运行这三种方法。其余 21 种的外部调用入口见运行映射部分。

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

![如何选择映射方法 图 1](_static/mapping_methods-figure-1.png)

## 运行映射

列出可处理混合 spot 的交互式方法，其中还包括原 24 种以外的方法。列表仅表示接口支持。完整运行前需安装下文两套可选运行环境。本例参考标签来自 RNA 聚类。

```python
print([m["id"] for m in smk.methods.list(task="spot_capacity") if m["interactive"]])
```

```text
['pearson', 'cosine', 'cytospace', 'tangram_refinement', 'centered_cosine']
```

```python
capacity = smk.pp.estimate_cells_per_spot(query, method="cytospace", features=genes)
```

```python
problem = smk.Mapping(reference, query, task="spot_capacity").prepare(
    features=genes, capacity=capacity,
)
```

### Pearson

按表达谱的线性相关性匹配细胞和 spot。两种技术共享较多信息基因时，适合作为基础方案。

```python
pearson = problem.solve(method="pearson")
print(len(pearson.assignments))
```

```text
570
```

### CytoSPACE

在各 spot 的容量限制下最小化总体分配代价。适用于多细胞 spot 和有类型标签或 RNA 聚类的参考数据。将 `SMK_CYTOSPACE_PYTHON` 指向 [CytoSPACE](https://github.com/digitalcytometry/cytospace) 解释器。本例使用 RNA 聚类标签和默认的 R 比例估计流程。

```python
cytospace = problem.solve(method="cytospace")
print(len(cytospace.assignments))
```

```text
570
```

### Tangram Refinement

利用邻域和细胞类型约束拟合 RNA 空间分布，得到每个细胞的映射权重。适用于有坐标的连续组织和带标签的参考细胞。拟合后再按容量分配。将 `SMK_TANGRAM_REFINEMENT_PYTHON` 指向装有 [refined-tangram 0.1.0](https://github.com/daisybio/Tangram_Refinement_Strategies) 的 Python 解释器。

```python
tangram_refinement = problem.solve(method="tangram_refinement")
print(len(tangram_refinement.assignments))
```

```text
570
```

### 外部调用

以下列出上游软件的入口，本例未运行这些方法。点击方法名查看输入对象和参数。距离取最小值，相似度取最大值，嵌入结果还需要匹配步骤。如需接入 SpatialMapKit，可用 `smk.methods.register` 以新名称注册适配器，返回带 ID 的分配表或行对应 spot、列对应细胞的分数表，分数越大表示越匹配。`tangram` 已登记为文件工作流，与交互式求解器 `tangram_refinement` 分开。

#### 表达谱相似性

**[Euclidean](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html)** · 表达量处于相近尺度时，选择表达向量距离最近的位置。

`cdist(cells, spots, metric="euclidean")`

**[Spearman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)** · 当跨平台的基因排序较稳定时，比较秩相关。大量并列零值会减少可用信息。

`spearmanr(cell, spot).statistic`

#### 共享表示与锚点

**[Harmony](https://github.com/immunogenomics/harmony)** · 当两种技术覆盖相似细胞群时，在联合 PCA 空间校正平台差异，再匹配近邻。

`RunHarmony() → kNN`

**[LIGER](https://github.com/welch-lab/liger)** · 跨平台匹配前，分解共享表达程序和各平台特有的因子。

`runINMF() → quantileNorm() → kNN`

**[Seurat Transfer](https://github.com/satijalab/seurat)** · 通过参考与查询间的锚点转移细胞标签或表达量。

`FindTransferAnchors() → TransferData()`

**[SpaGE](https://github.com/tabdelaal/SpaGE)** · 对齐主方向后利用近邻细胞补充小基因面板未测的表达。

`SpaGE()`

#### 点位组成与区域约束

**[Cell2Spatial](https://github.com/lihuamei/Cell2Spatial)** · 各处细胞密度不均时，估计混合 spot 的细胞数，再按相似性分配细胞。

`runCell2Spatial()`

**[CellMap](https://github.com/liuhong-jia/CellMap)** · 利用稳定基因估计容量，适用于多细胞 spot 的细胞分配。

`CellMap()`

**[CMAP](https://github.com/SuoLab-GZLab/CMAP)** · 组织分区清晰时，先划分空间域，再预测细胞所属区域。

`doHMRF() → PredictDomain()`

**[Polyomino](https://github.com/JiekaiLab/Polyomino)** · 单个 spot 噪声较大时，利用多层区域约束确定细胞位置。

`Polyomino.allocate() → spot_matrix`

#### 最优传输与组织结构

**[Celloc](https://github.com/wwYinYin/Celloc)** · 学习两种技术间的传输权重，用于恢复细胞位置或重建混合 spot。

`paired_align()`

**[CellRefiner](https://github.com/XiangyuKuang/cellrefiner)** · 结合表达和几何关系做初始匹配，再用力学模型推断点内位置。

`spatial_mapping()`

**[novoSpaRc](https://github.com/rajewsky-lab/novosparc)** · 空间标记较少时，使表达距离结构与组织几何结构相符。

`Tissue.reconstruct()`

**[SIMO](https://github.com/ZJUFanLab/SIMO)** · 在空间多组学分析中同时匹配特征和邻域结构，放置单细胞。

`alignment_1() → assign_coord_1()`

**[SpaOTsc](https://github.com/zcang/SpaOTsc)** · 空间图谱只覆盖部分基因时，同时考虑标记基因一致性与空间距离。

`spatial_sc.transport_plan()`

**[SpaTrio](https://github.com/ZJUFanLab/SpaTrio)** · 利用邻域结构和共享 RNA，为配对单细胞组学数据推断空间位置。

`ot_alignment() → assign_coord()`

**[SWOT](https://github.com/GaoLabXDU/SWOT)** · 同时需要点位组成和细胞位置时，利用空间信息对传输过程加权。

`compute_transportplan() → swot_deconvolution() → swot_restruction()`

#### 学习式映射与概率映射

**[COME](https://github.com/cindyway/COME)** · 通过对比学习估计跨技术数据中各细胞对 spot 的贡献。

`pretrain_ae() → MapNet → Coefficient`

**[DEEPsc](https://github.com/fmaseda/DEEPsc)** · 有空间图谱时，训练神经网络学习相似性，用于定位有噪声的细胞。

`TrainDEEPsc → RunMatchingAlgorithms (MATLAB)`

**[STEM](https://github.com/WhirlFirst/STEM)** · 通过迁移学习为单细胞 RNA 表达谱预测各 spot 权重。

`SOmodel → netsc2st`

**[Tangram](https://github.com/broadinstitute/Tangram)** · 优化细胞权重以重建空间 RNA，适用于把其他特征投影到空间。

`tg.pp_adatas() → tg.map_cells_to_space()`

## 转移特征

按 CytoSPACE 分配结果汇总每个 spot 的留出基因计数。

```python
markers = ["VIM", "EPCAM", "KRT5"]
```

**重建留出基因表达**

```python
obs, pred = cytospace.expression_frames(test, reduce="sum", symbols=spots.var["symbol"])
```

## 结果可视化

```python
diameter = scale["spot_diameter_fullres"] * scale["regist_target_img_scalef"]
smk.pl.spatial_compare(obs, pred, markers, xy=xy, diameter=diameter,
                       image=image, bounds=window, cmap="YlOrRd", scale="panel")
plt.show()
```

![如何选择映射方法 图 2](_static/mapping_methods-figure-2.png)
