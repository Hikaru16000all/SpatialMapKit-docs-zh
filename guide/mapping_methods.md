# 如何选择映射方法

先按分配需求选择任务。本例中，三种方法共用一套 spot 容量，另外 21 种通过独立运行器按各自规则分配。两条流程使用相同的 P26 训练基因。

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

### 指定每个 spot 的容量

如果要指定每个 spot 分配多少个细胞，请选择 `spot_capacity`。本例用训练 RNA 估计一次容量，参考标签来自 RNA 聚类。目录列出接口支持的方法，也包括本篇之外的其他方法。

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

### 按各方法自己的规则分配

选择 `native` 通过独立运行器调用外部算法，无需提供容量。输入只包含训练基因计数、参考标签和空间坐标。同一参考细胞可能分配到多个 spot，也可能有 spot 未获得细胞。

安装私有 H5AD 运行器套件（验证版本为 0.5.91）及所选方法的依赖。将 `SMK_NATIVE_RUNNERS` 指向包含 `run_<method>.py` 的目录，将 `SMK_NATIVE_PYTHON` 指向运行器的 Python 解释器。可按方法单独设置，例如 `SMK_TANGRAM_PYTHON`。Harmony、LIGER、Seurat Transfer、CellMap、Cell2Spatial 和 CMAP 需要相应 R 包。DEEPsc 需要 MATLAB。可通过 `rscript=` 或 `matlab=` 指定不在 PATH 中的可执行文件。

运行器导出的配对可以来自原生分配，也可以由分数离散化得到。用 `mapped.provenance["strategy"]` 和 `mapped.provenance["primary_export"]` 查看分配策略和主输出。每个细胞与 spot 的配对只计一次。示例依次打印分配记录数和有细胞的 spot 数。

下面以 Tangram 为例。每个方法条目都给出了可替换的调用。

本 Notebook 运行 Pearson、CytoSPACE、Tangram Refinement 和 Tangram。全部 21 种 native 调用另在该视野逐一验证。Windows 下 CellMap 使用串行 R 调度。SIMO 和 SpaTrio 在 Scanpy 1.10.3 下使用新版随机位接口。DEEPsc 使用 `software/DEEPsc` 或 `SMK_DEEPSC_SOURCE` 指定的 MATLAB 源码。

```python
native = smk.Mapping(reference, query, task="native").prepare(features=genes)
print([m["id"] for m in smk.methods.list(task="native")])
```

```text
['tangram', 'euclidean', 'spearman', 'spage', 'celloc', 'cellrefiner', 'come', 'novosparc', 'polyomino', 'simo', 'spaotsc', 'spatrio', 'stem', 'swot', 'harmony', 'liger', 'seurattransfer', 'cellmap', 'cell2spatial', 'cmap', 'deepsc']
```

```python
mapped = native.solve(method="tangram")
print(len(mapped.assignments), mapped.assignments.spatial_id.nunique())
```

```text
570 127
```

#### 表达谱相似性

**[Euclidean](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html)** · 表达量处于相近尺度时，选择表达向量距离最近的位置。

`native.solve(method="euclidean")`

**[Spearman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)** · 当跨平台的基因排序较稳定时，比较秩相关。大量并列零值会减少可用信息。

`native.solve(method="spearman")`

#### 共享表示与锚点

**[Harmony](https://github.com/immunogenomics/harmony)** · 当两种技术覆盖相似细胞群时，在联合 PCA 空间校正平台差异，再匹配近邻。

`native.solve(method="harmony")`

**[LIGER](https://github.com/welch-lab/liger)** · 跨平台匹配前，分解共享表达程序和各平台特有的因子。

`native.solve(method="liger")`

**[Seurat Transfer](https://github.com/satijalab/seurat)** · 通过参考与查询间的锚点转移细胞标签或表达量。

`native.solve(method="seurattransfer")`

**[SpaGE](https://github.com/tabdelaal/SpaGE)** · 对齐主方向后利用近邻细胞补充小基因面板未测的表达。

`native.solve(method="spage")`

#### 点位组成与区域约束

**[Cell2Spatial](https://github.com/lihuamei/Cell2Spatial)** · 各处细胞密度不均时，估计混合 spot 的细胞数，再按相似性分配细胞。

`native.solve(method="cell2spatial")`

**[CellMap](https://github.com/liuhong-jia/CellMap)** · 利用稳定基因估计容量，适用于多细胞 spot 的细胞分配。

`native.solve(method="cellmap")`

**[CMAP](https://github.com/SuoLab-GZLab/CMAP)** · 组织分区清晰时，先划分空间域，再预测细胞所属区域。

`native.solve(method="cmap")`

**[Polyomino](https://github.com/JiekaiLab/Polyomino)** · 单个 spot 噪声较大时，利用多层区域约束确定细胞位置。

`native.solve(method="polyomino")`

#### 最优传输与组织结构

**[Celloc](https://github.com/wwYinYin/Celloc)** · 学习两种技术间的传输权重，用于恢复细胞位置或重建混合 spot。

`native.solve(method="celloc")`

**[CellRefiner](https://github.com/XiangyuKuang/cellrefiner)** · 结合表达和几何关系做初始匹配，再用力学模型推断点内位置。

`native.solve(method="cellrefiner")`

**[novoSpaRc](https://github.com/rajewsky-lab/novosparc)** · 空间标记较少时，使表达距离结构与组织几何结构相符。

`native.solve(method="novosparc")`

**[SIMO](https://github.com/ZJUFanLab/SIMO)** · 在空间多组学分析中同时匹配特征和邻域结构，放置单细胞。

`native.solve(method="simo")`

**[SpaOTsc](https://github.com/zcang/SpaOTsc)** · 空间图谱只覆盖部分基因时，同时考虑标记基因一致性与空间距离。

`native.solve(method="spaotsc")`

**[SpaTrio](https://github.com/ZJUFanLab/SpaTrio)** · 利用邻域结构和共享 RNA，为配对单细胞组学数据推断空间位置。

`native.solve(method="spatrio")`

**[SWOT](https://github.com/GaoLabXDU/SWOT)** · 同时需要点位组成和细胞位置时，利用空间信息对传输过程加权。

`native.solve(method="swot")`

#### 学习式映射与概率映射

**[COME](https://github.com/cindyway/COME)** · 通过对比学习估计跨技术数据中各细胞对 spot 的贡献。

`native.solve(method="come")`

在本例 P26 视野中，COME 将全部 1,250 个细胞分配到同一个 spot。扩大视野后，742 个 spot 中只有 2 个获得细胞。这两次分配不适合用于空间重建。

**[DEEPsc](https://github.com/fmaseda/DEEPsc)** · 有空间图谱时，训练神经网络学习相似性，用于定位有噪声的细胞。

`native.solve(method="deepsc")`

**[STEM](https://github.com/WhirlFirst/STEM)** · 通过迁移学习为单细胞 RNA 表达谱预测各 spot 权重。

`native.solve(method="stem")`

**[Tangram](https://github.com/broadinstitute/Tangram)** · 优化细胞权重以重建空间 RNA，适用于把其他特征投影到空间。

`native.solve(method="tangram")`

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
