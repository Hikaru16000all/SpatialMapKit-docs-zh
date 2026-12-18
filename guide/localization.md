# 每个 spot 的细胞数估计与点内定位

一个 Visium spot 收集到的 RNA 可能来自多个细胞。先数一数捕获圆内有几个细胞核，估计这个 spot 能分配几个参考细胞。再把这些细胞逐一匹配到核上，推断它们在圆内的位置。

## 导入软件包

```python
from pathlib import Path
import os, subprocess, tarfile, json
import anndata as ad
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tifffile
import spatialmapkit as smk

plt.rcParams["figure.dpi"] = 140
print("SpatialMapKit", smk.__version__)
```

```text
SpatialMapKit 0.3.1.dev0
```

## 下载数据

本教程使用 [10x Genomics 成年小鼠脑冠状切片 1](https://www.10xgenomics.com/datasets/adult-mouse-brain-section-1-coronal-stains-dapi-anti-neu-n-1-standard-1-1-0) 的 Visium RNA 计数和配准的 DAPI、NeuN 荧光图像。独立的海马结构区（HPF）单细胞参考数据来自 [Allen 脑细胞图谱](https://alleninstitute.github.io/abc_atlas_access/) WMB-10Xv3（2023 年 6 月版，见 [Yao 等，Nature](https://doi.org/10.1038/s41586-023-06812-z)）。

```python
cache = Path(os.getenv("SMK_RAW", "raw")).resolve()
cache.mkdir(exist_ok=True, parents=True)


def fetch(name, url, size):
    path = cache / name
    if not path.exists():
        part = cache / (name + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "-C", "-", url, "-o", str(part)],
            check=True,
        )
        if part.stat().st_size != size:
            raise ValueError(f"Incomplete download: {name}")
        part.rename(path)
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected file size: {name}")
    return path


name = "V1_Adult_Mouse_Brain_Coronal_Section_1"
url = "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Adult_Mouse_Brain_Coronal_Section_1/V1_Adult_Mouse_Brain_Coronal_Section_1_"
counts = fetch(
    "m_filtered_feature_bc_matrix.h5", url + "filtered_feature_bc_matrix.h5", 17538804
)
archive = fetch(name + ".tar.gz", url + "spatial.tar.gz", 6373705)
tiff = fetch("m_image.tif", url + "image.tif", 3527172284)
hpf_url = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/expression_matrices/WMB-10Xv3/20230630/WMB-10Xv3-HPF-raw.h5ad"
subset = cache / "WMB_HPF_30000_seed50.npz"
if not subset.exists():
    sc = fetch("WMB-10Xv3-HPF-raw.h5ad", hpf_url, 7409633208)
```

## 读取与预处理

```python
held = "Prox1 Calb1 Calb2 Pcp4 Wfs1 Rgs14 Grik4 C1ql2 C1ql3 Dsp Tdo2 Neurod1 Neurod2 Camk2a Slc17a7 Slc17a6 Snap25 Syt1 Rbfox3 Gad1 Gad2 Pvalb Sst Vip Reln Cck Npy Mbp Plp1 Mog Cnp Mag Mobp Mal Opalin Cldn11 Gfap Aqp4 Aldoc Slc1a2 Slc1a3 S100b Apoe Clu Cx3cr1 C1qa Tyrobp Pecam1 Cldn5 Rgs5 Kcnc1 Nrgn Hpca Nrn1 Gria2 Grin1 Rtn1 Tubb3 Map2 Dlg4 Dcx Rorb Tbr1 Bcl11b Satb2 Foxp2 Fibcd1 Cux2 Fezf2 Rprm Tle4 Ctgf Cplx1 Ttr Enpp2 Crym Nefm Nefl Mapt Dpysl2 Thy1 Stmn2 Rgs4 Atp1a3 Itpka Ddn Ppp3ca Ywhag Basp1 Calm1 Nptxr Nptx1 Scg2 Chgb Sparc Pdgfra".split()
with h5py.File(counts) as f:
    g = f["matrix"]
    symbols = g["features/name"].asstr()[:]
    ids = g["features/id"].asstr()[:]
    spots = g["barcodes"].asstr()[:]
    totals = np.bincount(g["indices"][:], weights=g["data"][:], minlength=len(ids))
unique, freq = np.unique(symbols, return_counts=True)
exclude = set(unique[freq > 1])
test = [i for i, s in enumerate(symbols) if s in held and s not in exclude]
train = [
    i
    for i in np.argsort(-totals, kind="stable")
    if symbols[i] not in held
    and symbols[i] not in exclude
    and not symbols[i].startswith(("mt-", "Rpl", "Rps", "Gm"))
][:1200]
cols = train + test
features = ids[cols]
genes = symbols[train]
held = symbols[test]
assert not set(held).intersection(genes)
with h5py.File(counts) as f:
    g = f["matrix"]
    X = sp.csr_matrix(
        (g["data"][:], g["indices"][:], g["indptr"][:]), shape=(len(spots), len(ids))
    )
    query = ad.AnnData(
        X[:, cols].astype("float32"),
        obs=pd.DataFrame(index=spots),
        var=pd.DataFrame(index=symbols[cols]),
    )
with tarfile.open(archive) as t:
    scale = json.load(t.extractfile("spatial/scalefactors_json.json"))
    loc = pd.read_csv(
        t.extractfile("spatial/tissue_positions_list.csv"), header=None, index_col=0
    )
left, top, right, bottom = 9800, 4250, 16500, 10350
all_barcodes = pd.Index(spots)
region = loc.loc[query.obs_names]
inside = (
    region[5].between(left + 200, right - 200)
    & region[4].between(top + 200, bottom - 200)
    & region[1].eq(1)
)
query = query[inside.to_numpy()].copy()
query.obsm["spatial"] = loc.loc[query.obs_names, [5, 4]].to_numpy(dtype=float)
query.obs[["array_row", "array_col"]] = loc.loc[query.obs_names, [2, 3]].to_numpy()
query.uns["spatial"] = {name: {"scalefactors": scale}}


def read_hpf(path, features):
    with h5py.File(path) as f:
        x = f["X"]
        assert x.attrs["encoding-type"] == "csr_matrix"
        gene_ids = f["var/gene_identifier"].asstr()[:]
        lookup = {g: i for i, g in enumerate(gene_ids)}
        ix = np.array([lookup[g] for g in features])
        col = np.full(len(gene_ids), -1)
        col[ix] = np.arange(len(ix))
        labels = f["obs/cell_label"].asstr()[:]
        rows = np.sort(
            np.random.default_rng(50).choice(len(labels), 30000, replace=False)
        )
        ptr = x["indptr"][:]
        out = np.zeros((len(rows), len(ix)), dtype=np.int32)
        for start in range(0, len(labels), 2000):
            stop = min(start + 2000, len(labels))
            a, b = ptr[start], ptr[stop]
            js = col[x["indices"][a:b]]
            vals = x["data"][a:b]
            lo, hi = rows.searchsorted([start, stop])
            for j in range(lo, hi):
                p, q = ptr[rows[j] : rows[j] + 2] - a
                k = js[p:q]
                use = k >= 0
                out[j, k[use]] = vals[p:q][use]
        return labels[rows], out


if not subset.exists():
    labels, expression = read_hpf(sc, features)
    np.savez_compressed(
        subset, features=features, labels=labels.astype(str), X=expression
    )
with np.load(subset) as data:
    assert np.array_equal(features, data["features"])
    labels, expression = data["labels"], data["X"]
    assert expression.shape == (30000, len(features))
reference = ad.AnnData(
    sp.csr_matrix(expression, dtype="float32"),
    obs=pd.DataFrame(index=labels),
    var=pd.DataFrame(index=symbols[cols]),
)
n_input = reference.n_obs
reference = reference[np.asarray(reference[:, genes].X.sum(1)).ravel() > 0].copy()
keep = ~np.isin(symbols, held)
rows = all_barcodes.get_indexer(query.obs_names)
assert (rows >= 0).all()
panel = ad.AnnData(
    X[rows][:, keep].astype(float),
    obs=query.obs.copy(),
    var=pd.DataFrame(index=ids[keep]),
)
Q = query[:, genes].to_df()
R = reference[:, genes].to_df()
assert Q.sum(1).gt(0).all() and R.index.is_unique
print(f"Reference cells with training counts: {len(R):,} / {n_input:,}")
print(f"Spots: {len(Q)}   Training genes: {len(genes):,}   Held-out genes: {len(held)}")
```

```text
Reference cells with training counts: 30,000 / 30,000
Spots: 543   Training genes: 1,200   Held-out genes: 95
```

## 查看组织

```python
# DAPI 掩膜和 spot 中心须使用同一原图裁剪范围。
dapi = tifffile.memmap(tiff, page=0, mode="r")[top:bottom, left:right]
neun = tifffile.memmap(tiff, page=1, mode="r")[top:bottom, left:right]
um_per_px = 55 / scale["spot_diameter_fullres"]
extent = (left, right, bottom, top)


overview = smk.pl.composite(*[tifffile.memmap(tiff, page=i, mode="r")[::16, ::16] for i in (0, 1)])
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
mask = cache / "HPF_cpsam_v2_d25_min65.npz"
if not mask.exists():
    segmentation = smk.pp.segment_cells(
        query,
        method="cellpose_sam",
        image=dapi.copy(),
        scale=1,
        origin=(left, top),
        model="cpsam_v2",
        diameter=25,
        min_size=65,
        batch_size=8,
    )
    np.savez_compressed(mask, labels=segmentation.labels)
else:
    with np.load(mask) as data:
        assert data["labels"].shape == dapi.shape
        segmentation = smk.pp.segment_cells(
            query, method="mask", labels=data["labels"], scale=1, origin=(left, top)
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
centers = loc.loc[query.obs_names, [5, 4]]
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

```python
def center(frame):
    rna = np.log1p(frame.div(frame.sum(1), axis=0) * 10000)
    return (rna - rna.mean()).to_numpy(dtype="float32")


assert R.index.equals(reference.obs_names) and not set(held).intersection(R.columns)
rna = center(R)
st = query[:, genes].copy()
ref = reference[:, genes].copy()
st.X, ref.X = center(Q), rna
```

**注册中心化余弦相似度**

```python
def centered_cosine(problem):
    return smk.methods.correlation_scores(
        problem.spatial.X, problem.reference.X, metric="cosine"
    )
```

```python
if "centered_cosine" not in {m["id"] for m in smk.methods.list()}:
    smk.methods.register(
        "centered_cosine", adapter=centered_cosine, version="1", tasks=["spot_capacity"]
    )
```

**将参考细胞映射到空间位置**

```python
result = (
    smk.Mapping(ref, st, task="spot_capacity")
    .prepare(
        features=genes,
        capacity=capacity,
        capacity_source="image_estimate",
        transform=None,
    )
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

细胞所属的 spot 保持不变，在圆内将细胞与核一一匹配。三种实验性方法使用不同的线索决定配对，所得坐标均为推断值。

### 邻域方向

如果一个细胞与东侧邻近 spot 的表达也很相似，就优先匹配偏东的核。需要保留候选分数并指定含义，本例分数越高表示越相似。

```python
direction = result.refine_coordinates(
    segmentation=segmentation, method="neighborhood", semantics="similarity"
)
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
labels, sizes = np.unique(segmentation.labels, return_counts=True)
positive = labels > 0
area = pd.Series(sizes[positive], index=labels[positive].astype(str))
depth = reference[:, genes].to_df().sum(axis=1)
```

```python
by_area = result.refine_coordinates(
    segmentation=segmentation,
    method="area_rank",
    object_area=area,
    reference_depth=depth,
)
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
refined = result.refine_coordinates(
    segmentation=segmentation,
    method="neighborhood_area",
    semantics="similarity",
    object_area=area,
    reference_depth=depth,
)
```

```python
assert refined.spatial_id.equals(result.assignments.spatial_id)
assert len(refined) == capacity.sum() and refined.nucleus_id.notna().all()
assert refined.nucleus_id.is_unique
assert (
    refined.spatial_id.value_counts()
    .reindex(query.obs_names, fill_value=0)
    .eq(capacity)
    .all()
)
print(refined.location_status.value_counts().to_string())
for positions in (direction, by_area, refined):
    assert positions.spatial_id.equals(result.assignments.spatial_id)
    assert positions.nucleus_id.notna().all() and positions.nucleus_id.is_unique
print(
    pd.DataFrame(
        {
            "direction": direction.nucleus_id,
            "area": by_area.nucleus_id,
            "joint": refined.nucleus_id,
        }
    )
    .loc[refined.spatial_id == sid]
    .to_string()
)
```

```text
location_status
inferred    4303
     direction  area joint
1629      2864  2864  2864
1630      3007  3134  3134
1631      2940  2814  2814
1632      3162  3045  3045
1633      2814  2940  2940
1634      3045  3162  3162
1635      3134  3007  3007
```

```python
# 在海马视野内选取四个相邻 spot。
selected = centers[centers[5].between(10700, 11100) & centers[4].between(5500, 6190)].sort_values(4)
smk.pl.within_spot(selected, refined, bounds=(10570, 5460, 11180, 6270),
                   colors=["#52e6ff", "#ffb451", "#f484ce", "#9bea7a"], scale_bar=25, **geometry)
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 4](_static/localization-figure-4.png)
