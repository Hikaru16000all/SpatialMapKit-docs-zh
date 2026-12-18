# 小鼠海马 Visium 映射

## 导入软件包

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialmapkit as smk
import tifffile
import scanpy as sc
from sklearn.decomposition import PCA
from umap import UMAP
plt.rcParams["figure.dpi"] = 140
```

## 下载数据

本教程使用 [10x Genomics 成年小鼠脑冠状切片 1](https://www.10xgenomics.com/datasets/adult-mouse-brain-section-1-coronal-stains-dapi-anti-neu-n-1-standard-1-1-0) 的 Visium RNA 计数和配准的 DAPI、NeuN 荧光图像。独立的海马结构区（HPF）单细胞参考数据来自 [Allen 脑细胞图谱](https://alleninstitute.github.io/abc_atlas_access/) WMB-10Xv3（2023 年 6 月版，见 [Yao 等，Nature](https://doi.org/10.1038/s41586-023-06812-z)）。 参考细胞 UMAP 和空间图使用 [Allen WMB-10X 2024 年 11 月版细胞注释](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/WMB-10X/20241115/views/cell_metadata_with_cluster_annotation.csv)，按参考细胞编号关联。UMAP 仅使用训练基因的表达量，颜色表示 Allen 提供的注释。

```python
files = smk.datasets.visium_brain(annotations=True)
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
Q, R = query[:, genes].to_df(), reference[:, genes].to_df()
print(query.shape, reference.shape, len(held))
```

```text
(543, 1295) (30000, 1295) 95
```

### 关联参考细胞注释

```python
annotation = smk.io.read_allen_annotations(
    files.annotations, reference.obs_names, cache=files.atlas
)
names = {"016": "CA1 / ProS", "017": "CA3", "037": "Dentate gyrus"}
palette = {
    "CA1 / ProS": "#40ddff",
    "CA3": "#ffab47",
    "Dentate gyrus": "#ff69ae",
    "Other / unannotated": "#9cacc1",
}
reference.obs["allen_class"] = annotation["class"].reindex(reference.obs_names)
reference.obs["allen_subclass"] = annotation["subclass"].reindex(reference.obs_names)
subclass = reference.obs["allen_subclass"]
code = subclass.str.split().str[0]
assert set(names) <= set(code.dropna())
reference.obs["population"] = code.map(names).fillna("Other / unannotated")
print(
    f"Allen subclass matched by cell ID: {subclass.notna().sum():,} / {reference.n_obs:,}"
)
print(f"Without subclass: {subclass.isna().sum():,}")
print(subclass[code.isin(names)].value_counts().sort_index().to_string())
```

```text
Allen subclass matched by cell ID: 29,902 / 30,000
Without subclass: 98
allen_subclass
016 CA1-ProS Glut    2384
017 CA3 Glut          495
037 DG Glut          2371
```

### 用训练基因表达进行二维降维

```python
assert R.index.equals(reference.obs_names) and not set(held).intersection(R.columns)
rna = smk.pp.center_rna(R)
pca = PCA(n_components=40, svd_solver="randomized", random_state=50)
pc = pca.fit_transform(rna)
embedding = UMAP(
    n_neighbors=20, min_dist=0.25, metric="cosine", random_state=50, n_jobs=1
).fit_transform(pc)
assert np.isfinite(embedding).all()
reference.obsm["X_umap"] = embedding
print(
    f"{R.shape[1]:,} training genes → {pc.shape[1]} PCs → {embedding.shape[1]} UMAP dimensions"
)
```

```text
1,200 training genes → 40 PCs → 2 UMAP dimensions
```

```python
# Allen class labels come from the atlas. The selected subclasses share
# their colors with the final tissue map.
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
sc.pl.umap(
    reference,
    color="allen_class",
    title="Allen class",
    ax=axes[0],
    frameon=False,
    legend_fontsize=8,
    show=False,
)
sc.pl.umap(
    reference,
    color="population",
    title="Hippocampal subclasses",
    palette=palette,
    ax=axes[1],
    frameon=False,
    legend_fontsize=9,
    show=False,
)
plt.show()
```

![小鼠海马 Visium 映射 图 1](_static/visium-figure-1.png)

## 查看组织

```python
# 本切片的两个 TIFF 图层分别为 DAPI 和 NeuN。裁剪范围使用原图像素。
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

![小鼠海马 Visium 映射 图 2](_static/visium-figure-2.png)

## 运行映射

```python
# 该掩膜缓存、像素直径和裁剪范围仅适用于本例海马视野。
mask = files.cache / "HPF_cpsam_v2_d25_min65.npz"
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
```

**设置每个 spot 的容量**

```python
capacity = smk.pp.estimate_cells_per_spot(
    query, method="segmentation", segmentation=segmentation
)
```

```python
print("Nuclei inside spots:", capacity.sum())
print("Spots without nuclei:", int((capacity == 0).sum()))


st = query[:, genes].copy()
ref = reference[:, genes].copy()
st.X, ref.X = smk.pp.center_rna(Q), rna
```

```text
Nuclei inside spots: 4303
Spots without nuclei: 18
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
labels, sizes = np.unique(segmentation.labels, return_counts=True)
positive = labels > 0
area = pd.Series(sizes[positive], index=labels[positive].astype(str))
depth = reference[:, genes].to_df().sum(axis=1)
```

**在每个 spot 内匹配细胞与核**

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
```

```text
location_status
inferred    4303
```

## 转移特征

**按参考细胞 ID 转移特征**

```python
prediction = result.transfer(reference[:, held].to_df(), reduce="sum")
```

```python
valid = prediction.obs.prediction_valid
obs = query[valid, held].to_df()
pred = prediction[valid].to_df()
assert obs.index.equals(pred.index) and valid.eq(capacity > 0).all()

print(f"{valid.sum()} / {len(valid)} spots with predictions")
```

```text
525 / 543 spots with predictions
```

## 结果可视化

```python
# 实测与预测均按原图像素坐标展示有细胞分配的 spot。
examples = ["Snap25", "Nrgn", "Slc17a7"]
assert set(examples) <= set(held) and not set(examples).intersection(genes)
smk.pl.spatial_compare(obs, pred, examples, xy=pd.DataFrame(query.obsm["spatial"], index=query.obs_names), image=background,
                       extent=extent, diameter=scale["spot_diameter_fullres"],
                       transform="sqrt", scale="panel", cmap="viridis",
                       um_per_unit=um_per_px, scale_bar=200)
plt.show()
```

![小鼠海马 Visium 映射 图 3](_static/visium-figure-3.png)

```python
# 在推断的核位置复用 Allen 亚类配色。
cells = refined.assign(
    population=reference.obs.loc[refined.reference_id, "population"].to_numpy()
)
assert cells.population.notna().all()
views = {"CA1 / ProS": (12940, 6360), "CA3": (13185, 9250), "Dentate gyrus": (14170, 7580)}
smk.pl.mapped_nuclei(cells, color="population", palette=palette, views=views,
                     mask=segmentation.labels, channels=(dapi, neun), background=background,
                     origin=(left, top), um_per_unit=um_per_px, scale_bars=(250, 25),
                     muted="Other / unannotated", title="Hippocampus / Single-cell mapping")
plt.show()
```

![小鼠海马 Visium 映射 图 4](_static/visium-figure-4.png)
