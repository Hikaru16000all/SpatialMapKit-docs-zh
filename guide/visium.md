# 小鼠海马 Visium 映射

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
from sklearn.decomposition import PCA
from umap import UMAP
import tifffile
import spatialmapkit as smk

plt.rcParams["figure.dpi"] = 140
print("SpatialMapKit", smk.__version__)
import scanpy as sc
```

```text
SpatialMapKit 0.3.1.dev0
```

## 下载数据

本教程使用 [10x Genomics 成年小鼠脑冠状切片 1](https://www.10xgenomics.com/datasets/adult-mouse-brain-section-1-coronal-stains-dapi-anti-neu-n-1-standard-1-1-0) 的 Visium RNA 计数和配准的 DAPI、NeuN 荧光图像。独立的海马结构区（HPF）单细胞参考数据来自 [Allen 脑细胞图谱](https://alleninstitute.github.io/abc_atlas_access/) WMB-10Xv3（2023 年 6 月版，见 [Yao 等，Nature](https://doi.org/10.1038/s41586-023-06812-z)）。 参考细胞 UMAP 和空间图使用 [Allen WMB-10X 2024 年 11 月版细胞注释](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/WMB-10X/20241115/views/cell_metadata_with_cluster_annotation.csv)，按参考细胞编号关联。UMAP 仅使用训练基因的表达量，颜色表示 Allen 提供的注释。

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
atlas = cache / "HPF_WMB_20241115_seed50.csv"
if not atlas.exists():
    source = fetch(
        "cell_metadata_with_cluster_annotation.csv",
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/WMB-10X/20241115/views/cell_metadata_with_cluster_annotation.csv",
        1386430541,
    )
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

### 关联参考细胞注释

```python
if not atlas.exists():
    cols = ["cell_label", "class", "subclass", "neurotransmitter"]
    chunks = pd.read_csv(source, usecols=cols, chunksize=100000)
    annotation = pd.concat([c[c.cell_label.isin(reference.obs_names)] for c in chunks])
    atlas.parent.mkdir(exist_ok=True, parents=True)
    annotation.to_csv(atlas, index=False)
annotation = pd.read_csv(atlas, index_col="cell_label")
assert annotation.index.is_unique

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
def center(frame):
    rna = np.log1p(frame.div(frame.sum(1), axis=0) * 10000)
    return (rna - rna.mean()).to_numpy(dtype="float32")


assert R.index.equals(reference.obs_names) and not set(held).intersection(R.columns)
rna = center(R)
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

![小鼠海马 Visium 映射 图 2](_static/visium-figure-2.png)

## 运行映射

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
st.X, ref.X = center(Q), rna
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
smk.pl.spatial_compare(obs, pred, examples, xy=loc[[5, 4]], image=background,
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
