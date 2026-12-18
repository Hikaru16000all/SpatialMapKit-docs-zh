# 小鼠海马 Visium 映射

## 导入软件包

```python
from pathlib import Path
import os, subprocess, tarfile, json
import anndata as ad
import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import EllipseCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from umap import UMAP
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from skimage.segmentation import find_boundaries
import tifffile
import spatialmapkit as smk

plt.rcParams["figure.dpi"] = 140
print("SpatialMapKit", smk.__version__)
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
            ["curl", "-fsSL", "--retry", "2", "-C", "-", url, "-o", str(part)], check=True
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
        rows = np.sort(np.random.default_rng(50).choice(len(labels), 30000, replace=False))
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
    np.savez_compressed(subset, features=features, labels=labels.astype(str), X=expression)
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
print(f"Allen subclass matched by cell ID: {subclass.notna().sum():,} / {reference.n_obs:,}")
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
major = (
    reference.obs["allen_class"]
    .str.split()
    .str[0]
    .map({"30": "Astro / ependymal", "31": "Oligo / OPC", "33": "Vascular", "34": "Immune"})
)
for family in ["Glut", "GABA"]:
    major[reference.obs["allen_class"].str.endswith(family, na=False)] = family
major = major.fillna("Other / unannotated")
broad = {
    "Glut": "#70b7ff",
    "GABA": "#b995ff",
    "Astro / ependymal": "#56dda9",
    "Oligo / OPC": "#efb362",
    "Vascular": "#fb81ac",
    "Immune": "#ece67a",
    "Other / unannotated": "#9cacc1",
}
fig, axes = plt.subplots(
    1, 2, figsize=(14, 7.4), facecolor="#0b111c", sharex=True, sharey=True
)
fig.subplots_adjust(left=0.03, right=0.97, top=0.82, bottom=0.2, wspace=0.06)
fig.text(
    0.035,
    0.93,
    "Hippocampal reference   /   RNA UMAP",
    fontsize=20,
    color="white",
    weight="bold",
)
fig.text(
    0.036,
    0.885,
    f"{len(R):,} cells   ·   Allen Brain Cell Atlas   ·   WMB-10Xv3 HPF",
    fontsize=12,
    color="#bed0dd",
)
for ax, groups, colorset, title in zip(
    axes,
    [major, reference.obs.population],
    [broad, palette],
    ["Cell classes", "Subclasses highlighted on the spatial map"],
):
    ax.set_facecolor("#101b2a")
    ax.set_title(title, loc="left", color="white", fontsize=13, pad=9)
    for k, color in reversed(colorset.items()):
        muted = k == "Other / unannotated"
        points = embedding[groups.to_numpy() == k]
        ax.scatter(
            *points.T,
            s=3 if muted else 5,
            c=color,
            alpha=0.22 if muted else 0.8,
            linewidths=0,
        )
    ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    ax.xaxis.label.set_color("#bed0dd")
    ax.yaxis.label.set_color("#bed0dd")
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        Line2D([], [], marker="o", ms=7, color=v, ls="", label=k)
        for k, v in colorset.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.085),
        ncols=3 if len(handles) > 4 else 2,
        frameon=False,
        labelcolor="white",
        fontsize=10,
        columnspacing=1.15,
        handletextpad=0.25,
    )
plt.show()
```

![小鼠海马 Visium 映射 图 1](_static/visium-figure-1.png)

## 查看组织

```python
dapi = tifffile.memmap(tiff, page=0, mode="r")[top:bottom, left:right]
neun = tifffile.memmap(tiff, page=1, mode="r")[top:bottom, left:right]
um_per_px = 55 / scale["spot_diameter_fullres"]
extent = (left, right, bottom, top)


def composite(a, b):
    def stretch(v):
        lo, hi = np.percentile(v, [2, 99.8])
        return np.clip((v.astype("float32") - lo) / (hi - lo), 0, 1)

    u, v = stretch(a), stretch(b)
    return np.clip(
        np.stack([0.46 * u + 0.95 * v, 0.57 * u + 0.63 * v, u + 0.14 * v], axis=-1), 0, 1
    )


def bar(ax, x, y, length):
    ax.plot([x, x + length / um_per_px], [y, y], color="white", lw=2)
    ax.text(x, y - 0.12 * length / um_per_px, f"{length} µm", color="white", fontsize=9)


def field(ax):
    ax.imshow(background, extent=extent, interpolation="nearest")
    ax.axis("off")
    ax.set_autoscale_on(False)


background = composite(dapi[::4, ::4], neun[::4, ::4])
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
axes[0].imshow(
    composite(
        tifffile.memmap(tiff, page=0, mode="r")[::16, ::16],
        tifffile.memmap(tiff, page=1, mode="r")[::16, ::16],
    ),
    extent=(0, 24240, 24240, 0),
    interpolation="nearest",
)
axes[0].add_patch(
    Rectangle((left, top), right - left, bottom - top, ec="white", lw=1.4, fill=False)
)
axes[0].set_title("Adult mouse brain  ·  Visium")
axes[0].axis("off")
bar(axes[0], 1000, 23200, 1000)
field(axes[1])
axes[1].set_title("Hippocampal region  ·  DAPI + NeuN")
bar(axes[1], left + 200, bottom - 200, 250)
plt.show()
```

![小鼠海马 Visium 映射 图 2](_static/visium-figure-2.png)

## 运行映射

```python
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
capacity = smk.pp.estimate_cells_per_spot(
    query, method="segmentation", segmentation=segmentation
)
print("Nuclei inside spots:", capacity.sum())
print("Spots without nuclei:", int((capacity == 0).sum()))


st = query[:, genes].copy()
ref = reference[:, genes].copy()
st.X, ref.X = center(Q), rna


def centered_cosine(problem):
    return smk.methods.correlation_scores(
        problem.spatial.X, problem.reference.X, metric="cosine"
    )


if "centered_cosine" not in {m["id"] for m in smk.methods.list()}:
    smk.methods.register(
        "centered_cosine", adapter=centered_cosine, version="1", tasks=["spot_capacity"]
    )
result = (
    smk.Mapping(ref, st, task="spot_capacity")
    .prepare(
        features=genes, capacity=capacity, capacity_source="image_estimate", transform=None
    )
    .solve(method="centered_cosine", seed=50)
)
labels, sizes = np.unique(segmentation.labels, return_counts=True)
positive = labels > 0
area = pd.Series(sizes[positive], index=labels[positive].astype(str))
depth = reference[:, genes].to_df().sum(axis=1)
refined = result.refine_coordinates(
    segmentation=segmentation,
    method="neighborhood_area",
    semantics="similarity",
    object_area=area,
    reference_depth=depth,
)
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
Nuclei inside spots: 4303
Spots without nuclei: 18
```

```text
location_status
inferred    4303
```

## 转移特征

```python
prediction=result.transfer(reference[:,held].to_df(),reduce='sum')
valid=prediction.obs.prediction_valid
obs=query[valid,held].to_df()
pred=prediction[valid].to_df()
assert obs.index.equals(pred.index) and valid.eq(capacity>0).all()

print(f'{valid.sum()} / {len(valid)} spots with predictions')
```

```text
525 / 543 spots with predictions
```

## 结果可视化

```python
def overlay(ax, values, cmap, norm):
    coords = loc.loc[values.index, [5, 4]].values
    ax.add_collection(
        EllipseCollection(
            245,
            245,
            0,
            units="xy",
            offsets=coords,
            transOffset=ax.transData,
            facecolors=cmap(norm(values.to_numpy())),
            linewidths=0,
        )
    )


examples = ["Snap25", "Nrgn", "Slc17a7"]
assert set(examples) <= set(held) and not set(examples).intersection(genes)
ink = LinearSegmentedColormap.from_list(
    "expression", ["#11152c", "#284170", "#148a97", "#47c7a0", "#ffe566"]
)
fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), layout="constrained")
for j, gene in enumerate(examples):
    for i, frame in enumerate([query[:, held].to_df(), pred]):
        ax = axes[i, j]
        field(ax)
        ax.images[0].set_alpha(0.55)
        ax.set_facecolor("#070a14")
        ax.set_axis_on()
        ax.set(xticks=[], yticks=[])
        values = np.sqrt(frame[gene])
        overlay(ax, values, ink, Normalize(0, values.quantile(0.99), clip=True))
        ax.set_title(gene + ("  ·  Measured" if i == 0 else "  ·  Predicted"))
        bar(ax, left + 150, bottom - 100, 200)
fig.colorbar(
    plt.cm.ScalarMappable(Normalize(0, 1), ink),
    ax=axes.ravel().tolist(),
    orientation="horizontal",
    shrink=0.64,
    aspect=36,
    pad=0.02,
    label="Relative expression  ·  square root of counts / panel P99",
)
plt.show()
```

![小鼠海马 Visium 映射 图 3](_static/visium-figure-3.png)

```python
cells = refined.assign(
    population=reference.obs.loc[refined.reference_id, "population"].to_numpy()
)
assert cells.population.notna().all()
colors = np.zeros((int(segmentation.labels.max()) + 1, 3))
colors[cells.nucleus_id.astype(int)] = [to_rgb(palette[k]) for k in cells.population]

fig = plt.figure(figsize=(14, 9.4), facecolor="#0b111c")
grid = fig.add_gridspec(
    3,
    2,
    left=0.026,
    right=0.978,
    top=0.89,
    bottom=0.097,
    width_ratios=[1.76, 1],
    wspace=0.038,
    hspace=0.19,
)
main = fig.add_subplot(grid[:, 0])
main.imshow(
    background.mean(axis=2) * 0.44,
    extent=extent,
    cmap="gray",
    vmin=0,
    vmax=1,
    interpolation="nearest",
)
main.axis("off")
main.set_autoscale_on(False)
for key in reversed(palette):
    subset = cells[cells.population == key]
    other = key == "Other / unannotated"
    main.scatter(
        subset.x,
        subset.y,
        c=palette[key],
        s=7 if other else 16,
        alpha=0.66 if other else 1,
        lw=0.28,
        edgecolors="#080f16",
    )
bar(main, left + 180, bottom - 180, 250)
fig.text(
    0.032,
    0.946,
    "Hippocampus   /   single-cell mapping",
    color="white",
    fontsize=21,
    weight="bold",
)
fig.text(
    0.033,
    0.911,
    f"{len(cells):,} inferred cell positions   ·   Allen reference subclasses   ·   DAPI + NeuN",
    color="#c8d4dd",
    fontsize=12,
)

views = [
    ("A", "CA1 / ProS", 12940, 6360),
    ("B", "CA3", 13185, 9250),
    ("C", "Dentate gyrus", 14170, 7580),
]
for i, (letter, key, cx, cy) in enumerate(views):
    x, y = cx - 360, cy - 194
    w, h = 720, 388
    color = palette[key]
    main.add_patch(Rectangle((x, y), w, h, fill=False, ec="white", lw=1.35))
    main.text(
        x - 32,
        y - 30,
        letter,
        ha="right",
        va="bottom",
        fontsize=12,
        weight="bold",
        color="#0b111c",
        bbox=dict(boxstyle="round,pad=.21", fc=color, ec="none"),
    )
    ax = fig.add_subplot(grid[i, 1])
    region = np.s_[y - top : y - top + h, x - left : x - left + w]
    tile = segmentation.labels[region]
    rgb = composite(dapi[region], neun[region]).mean(axis=2, keepdims=True) * np.array(
        [0.4, 0.45, 0.52]
    )
    mapped = colors[tile]
    inside = mapped.any(axis=2) & ~find_boundaries(tile, mode="inner")
    rgb[inside] = mapped[inside]
    ax.imshow(rgb, extent=(x, x + w, y + h, y), interpolation="nearest")
    ax.axis("off")
    ax.set_title(
        f"{letter}    {key}", loc="left", color=color, fontsize=13, weight="bold", pad=5
    )
    bar(ax, x + 25, y + h - 23, 25)
handles = [
    Line2D(
        [],
        [],
        marker="o",
        ms=9,
        color=v,
        ls="",
        label=f"{k}   {sum(cells.population == k):,}",
    )
    for k, v in palette.items()
]
fig.legend(
    handles=handles,
    ncols=4,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.019),
    labelcolor="white",
    frameon=False,
    fontsize=12,
    handletextpad=0.3,
    columnspacing=1.5,
)
plt.show()
```

![小鼠海马 Visium 映射 图 4](_static/visium-figure-4.png)
