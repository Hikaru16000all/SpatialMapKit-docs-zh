# 每个 spot 的细胞数估计与点内定位

一个 Visium spot 收集到的 RNA 可能来自多个细胞。先数一数捕获圆内有几个细胞核，估计这个 spot 能分配几个参考细胞。再把这些细胞逐一匹配到核上，推断它们在圆内的位置。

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

本教程使用 [10x Genomics 成年小鼠脑冠状切片 1](https://www.10xgenomics.com/datasets/adult-mouse-brain-section-1-coronal-stains-dapi-anti-neu-n-1-standard-1-1-0) 的 Visium RNA 计数和配准的 DAPI、NeuN 荧光图像。独立的海马结构区（HPF）单细胞参考数据来自 [Allen 脑细胞图谱](https://alleninstitute.github.io/abc_atlas_access/) WMB-10Xv3（2023 年 6 月版，见 [Yao 等，Nature](https://doi.org/10.1038/s41586-023-06812-z)）。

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

![每个 spot 的细胞数估计与点内定位 图 1](_static/localization-figure-1.png)

## 分割细胞核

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
xs, ys = slice(800, 1480), slice(1260, 1920)
zoom = (left + xs.start, left + xs.stop, top + ys.stop, top + ys.start)
detail = composite(dapi[ys, xs], neun[ys, xs])
gray = np.clip(dapi[ys, xs].astype(float) / 65535, 0, 1)
outline = np.repeat(gray[..., None], 3, axis=2)
outline[find_boundaries(segmentation.labels[ys, xs], mode="thick")] = [0, 1, 0.78]
fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
for ax, pic, title in zip(axes, [gray, outline], ["DAPI", "Cellpose-SAM nuclei"]):
    ax.imshow(pic, cmap="gray", extent=zoom, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
    bar(ax, zoom[0] + 24, zoom[2] - 22, 25)
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 2](_static/localization-figure-2.png)

## 估计每个 spot 的细胞数

以核质心是否落在捕获圆内为准。圆内有 7 个核质心，就给这个 spot 分配 7 个参考细胞。没有检测到核的 spot 保持空白。

```python
capacity = smk.pp.estimate_cells_per_spot(
    query, method="segmentation", segmentation=segmentation
)
print("Nuclei inside spots:", capacity.sum())
print("Spots without nuclei:", int((capacity == 0).sum()))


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


from matplotlib.patches import Circle

sid = "CCGGCGCATATTGGAT-1"
cx, cy = loc.loc[sid, [5, 4]].to_numpy(dtype=int)
radius = scale["spot_diameter_fullres"] / 2
centroids = segmentation.centroids
distance = np.hypot(centroids.x - cx, centroids.y - cy)
inside = centroids[distance <= radius]
assert len(inside) == capacity.loc[sid]

fig, (ax, whole) = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
ax.imshow(dapi[cy-top-160:cy-top+160, cx-left-160:cx-left+160],
          extent=(cx-160, cx+160, cy+160, cy-160), interpolation="nearest",
          cmap="gray", vmin=2200, vmax=105000)
ax.add_patch(Circle((cx, cy), radius, fill=False, ec="#52e6ff", lw=2))
ax.scatter(inside.x, inside.y, s=70, color="#52e6ff", edgecolor="#0b1020")
ax.axis("off")
ax.set_title(f"One spot  ·  {len(inside)} nuclear centroids")
bar(ax, cx-145, cy+144, 10)
field(whole)
norm = Normalize(0, capacity.max())
overlay(whole, capacity, plt.cm.viridis, norm)
whole.add_patch(Circle((cx, cy), 170, fill=False, ec="white", lw=1.5))
whole.set_title("Nuclei per spot")
fig.colorbar(plt.cm.ScalarMappable(norm, plt.cm.viridis), ax=whole, shrink=.8)
plt.show()
```

```text
Nuclei inside spots: 4303
Spots without nuclei: 18
```

![每个 spot 的细胞数估计与点内定位 图 3](_static/localization-figure-3.png)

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
print(f"{len(result.assignments):,} cells assigned to {(capacity > 0).sum()} spots")
```

```text
4,303 cells assigned to 525 spots
```

## 推断细胞在 spot 内的位置

如果一个细胞和东侧相邻 spot 的表达也很相似，它在原 spot 内的推断位置会偏向东侧。实验性算法结合这个方向，以及核面积和细胞 RNA 总量在各自组内的排序，将细胞与核一一匹配。坐标是推断值，细胞所属的 spot 保持不变。

```python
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
location_status
inferred    4303
```

```python
colors = ["#52e6ff", "#ffb451", "#f484ce", "#9bea7a"]
centers = loc.loc[query.obs_names, [5, 4]]
selected = centers[
    centers[5].between(10700, 11100) & centers[4].between(5500, 6190)
].sort_values(4)
assert len(selected) == len(colors)
fig, axes = plt.subplots(1, 2, figsize=(12, 6.8), layout="constrained")
for side, ax in enumerate(axes):
    ax.imshow(
        dapi[1210:2020, 770:1380],
        extent=(10570, 11180, 6270, 5460),
        cmap="gray",
        interpolation="nearest",
        vmin=2200,
        vmax=105000,
    )
    ax.set_autoscale_on(False)
    ax.axis("off")
    for (sid, (x, y)), color in zip(selected.iterrows(), colors):
        cells = refined[refined.spatial_id == sid]
        ax.add_patch(
            Circle(
                (x, y),
                scale["spot_diameter_fullres"] / 2,
                fill=False,
                edgecolor=color,
                lw=2,
                ls="-" if side == 0 else "--",
            )
        )
        if side == 0:
            ax.scatter(x, y, s=660, c=color, edgecolor="#101726", lw=1.5)
            ax.text(
                x, y, str(len(cells)), ha="center", va="center", fontsize=15, weight="bold"
            )
        else:
            ax.scatter(cells.x, cells.y, s=75, color=color, edgecolor="#0b1020", lw=1.3)
    bar(ax, 10610, 6235, 25)
    ax.set_title(
        [
            "Spot centers  ·  assigned cell counts",
            "Inferred coordinates  ·  one dot per cell",
        ][side],
        fontsize=14,
        pad=10,
    )
plt.show()
```

![每个 spot 的细胞数估计与点内定位 图 4](_static/localization-figure-4.png)
