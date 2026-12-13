import matplotlib.pyplot as plt
import scanpy as sc
import pandas as pd
from pathlib import Path
import numpy as np

DATA_DIR = Path.home() / "spatial_transcriptomics/data/raw/V1_Human_Lymph_Node"

adata = sc.read_10x_mtx(
    DATA_DIR / "filtered_feature_bc_matrix",
    var_names="gene_symbols",
    make_unique=True
)

print("AnnData object:")
print(adata)
print("\nFirst 5 gene names:")
print(adata.var_names[:5].tolist())
print("\nFirst 5 spot barcodes:")
print(adata.obs_names[:5].tolist())

# Load spatial coordinates
spatial_file = DATA_DIR / "spatial/tissue_positions_list.csv"

positions = pd.read_csv(
    spatial_file,
    header=None,
    names=[
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres"
    ]
).set_index("barcode")

# Match coordinates to expression barcodes
adata.obs = adata.obs.join(positions, how="left")

print("\nSpatial coordinate validation:")
print("Total spots:", adata.n_obs)
print("Matched coordinates:", adata.obs["pxl_row_in_fullres"].notna().sum())
print("Missing coordinates:", adata.obs["pxl_row_in_fullres"].isna().sum())
print("\nCoordinate preview:")
print(adata.obs[[
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres"
]].head())

# Load spatial image and scaling factors
import json

spatial_dir = DATA_DIR / "spatial"

with open(spatial_dir / "scalefactors_json.json") as f:
    scalefactors = json.load(f)

adata.uns["spatial"] = {
    "V1_Human_Lymph_Node": {
        "images": {
            "hires": plt.imread(spatial_dir / "tissue_hires_image.png"),
            "lowres": plt.imread(spatial_dir / "tissue_lowres_image.png")
        },
        "scalefactors": scalefactors
    }
}

print("\nSpatial image loaded:")
print("High-resolution image:", adata.uns["spatial"]["V1_Human_Lymph_Node"]["images"]["hires"].shape)
print("Low-resolution image:", adata.uns["spatial"]["V1_Human_Lymph_Node"]["images"]["lowres"].shape)
print("Scaling factors:", scalefactors)


# Plot spatial spots over the tissue image

hires_image = adata.uns["spatial"]["V1_Human_Lymph_Node"]["images"]["hires"]

scale = scalefactors["tissue_hires_scalef"]

# Keep only spots located inside the tissue
tissue_spots = adata.obs[adata.obs["in_tissue"] == 1]

# Convert full-resolution coordinates to high-resolution image coordinates
x = tissue_spots["pxl_col_in_fullres"] * scale
y = tissue_spots["pxl_row_in_fullres"] * scale

plt.figure(figsize=(10, 10))

plt.imshow(hires_image)
plt.scatter(x, y, s=5, c="red", alpha=0.6)

plt.title("Visium Spatial Spots - Human Lymph Node")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    Path.home() / "spatial_transcriptomics/results/figures/01_spatial_tissue_map.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSpatial tissue map saved successfully.")
print("Spots inside tissue:", len(tissue_spots))


# Quality Control (QC) metrics

# Identify mitochondrial genes
adata.var["mt"] = adata.var_names.str.startswith("MT-")

# Calculate QC metrics
sc.pp.calculate_qc_metrics(
    adata,
    qc_vars=["mt"],
    percent_top=None,
    log1p=False,
    inplace=True
)

# Refresh tissue spots after calculating QC metrics
tissue_spots = adata.obs[adata.obs["in_tissue"] == 1].copy()

# Extract spatial coordinates again
x = tissue_spots["pxl_col_in_fullres"] * scale
y = tissue_spots["pxl_row_in_fullres"] * scale

# Display QC summary
print("\n--- Spatial Transcriptomics QC Summary ---")

print("\nTotal RNA counts per spot:")
print(adata.obs["total_counts"].describe())

print("\nGenes detected per spot:")
print(adata.obs["n_genes_by_counts"].describe())

print("\nMitochondrial percentage per spot:")
print(adata.obs["pct_counts_mt"].describe())


# Spatial visualization of QC metrics

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

qc_metrics = [
    ("total_counts", "Total RNA Counts"),
    ("n_genes_by_counts", "Genes Detected"),
    ("pct_counts_mt", "Mitochondrial %")
]

for ax, (metric, title) in zip(axes, qc_metrics):

    image = ax.imshow(hires_image)

    scatter = ax.scatter(
        x, y,
        c=tissue_spots[metric],
        cmap="viridis",
        s=12,
        alpha=0.9
    )

    ax.set_title(title)
    ax.axis("off")

    plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()

plt.savefig(
    Path.home() / "spatial_transcriptomics/results/figures/02_spatial_QC_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# Inspect the 10 spots with lowest RNA counts

print("\n--- 10 Lowest RNA Count Spots ---")

low_count_spots = adata.obs.nsmallest(10, "total_counts")

print(
    low_count_spots[
        [
            "in_tissue",
            "total_counts",
            "n_genes_by_counts",
            "pct_counts_mt"
        ]
    ].to_string()
)

# Count spots below different RNA count thresholds

print("\n--- Low-count Spot Summary ---")

for threshold in [500, 1000, 2000, 5000]:
    count = (adata.obs["total_counts"] < threshold).sum()
    print(
        f"Spots below {threshold} counts: "
        f"{count} ({count / adata.n_obs * 100:.2f}%)"
    )

# Identify low-count spots spatially

low_spots = tissue_spots[tissue_spots["total_counts"] < 5000]

plt.figure(figsize=(10, 10))
plt.imshow(hires_image)

plt.scatter(
    x, y,
    c="lightgrey",
    s=8,
    alpha=0.5,
    label="Other spots"
)

plt.scatter(
    low_spots["pxl_col_in_fullres"] * scale,
    low_spots["pxl_row_in_fullres"] * scale,
    c="red",
    s=25,
    label="Below 5000 counts"
)

plt.title("Spatial Distribution of Low-count Spots")
plt.legend()
plt.axis("off")
plt.tight_layout()

plt.savefig(
    Path.home() / "spatial_transcriptomics/results/figures/03_low_count_spots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Low-count spots:", len(low_spots))

# Save the original QC-annotated dataset
unfiltered_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_qc_unfiltered.h5ad"
)

adata.write_h5ad(unfiltered_path)

# Filter extremely low-count spots
adata = adata[adata.obs["total_counts"] >= 500].copy()

print("\n--- After QC Filtering ---")
print("Remaining spots:", adata.n_obs)
print("Removed spots:", 4035 - adata.n_obs)

# Save filtered dataset
filtered_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_qc_filtered.h5ad"
)

adata.write_h5ad(filtered_path)

print("Filtered dataset saved:", filtered_path)

# Preserve raw counts
adata.layers["counts"] = adata.X.copy()

# Normalize each spot to 10,000 counts
sc.pp.normalize_total(adata, target_sum=1e4)

# Log transformation
sc.pp.log1p(adata)

# Save normalized dataset
normalized_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_normalized.h5ad"
)

adata.write_h5ad(normalized_path)

print("\n--- Normalization Complete ---")
print("Normalized dataset:", adata)
print("Raw counts preserved in: adata.layers['counts']")
print("Normalized data saved:", normalized_path)


# Highly Variable Gene (HVG) Selection

sc.pp.highly_variable_genes(
    adata,
    flavor="seurat",
    n_top_genes=2000
)

print("\n--- Highly Variable Genes ---")
print("Total genes:", adata.n_vars)
print("Highly variable genes:", adata.var["highly_variable"].sum())

print("\nTop 20 highly variable genes:")
print(
    adata.var[adata.var["highly_variable"]].head(20)
    .index.tolist()
)

# Save dataset with HVG annotations
hvg_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_hvg.h5ad"
)

adata.write_h5ad(hvg_path)

print("\nHVG dataset saved:", hvg_path)


# Principal Component Analysis (PCA)

sc.tl.pca(
    adata,
    n_comps=30,
    mask_var="highly_variable",
    svd_solver="arpack"
)

print("\n--- PCA Results ---")
print("PCA coordinates shape:", adata.obsm["X_pca"].shape)
print("Number of principal components:", adata.obsm["X_pca"].shape[1])

print("\nVariance explained by first 10 PCs:")
print(adata.uns["pca"]["variance_ratio"][:10])

# Save PCA results
pca_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_pca.h5ad"
)

adata.write_h5ad(pca_path)

print("\nPCA dataset saved:", pca_path)


# Construct nearest-neighbor graph

sc.pp.neighbors(
    adata,
    n_neighbors=15,
    n_pcs=30
)

print("\n--- Nearest Neighbor Graph ---")
print("Graph construction completed.")
print("Distance matrix shape:", adata.obsp["distances"].shape)
print("Connectivity matrix shape:", adata.obsp["connectivities"].shape)

# Save results
neighbors_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_neighbors.h5ad"
)

adata.write_h5ad(neighbors_path)

print("Neighbor graph saved:", neighbors_path)

# Leiden clustering

sc.tl.leiden(
    adata,
    resolution=0.5,
    key_added="leiden"
)

print("\n--- Leiden Clustering Results ---")

print("Number of clusters:", adata.obs["leiden"].nunique())

print("\nSpots per cluster:")
print(adata.obs["leiden"].value_counts().sort_index())

# Save clustering results
cluster_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_clusters.h5ad"
)

adata.write_h5ad(cluster_path)

print("\nClustered dataset saved:", cluster_path) 


# UMAP dimensionality reduction

sc.tl.umap(adata, random_state=42)

print("\n--- UMAP Results ---")
print("UMAP embedding shape:", adata.obsm["X_umap"].shape)

# Plot Leiden clusters in UMAP space
sc.pl.umap(
    adata,
    color="leiden",
    title="Visium Spots - Leiden Clusters",
    show=False
)

plt.savefig(
    Path.home() /
    "spatial_transcriptomics/results/figures/04_umap_leiden_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save UMAP results
umap_path = (
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_umap.h5ad"
)

adata.write_h5ad(umap_path)

print("UMAP dataset saved:", umap_path)

# Spatial visualization of Leiden clusters

plt.figure(figsize=(12, 12))

plt.imshow(hires_image)

scatter = plt.scatter(
    adata.obs["pxl_col_in_fullres"] * scale,
    adata.obs["pxl_row_in_fullres"] * scale,
    c=adata.obs["leiden"].astype(int),
    cmap="tab10",
    s=18,
    alpha=0.9
)

plt.title("Spatial Distribution of Leiden Clusters")
plt.axis("off")

cbar = plt.colorbar(scatter, fraction=0.046, pad=0.04)
cbar.set_label("Leiden Cluster")

plt.tight_layout()

plt.savefig(
    Path.home() /
    "spatial_transcriptomics/results/figures/05_spatial_leiden_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Step 7: Wilcoxon Rank-Sum Differential Expression

sc.tl.rank_genes_groups(
    adata,
    groupby="leiden",
    method="wilcoxon",
    reference="rest",
    use_raw=False,
    pts=True
)

# Extract marker genes for each cluster
all_markers = []

for cluster in adata.obs["leiden"].cat.categories:

    markers = sc.get.rank_genes_groups_df(
        adata,
        group=cluster
    )

    markers["cluster"] = cluster
    all_markers.append(markers)

marker_results = pd.concat(all_markers, ignore_index=True)

# Save complete results
marker_path = (
    Path.home() /
    "spatial_transcriptomics/results/tables/cluster_marker_genes.csv"
)

marker_results.to_csv(marker_path, index=False)

# Display top 10 genes per cluster
for cluster in adata.obs["leiden"].cat.categories:

    print(f"\n--- Cluster {cluster}: Top 10 Marker Genes ---")

    result = marker_results[
        marker_results["cluster"] == cluster
    ]

    print(
        result[
            ["names", "logfoldchanges", "pvals_adj"]
        ].head(10).to_string(index=False)
    )

print("\nAll marker genes saved:", marker_path)

# Step 8: Spatial visualization of marker genes

genes_to_plot = [
    "CD3D",
    "MS4A1",
    "XBP1",
    "CR2",
    "LYVE1",
    "ISG15"
]

fig, axes = plt.subplots(2, 3, figsize=(20, 14))

for ax, gene in zip(axes.flatten(), genes_to_plot):

    if gene not in adata.var_names:
        print(f"Gene not found: {gene}")
        continue

    gene_expression = np.asarray(
        adata[:, gene].X.toarray()
        if hasattr(adata[:, gene].X, "toarray")
        else adata[:, gene].X
    ).flatten()

    scatter = ax.scatter(
        adata.obs["pxl_col_in_fullres"] * scale,
        adata.obs["pxl_row_in_fullres"] * scale,
        c=gene_expression,
        cmap="magma",
        s=18
    )

    ax.imshow(hires_image, zorder=0)
    scatter.set_zorder(2)

    ax.set_title(gene, fontsize=14)
    ax.axis("off")

    plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()

plt.savefig(
    Path.home() /
    "spatial_transcriptomics/results/figures/06_spatial_marker_genes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\n========== SPATIAL DEBUG ==========")

print("AnnData obsm keys:", list(adata.obsm.keys()))

print("Coordinate columns:")
print(adata.obs[["array_col", "array_row"]].head())

adata.obsm["spatial"] = adata.obs[
    ["array_col", "array_row"]
].to_numpy()

print("Registered coordinates:")
print(adata.obsm["spatial"][:5])

print("Coordinate shape:", adata.obsm["spatial"].shape)

print("==================================")

# Step 11: Spatial neighborhood graph using Squidpy

import squidpy as sq

# Build spatial neighbor graph from Visium coordinates
sq.gr.spatial_neighbors(
    adata,
    spatial_key="spatial",
    coord_type="grid"
)


print("\nDEBUG: Checking spatial coordinates")
print("obsm keys:", list(adata.obsm.keys()))
print("Coordinate columns:", adata.obs[
    ["array_col", "array_row"]
].head())

adata.obsm["spatial"] = adata.obs[
    ["array_col", "array_row"]
].to_numpy()

print("Registered spatial shape:", adata.obsm["spatial"].shape)
# Register spatial coordinates for Squidpy
adata.obsm["spatial"] = adata.obs[
    ["array_col", "array_row"]
].to_numpy()

print("Spatial coordinates registered:", adata.obsm["spatial"].shape)

# Build spatial neighborhood graph
sq.gr.spatial_neighbors(
    adata,
    spatial_key="spatial",
    coord_type="grid"
)

connectivity = adata.obsp["spatial_connectivities"]

print("\nSpatial neighborhood graph:")
print("Graph shape:", connectivity.shape)
print("Number of connections:", connectivity.nnz)
print("Average neighbors per spot:", round(connectivity.nnz / adata.n_obs, 2))




# Step 12: Spatial neighborhood enrichment using Squidpy

print("\n========== NEIGHBORHOOD ENRICHMENT ==========")

# Calculate neighborhood enrichment
sq.gr.nhood_enrichment(
    adata,
    cluster_key="leiden",
    n_perms=1000,
    seed=42
)

# Extract enrichment results
enrichment = adata.uns["leiden_nhood_enrichment"]

zscore = enrichment["zscore"]
count = enrichment["count"]

print("Neighborhood enrichment completed.")
print("Z-score matrix shape:", zscore.shape)
print("Observed count matrix shape:", count.shape)

# Save numerical results
results_dir = Path.home() / "spatial_transcriptomics/results/tables"
results_dir.mkdir(parents=True, exist_ok=True)

cluster_labels = sorted(adata.obs["leiden"].unique(), key=int)

zscore_df = pd.DataFrame(
    zscore,
    index=cluster_labels,
    columns=cluster_labels
)

count_df = pd.DataFrame(
    count,
    index=cluster_labels,
    columns=cluster_labels
)

zscore_df.to_csv(results_dir / "spatial_neighborhood_enrichment_zscore.csv")
count_df.to_csv(results_dir / "spatial_neighborhood_enrichment_counts.csv")

# Save heatmap
fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(zscore, cmap="RdBu_r", aspect="auto")

ax.set_xticks(range(len(cluster_labels)))
ax.set_yticks(range(len(cluster_labels)))
ax.set_xticklabels(cluster_labels)
ax.set_yticklabels(cluster_labels)

ax.set_xlabel("Cluster")
ax.set_ylabel("Cluster")
ax.set_title("Spatial Neighborhood Enrichment (Z-score)")

plt.colorbar(im, ax=ax, label="Z-score")
plt.tight_layout()

fig.savefig(
    Path.home() / "spatial_transcriptomics/results/figures/07_neighborhood_enrichment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved Z-score matrix.")
print("Saved observed count matrix.")
print("Saved enrichment heatmap.")

# Save updated AnnData object
adata.write_h5ad(
    Path.home() / "spatial_transcriptomics/data/processed/visium_spatial_enrichment.h5ad"
)

print("Saved spatial enrichment AnnData object.")
print("============================================")



# Step 13: Spatial co-occurrence analysis

print("\n========== SPATIAL CO-OCCURRENCE ==========")

sq.gr.co_occurrence(
    adata,
    cluster_key="leiden",
    spatial_key="spatial"
)

print("Spatial co-occurrence completed.")

co_occurrence = adata.uns["leiden_co_occurrence"]

print("Available result keys:", co_occurrence.keys())

print("Distance intervals:")
print(co_occurrence["interval"])

print("Occurrence ratio shape:")
print(co_occurrence["occ"].shape)

# Save numerical results
results_dir = Path.home() / "spatial_transcriptomics/results/tables"
results_dir.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    results_dir / "spatial_co_occurrence_results.npz",
    occurrence=co_occurrence["occ"],
    intervals=co_occurrence["interval"]
)

# Save updated AnnData
adata.write_h5ad(
    Path.home() /
    "spatial_transcriptomics/data/processed/visium_spatial_cooccurrence.h5ad"
)

print("Saved spatial co-occurrence results.")
print("Saved updated AnnData object.")
print("===========================================")



# Step 14: Visualize spatial co-occurrence

print("\n========== CO-OCCURRENCE VISUALIZATION ==========")

co_occurrence = adata.uns["leiden_co_occurrence"]

occ = co_occurrence["occ"]
intervals = co_occurrence["interval"]

cluster_labels = sorted(adata.obs["leiden"].unique(), key=int)

# Match distance values to the 49 co-occurrence bins
distances = intervals[:occ.shape[2]]

fig, axes = plt.subplots(2, 4, figsize=(20, 10))

for i, ax in enumerate(axes.flatten()):

    for j, cluster in enumerate(cluster_labels):

        ax.plot(
            distances,
            occ[i, j, :],
            label=f"Cluster {cluster}",
            linewidth=1.5
        )

    ax.axhline(1, linestyle="--", linewidth=1, color="black")
    ax.set_title(f"Cluster {cluster_labels[i]}")
    ax.set_xlabel("Spatial distance (grid units)")
    ax.set_ylabel("Co-occurrence ratio")
    ax.legend(fontsize=7, ncol=2)

plt.tight_layout()

figure_path = (
    Path.home() /
    "spatial_transcriptomics/results/figures/08_spatial_cooccurrence.png"
)

plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Co-occurrence array shape:", occ.shape)
print("Distance values used:", len(distances))
print("Saved:", figure_path)
print("=================================================")


# Step 16: Final spatial cluster map over tissue image

print("\n========== FINAL SPATIAL CLUSTER MAP ==========")

import scanpy as sc
import matplotlib.pyplot as plt
from pathlib import Path

adata = sc.read_h5ad(
    Path.home() / "spatial_transcriptomics/data/processed/visium_spatial_enrichment.h5ad"
)

library_id = "V1_Human_Lymph_Node"

# Load high-resolution tissue image
tissue_image = adata.uns["spatial"][library_id]["images"]["hires"]

# Pixel coordinates
x = adata.obs["pxl_col_in_fullres"].to_numpy()
y = adata.obs["pxl_row_in_fullres"].to_numpy()

# Cluster labels
clusters = adata.obs["leiden"].astype(str)

# Create figure
fig, ax = plt.subplots(figsize=(12, 12))

# Tissue background
ax.imshow(tissue_image)

# Overlay cluster spots
scatter = ax.scatter(
    x * adata.uns["spatial"][library_id]["scalefactors"]["tissue_hires_scalef"],
    y * adata.uns["spatial"][library_id]["scalefactors"]["tissue_hires_scalef"],
    c=clusters.cat.codes if hasattr(clusters, "cat") else clusters.astype("category").cat.codes,
    cmap="tab10",
    s=12,
    alpha=0.85
)

# Legend
handles, _ = scatter.legend_elements()
ax.legend(
    handles,
    sorted(clusters.unique(), key=int),
    title="Leiden clusters",
    loc="upper right"
)

ax.set_title("Spatial organization of Leiden clusters", fontsize=15)
ax.axis("off")

plt.tight_layout()

output_path = (
    Path.home() /
    "spatial_transcriptomics/results/figures/09_final_spatial_clusters.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved final spatial cluster map:", output_path)
print("===============================================")