# Spatial Transcriptomics Analysis of Human Lymph Node

Analysis of 10x Genomics Visium human lymph-node data using Python, Scanpy, and Squidpy.

## Results

- 4,035 original spots; 4,025 retained after quality control.
- 36,601 genes/features.
- 2,000 highly variable genes.
- 8 Leiden clusters.
- Spatial neighborhood enrichment and co-occurrence analysis.

## Workflow

Quality control, normalization, PCA, UMAP, Leiden clustering, marker-gene analysis, spatial visualization, neighborhood enrichment, and co-occurrence analysis.

## Repository Structure

- `scripts/`: analysis scripts.
- `results/figures/`: nine analysis figures.
- `results/tables/`: marker and spatial analysis results.
- `data/`: dataset instructions.

## Limitations

This analysis uses one tissue section. Visium spots can contain multiple cells, so cluster interpretations are preliminary. Spatial associations do not establish direct cellular interactions or causality.

## Requirements

Install dependencies with `pip install -r requirements.txt`.

See `scripts/01_load_and_inspect.py` for the analysis workflow. Update dataset paths before running it.
