#!/usr/bin/env Rscript

# PRECAST R script for spatial transcriptomics data integration
# Input: CSV files with counts and coordinates for each sample
# Output: Integrated embeddings and cluster assignments

# Load required libraries
suppressPackageStartupMessages({
  library(Seurat)
  library(SeuratObject)
  library(SingleCellExperiment)
  library(PRECAST)
  library(Matrix)
})

# Parse command line arguments
args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 6) {
  stop("Usage: Rscript precast.R <counts_file1> <coords_file1> [counts_file2] [coords_file2] ... <output_dir> <K> <gene_number> <max_epochs> <num_cores> <num_cores_sparkx>")
}

# Extract arguments
n_files <- length(args) - 6
output_dir <- args[n_files + 1]
K <- as.numeric(args[n_files + 2])
gene_number <- as.numeric(args[n_files + 3])
max_epochs <- as.numeric(args[n_files + 4])
num_cores <- as.numeric(args[n_files + 5])
num_cores_sparkx <- as.numeric(args[n_files + 6])

# Create output directory if it doesn't exist
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

# Function to create Seurat object from CSV files
create_seurat_from_csv <- function(counts_file, coords_file) {
  # Read count matrix
  counts <- read.csv(counts_file, row.names = 1, check.names = FALSE)
  
  # Read spatial coordinates
  coords <- read.csv(coords_file, row.names = 1, check.names = FALSE)
  
  # Ensure coordinates are numeric
  coords$imagerow <- as.numeric(coords$imagerow)
  coords$imagecol <- as.numeric(coords$imagecol)
  
  # Create Seurat object
  seu <- CreateSeuratObject(counts = t(counts))  # Transpose for Seurat (cells x genes)
  
  # Add spatial coordinates to metadata
  seu$row <- coords$imagerow
  seu$col <- coords$imagecol
  
  return(seu)
}

# Load all samples
seuList <- list()

for (i in seq(1, n_files, by = 2)) {
  sample_idx <- (i + 1) / 2
  counts_file <- args[i]
  coords_file <- args[i + 1]
  
  seu <- create_seurat_from_csv(counts_file, coords_file)
  seuList[[sample_idx]] <- seu
}

# Create PRECAST object
set.seed(2023)
preobj <- CreatePRECASTObject(seuList = seuList, 
                             selectGenesMethod = "HVGs", 
                             gene.number = gene_number,
                             numCores_sparkx = num_cores_sparkx)

# Add adjacency matrix list
preobj <- AddAdjList(preobj, type = "fixed_number", platform = "Visium")

# Add parameter settings
preobj <- AddParSetting(preobj,
                       Sigma_equal = TRUE,
                       coreNum = num_cores,
                       maxIter = max_epochs,
                       verbose = TRUE)

# Run PRECAST algorithm
result <- PRECAST(preobj, K = K)

# Select best model
result <- SelectModel(result)

# Integrate spatial data
seuInt <- IntegrateSpaData(result, species = "Human")

# Extract embeddings
embeddings <- seuInt@reductions$PRECAST@cell.embeddings

# Extract cluster assignments
cluster_assignments <- unlist(result@resList$cluster)

# Save embeddings
embeddings_file <- file.path(output_dir, "precast_embeddings.csv")
write.csv(embeddings, embeddings_file, row.names = TRUE)

# Save cluster assignments
clusters_file <- file.path(output_dir, "precast_clusters.csv")
write.csv(data.frame(cluster = cluster_assignments), clusters_file, row.names = TRUE)

# Save model summary
summary_file <- file.path(output_dir, "precast_summary.txt")
summary_info <- c(
  paste("Number of samples:", length(seuList)),
  paste("Number of clusters (K):", K),
  paste("Number of genes:", gene_number),
  paste("Max epochs:", max_epochs),
  paste("Number of cores (PRECAST):", num_cores),
  paste("Number of cores (SPARK-X):", num_cores_sparkx),
  paste("Total cells:", sum(sapply(seuList, ncol))),
  paste("Embeddings dimensions:", paste(dim(embeddings), collapse = " x ")),
  paste("Cluster range:", min(cluster_assignments), "to", max(cluster_assignments))
)
writeLines(summary_info, summary_file)
