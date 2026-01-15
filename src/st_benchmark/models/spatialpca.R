run_spatialPCA <- function(
    counts,
    xy_coords,
    pca_n_components,
    min_spots,
    n_top_genes,
    n_cores,
    min_features,
    bandwidthtype = "Silverman"
) {
    # Import packages
    cat("Loading required R packages...\n")
    library(SpatialPCA)
    library(ggplot2)
    library(Seurat)
    library(bluster)
    library(slingshot)

    # Create the SpatialPCA object using pre-selected genes
    # Skip SPARK gene selection since genes are already pre-selected
    cat("Creating SpatialPCA object...\n")
    cat(sprintf("Using %d genes, %d cores, min_spots=%d, min_features=%d, bandwidthtype=%s\n", 
                n_top_genes, n_cores, min_spots, min_features, bandwidthtype))
    spatialObject = CreateSpatialPCAObject(
        counts = counts,
        location = xy_coords,
        project = "SpatialPCA",
        gene.type = "spatial",
        sparkversion = "spark",
        numCores_spark = n_cores,
        gene.number = n_top_genes,
        customGenelist = rownames(counts),  # Use all pre-selected genes
        min.loctions = min_spots,
        min.features = min_features
    )
    cat("SpatialPCA object created successfully.\n")

    # Construct kernel matrix (runtime ~ 2 mins)
    n_spots = ncol(counts)
    
    # Use sparse kernel for large datasets to avoid memory/overflow issues
    use_sparse = n_spots > 50000
    
    if (use_sparse) {
        cat(sprintf("Using sparse kernel for large dataset (n_spots=%d)...\n", n_spots))
    }
    
    spatialObject = SpatialPCA_buildKernel(
        spatialObject,
        kerneltype = "gaussian",
        bandwidthtype = bandwidthtype,
        sparseKernel = use_sparse,
        sparseKernel_ncore = 1  # Use single core to avoid SIGPIPE errors
    )
    cat("Kernel matrix built successfully.\n")

    # Estimate loading matrix
    cat(sprintf("Estimating loading matrix with %d spatial PCs...\n", pca_n_components))
    spatialObject = SpatialPCA_EstimateLoading(spatialObject, fast=TRUE, SpatialPCnum=pca_n_components)
    cat("Loading matrix estimated successfully.\n")

    # Estimate spatial PCs
    cat("Estimating spatial PCs...\n")
    spatialObject = SpatialPCA_SpatialPCs(spatialObject, fast=FALSE)
    cat("Spatial PCs estimated successfully.\n")

    return(spatialObject)
}

# Parse arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop(
    'Not enough arguments\nUsage: Rscript spatialpca_direct.R counts_file, coords_file, pca_n_components, n_top_genes, n_cores, output_file [bandwidthtype]'
)

counts_file <- args[1]
coords_file <- args[2]
pca_n_components <- as.integer(args[3])
n_top_genes <- as.integer(args[4])
n_cores <- as.integer(args[5])
output_file <- args[6]
bandwidthtype <- if (length(args) >= 7) args[7] else "Silverman"

# Set default parameters
min_spots <- 20
min_features <- 20

# Load data directly from CSV files
cat("Loading data files...\n")
counts <- as.matrix(read.csv(counts_file, row.names = 1, check.names = FALSE))
coords <- as.matrix(read.csv(coords_file, row.names = 1, check.names = FALSE))

# Print data dimensions for debugging
cat(sprintf("Loaded counts: %d spots x %d genes\n", nrow(counts), ncol(counts)))
cat(sprintf("Loaded coords: %d spots x %d dimensions\n", nrow(coords), ncol(coords)))

# Ensure coordinates have correct column names
if (ncol(coords) >= 2) {
    colnames(coords) <- c('x_coord', 'y_coord')
} else {
    stop("Coordinates must have at least 2 columns (x, y)")
}

# Transpose counts to genes x spots (expected by SpatialPCA)
counts <- t(counts)
cat(sprintf("Transposed counts: %d genes x %d spots\n", nrow(counts), ncol(counts)))

# Run SpatialPCA
cat("\n=== Starting SpatialPCA analysis ===\n")
spatialObject <- run_spatialPCA(
    counts,
    coords,
    pca_n_components,
    min_spots,
    n_top_genes,
    n_cores,
    min_features,
    bandwidthtype
)

# Write embeddings to output file
cat(sprintf("\nWriting results to: %s\n", output_file))
write.table(t(spatialObject@SpatialPCs), output_file, sep = "\t", quote=F, row.names=T, col.names=F)
cat("Results written successfully.\n")
cat("\n=== SpatialPCA analysis completed successfully ===\n")
