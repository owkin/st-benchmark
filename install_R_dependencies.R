#! /usr/bin/env Rscript
# Install R packages not available in conda

# Set CRAN mirror
options(repos = "https://cloud.r-project.org")

# Install devtools if not available
if (!require("devtools", quietly = TRUE)) {
    install.packages("devtools", dependencies = TRUE)
    library(devtools)
}

# Install BiocManager if not available and install bioconductor packages
if (!require("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager")
    library(BiocManager)
}

# Install bioconductor packages that may not be available via conda
bioc_packages <- c("batchelor", "slingshot", "scater", "genomeinfodbdata", 
                   "multtest", "bluster", "glmGamPoi")
for (pkg in bioc_packages) {
    if (!require(pkg, quietly = TRUE, character.only = TRUE)) {
        BiocManager::install(pkg, update = FALSE, ask = FALSE)
    }
}

# Install packages
install.packages(c("PRECAST"), dependencies = TRUE)

# Install SpatialPCA from GitHub
# install_github("shangll123/SpatialPCA")

# # Setup Jupyter kernel
# if (require("IRkernel", quietly = TRUE)) {
#     IRkernel::installspec()
# }