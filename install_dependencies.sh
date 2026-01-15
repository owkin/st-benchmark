#! /bin/bash

# Function to check if a command is available
command_exists() {
  command -v "$1" >/dev/null 2>&1
}

# Determine package manager (mamba preferred, fallback to conda)
pkg_manager="conda"
if command_exists mamba; then
    pkg_manager="mamba"
elif [ -f "/home/owkin/miniforge3/bin/mamba" ]; then
    echo "Using Miniforge mamba..."
    pkg_manager="/home/owkin/miniforge3/bin/mamba"
fi


# Install system dependencies and R packages
$pkg_manager install -c conda-forge -c bioconda \
    pcre2 rpy2 r-biocmanager r-irkernel r-mclust r-devtools "r-base>=4.3" r-rlang r-usethis \
    "r-fastmap>=1.1.1" libglib r-rcpparmadillo r-hdf5r r-cairo r-seurat r-ggplot2 r-dplyr \
    r-patchwork r-cowplot r-irlba r-scales r-ggpubr r-colorspace r-purrr r-pbapply r-ggthemes \
    r-mass r-matrix r-harmony bioconductor-scater bioconductor-genomeinfodbdata \
    bioconductor-batchelor bioconductor-multtest bioconductor-bluster bioconductor-slingshot \
    bioconductor-glmGamPoi

# Install R dependencies
echo "Installing R dependencies..."

# Run R script with proper environment
# Set library path to use conda's libstdc++ to avoid CXXABI_1.3.15 errors
export LD_LIBRARY_PATH="/home/owkin/miniforge3/lib:$LD_LIBRARY_PATH"
LC_ALL=C.UTF-8 Rscript install_R_dependencies.R