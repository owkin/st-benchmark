#! /bin/bash

# Function to check if a command is available
command_exists() {
  command -v "$1" >/dev/null 2>&1
}

# Detect Miniforge directory
MINIFORGE_DIR="${HOME}/miniforge3"
if [ -z "${MINIFORGE_DIR}" ] && [ -d "${HOME}/miniforge3" ]; then
    MINIFORGE_DIR="${HOME}/miniforge3"
fi

# Determine package manager (mamba preferred, fallback to conda)
pkg_manager="conda"
if command_exists mamba; then
    pkg_manager="mamba"
elif [ -f "${MINIFORGE_DIR}/bin/mamba" ]; then
    echo "Using Miniforge mamba..."
    pkg_manager="${MINIFORGE_DIR}/bin/mamba"
    export PATH="${MINIFORGE_DIR}/bin:${PATH}"
fi

# Detect OS and set library path dynamically
OS=$(uname -s)
if [ -d "${MINIFORGE_DIR}/lib" ]; then
    if [ "$OS" = "Darwin" ]; then
        # macOS uses DYLD_LIBRARY_PATH (though it's often ignored in newer macOS versions)
        # For conda, we typically rely on conda's activation scripts, but set it anyway
        if [ -n "${DYLD_LIBRARY_PATH}" ]; then
            export DYLD_LIBRARY_PATH="${MINIFORGE_DIR}/lib:${DYLD_LIBRARY_PATH}"
        else
            export DYLD_LIBRARY_PATH="${MINIFORGE_DIR}/lib"
        fi
    else
        # Linux uses LD_LIBRARY_PATH
        if [ -n "${LD_LIBRARY_PATH}" ]; then
            export LD_LIBRARY_PATH="${MINIFORGE_DIR}/lib:${LD_LIBRARY_PATH}"
        else
            export LD_LIBRARY_PATH="${MINIFORGE_DIR}/lib"
        fi
    fi
fi

# Install R and basic dependencies via conda (bioconductor packages will be installed via R)
echo "Installing R and dependencies via conda/mamba..."
$pkg_manager install -y -c conda-forge -c bioconda \
    pcre2 rpy2 r-biocmanager r-irkernel r-mclust r-devtools "r-base>=4.3" r-rlang r-usethis \
    "r-fastmap>=1.1.1" libglib r-rcpparmadillo r-hdf5r r-cairo r-seurat r-ggplot2 r-dplyr \
    r-patchwork r-cowplot r-irlba r-scales r-ggpubr r-colorspace r-purrr r-pbapply r-ggthemes \
    r-mass r-matrix r-harmony || echo "Warning: Some packages may not be available, continuing..."

# Try to install bioconductor packages via conda (may not be available for all platforms)
echo "Attempting to install bioconductor packages via conda..."
$pkg_manager install -y -c conda-forge -c bioconda \
    bioconductor-scater bioconductor-genomeinfodbdata \
    bioconductor-multtest bioconductor-bluster bioconductor-glmGamPoi || \
    echo "Note: Some bioconductor packages not available via conda, will install via R's BiocManager"

# Install R dependencies
echo "Installing R dependencies..."

# Ensure Rscript is in PATH
if [ -f "${MINIFORGE_DIR}/bin/Rscript" ]; then
    export PATH="${MINIFORGE_DIR}/bin:${PATH}"
fi

LC_ALL=C.UTF-8 Rscript install_R_dependencies.R