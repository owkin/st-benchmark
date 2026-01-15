#! /usr/bin/env Rscript
# Install R packages not available in conda

# Set CRAN mirror
options(repos = "https://cloud.r-project.org")

# Install packages
install.packages(c("PRECAST"), dependencies = TRUE)

# Install SpatialPCA from GitHub
library(devtools)
# install_github("shangll123/SpatialPCA")

# # Setup Jupyter kernel
# if (require("IRkernel", quietly = TRUE)) {
#     IRkernel::installspec()
# }