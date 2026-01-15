"""Utility function to select only protein coding genes."""

from pathlib import Path
from typing import List, Sequence

import pandas as pd

path = Path(__file__).parent / "protein_coding_genes_data"


def select_protein_coding_genes(genes: Sequence[str]) -> List[str]:
    """Return the intersection between the given list of genes and protein coding genes.

    Parameters
    ----------
    genes : Sequence[str]
        List of genes to be filtered down to protein coding genes. Can be either ENSEMBL
        IDs or gene symbols, determined by majority.
        If ENSEMBL IDs, the version number is removed before comparison.

    Returns
    -------
    List[str]
        List of protein coding genes in the intersection with `genes`.
    """
    # Check if majority of gene names are ENSEMBL IDs
    if sum(str(s).startswith("ENSG") for s in genes) / len(genes) > 0.5:
        protein_coding_genes = set(pd.read_csv(path / "ensembl.csv.gz").iloc[:, 0])
        # Remove ENSG version from ENSEMBL IDs
        genes = [gene for gene in genes if gene.split(".")[0] in protein_coding_genes]
    else:
        # Assume symbol names
        protein_coding_genes = pd.read_csv(path / "symbol.csv.gz").iloc[:, 0]
        genes = list(set(genes) & set(protein_coding_genes))

    assert len(genes) > 0, "No protein coding genes detected"
    return genes
