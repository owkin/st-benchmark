"""Computes highly variable genes with prior biological knowledge."""

# mypy: disable-error-code="attr-defined, var-annotated"

from collections import defaultdict
from typing import Sequence, Union

import pandas as pd
import tqdm
from loguru import logger
from scipy import sparse
from sklearn.preprocessing import StandardScaler


def read_gmt(file_path: str):
    """Read a GMT file and return a DataFrame.

    Parameters
    ----------
    file_path : str
        Path to the GMT file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['Gene Set Name', 'Description', 'Genes'] where 'Genes' is a list of genes in each gene set.
    """
    gene_sets = []

    with open(file_path, "r") as file:
        for line in file:
            parts = line.strip().split("\t")
            gene_set_name = parts[0]
            description = parts[1]
            genes = parts[2:]
            gene_sets.append([gene_set_name, description, genes])

    # Create DataFrame
    df = pd.DataFrame(gene_sets, columns=["Gene Set Name", "Description", "Genes"])
    return df


def map_genes_to_pathways(genes_list: list, dataframe: pd.DataFrame):
    """Map a list of genes to their corresponding pathways.

    Parameters
    ----------
    genes_list : list of str
        List of gene names to map.
    dataframe : pd.DataFrame
        DataFrame with gene sets and their corresponding genes.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['gene', 'pathway'] mapping each gene to its pathway.
    """
    # Create a dictionary to map each gene to its pathway
    gene_to_pathway = defaultdict(list)

    # Fill the dictionary with genes and their corresponding pathways
    for _, row in dataframe.iterrows():
        for gene in row["Genes"]:
            gene_to_pathway[gene].append(row["Gene Set Name"])

    # Initialize the results dictionary
    results = {"gene": [], "pathway": []}
    # Iterate over each gene in the list with tqdm for progress indication
    for gene in tqdm.tqdm(genes_list, desc="Mapping genes to pathways"):
        if gene in gene_to_pathway.keys():
            results["gene"].append(gene)
            results["pathway"].append(gene_to_pathway[gene])
        else:
            results["gene"].append(gene)
            results["pathway"].append(None)

    # Create the result dataframe
    result_df = pd.DataFrame(results)
    result_df.set_index("gene", inplace=True)

    return result_df


def compute_relevant_pathways(
    df_genes_and_pathways: pd.DataFrame, minimal_gene_count: int = 10
):
    """Compute relevant pathways by filtering based on a minimum gene count.

    Parameters
    ----------
    df_genes_and_pathways : pd.DataFrame
        DataFrame with columns ['gene', 'pathway'].
    minimal_gene_count : int, optional (default=10)
        Minimum number of genes required in a pathway to be considered relevant.

    Returns
    -------
    list of str
        List of relevant pathways.
    """
    # Split the pathways into separate rows
    df_exploded = df_genes_and_pathways.explode("pathway")

    # Count the occurrences of each pathway
    pathway_counts = df_exploded["pathway"].value_counts()

    # Filter pathways based on the minimal gene count
    relevant_pathways = pathway_counts[
        pathway_counts >= minimal_gene_count
    ].index.tolist()

    return relevant_pathways


def compute_highly_variable_genes_biologically_informed(
    df_features: Union[pd.DataFrame, sparse.sparray],
    genes: Sequence[str],
    total_genes_to_keep: int,
    file_gmt_path: str,
    min_genes_per_pathway: int = 10,
    minimal_gene_counts_per_pathway: int = 10,
):
    """Compute a list of highly variable genes informed by biological pathways.

    Parameters
    ----------
    df_features : Union[pd.DataFrame, sparse.sparray]
        Gene expression counts.
    genes : Sequence[str]
        List of gene names.
    total_genes_to_keep : int
        Total number of highly variable genes to keep.
    file_gmt_path : str
        Path to the GMT file containing gene sets.
    min_genes_per_pathway : int, optional (default=10)
        Minimum number of genes to keep per pathway.
    minimal_gene_counts_per_pathway : int, optional (default=10)
        Minimum number of genes required in a pathway to be considered relevant.

    Returns
    -------
    pd.Index
        Index of selected highly variable genes.
    """
    list_genes = list(genes)

    # Read the GMT file
    df_pathway = read_gmt(file_gmt_path)

    genes_to_pathways = map_genes_to_pathways(list_genes, df_pathway)
    list_pathway = compute_relevant_pathways(
        genes_to_pathways, minimal_gene_count=minimal_gene_counts_per_pathway
    )

    logger.info(
        f"Number of pathways satisfying the size criterion: {len(list_pathway)}."
    )

    genes_to_pathways["pathway"] = genes_to_pathways["pathway"].apply(
        lambda x: x if x is not None else []
    )
    genes_to_pathways["pathway"] = genes_to_pathways["pathway"].apply(tuple)

    if sparse.issparse(df_features):
        scaler = StandardScaler(copy=False, with_mean=False)
        scaler.fit(df_features)
        variability = pd.Series(scaler.var_, index=genes)  #  type: ignore
    else:
        variability = df_features.var(axis=0)
    variability.name = "variability"
    df_genes = variability.reset_index()
    df_genes.rename(columns={"index": "gene_symbol"}, inplace=True)

    genes_to_pathways_bef_merge = (
        genes_to_pathways.reset_index()
        .rename(columns={"gene": "gene_symbol"})
        .drop_duplicates()
    )
    df_merged = df_genes.merge(
        genes_to_pathways_bef_merge, how="inner", on="gene_symbol"
    )

    def is_relevant_pathway(pathway_tuple):
        return any(pathway in list_pathway for pathway in pathway_tuple)

    # Apply the function to filter rows
    df_filtered_pathways = df_merged[df_merged["pathway"].apply(is_relevant_pathway)]
    # df_nopathway = df_merged[~df_merged["pathway"].apply(is_relevant_pathway)]

    # min_genes_per_pathway = min(
    #    min_genes_per_pathway, int(total_genes_to_keep / len(list_pathway))
    # )

    # Calculate the minimum number of genes to keep per pathway
    df_exploded = df_filtered_pathways.explode("pathway")
    pathway_counts = df_exploded["pathway"].value_counts()
    min_genes_per_pathway_dict = dict.fromkeys(list_pathway, min_genes_per_pathway)
    min_genes_per_pathway_dict = {
        k: min(v, pathway_counts.get(k, 0))
        for k, v in min_genes_per_pathway_dict.items()
    }

    # Function to get top variable genes per pathway
    def get_top_genes(group, min_count):
        return group.nlargest(min_count, "variability")

    # Apply the function to each pathway to get the minimum required genes
    selected_genes_df = df_exploded.groupby("pathway", group_keys=False).apply(
        lambda x: get_top_genes(x, min_genes_per_pathway_dict.get(x.name, 0))
    )
    selected_genes = selected_genes_df["gene_symbol"].drop_duplicates(keep="first")

    # Get remaining genes to fill up to total_genes_to_keep
    remaining_genes_to_select = total_genes_to_keep - len(selected_genes)
    if remaining_genes_to_select > 0:
        remaining_genes = df_filtered_pathways[
            ~df_filtered_pathways["gene_symbol"].isin(selected_genes)
        ]
        additional_genes_df = remaining_genes.nlargest(
            remaining_genes_to_select, "variability"
        )

        additional_genes = additional_genes_df["gene_symbol"].drop_duplicates()

        selected_genes = pd.concat([selected_genes, additional_genes])

        if total_genes_to_keep - len(selected_genes) > 0:
            print("Warning: Could not find enough genes to keep in the pathways.")
    else:
        selected_genes = selected_genes[:total_genes_to_keep]

    list_genes = selected_genes.values.tolist()

    df_genes_kept = df_filtered_pathways[
        df_filtered_pathways["gene_symbol"].isin(list_genes)
    ]

    df_genes_kept_exploded = df_genes_kept.explode("pathway")
    element_counts = df_genes_kept_exploded["pathway"].value_counts()
    elements_to_keep = element_counts[element_counts >= min_genes_per_pathway].index

    def filter_pathways(pathways):
        return tuple(element for element in pathways if element in elements_to_keep)

    df_genes_kept["pathway"] = df_genes_kept["pathway"].apply(filter_pathways)

    # Ensure no more than total_genes_to_keep genes are selected
    # final_genes = selected_genes.nlargest(total_genes_to_keep, "variability")["gene_symbol"].tolist()
    # print(f"Selected {len(pd.Series(final_genes).drop_duplicates())} genes.")
    # Filter the original DataFrame to keep only the selected genes
    # df_result = df_features[final_genes]
    list_genes = [gene for gene in genes if gene in list_genes]
    return pd.Index(list_genes)


def sparse_variance(sparse_df):
    """Compute variance for a sparse matrix."""
    sparse_matrix = (
        sparse_df.sparse.to_coo()
    )  # Convert to COO format for easier manipulation
    n = sparse_matrix.shape[0]  # Number of observations

    mean = sparse_matrix.mean(axis=0).A1  # Compute the mean for each column
    sq_diff = sparse_matrix.copy()
    sq_diff.data **= 2  # Square the non-zero elements
    sq_mean = sq_diff.mean(axis=0).A1  # Mean of squared differences

    variance = (sq_mean - mean**2) * (n / (n - 1))  # Unbiased variance formula

    return pd.Series(variance, index=sparse_df.columns)
