"""Default method to align indices of multiple dataframes."""

from typing import Dict, Literal, Union

from loguru import logger
from pandas import DataFrame, merge

Modality = str
Task = str

FeaturesDataframes = Dict[Modality, DataFrame]
LabelsDataframes = Dict[Task, DataFrame]
Mergestrat = Union[Literal["left", "right", "outer", "inner"], Literal["cross"]]


def align_dataframes(
    *,
    features_dataframes: FeaturesDataframes,
    labels_dataframes: LabelsDataframes,
    index: str = "patient_id",
    merge_strat: Mergestrat = "inner",
    remove_duplicate: bool = True,
) -> tuple[FeaturesDataframes, LabelsDataframes]:
    """Align indices of several dataframes.

    Parameters
    ----------
    features_dataframes: FeaturesDataframes
        Dictionary of dataframes, containing features for each modality
    labels_dataframes: LabelsDataframes
        Dictionary of dataframes, containing labels for each task
    index: str
        Name of the index, that must be the same for all dataframes.
    merge_strat: Mergestrat
        merge strategy to use, as per pandas' merge (one of {'left', 'right', 'outer',
        'inner'}, default 'inner').
        Data modalities are merged one by one, in the order of the `ConfigDict`
        `modalities_loading` in `config.data`.
    remove_duplicate: bool
        whether to remove duplicates after merge (coming from patients with several
        slides or rnaseq couunts).

    Returns
    -------
    aligned_features_dataframes, aligned_labels_dataframes:
        Dataframes with aligned indices.
    """
    aligned_df = None

    # mapping from modalities to columns
    modality2cols = {}
    # mapping from tasks to columns
    task2cols = {}

    # align features dataframes and build modality2cols
    for modality in features_dataframes:
        assert index == features_dataframes[modality].index.name, (
            "index of "
            f"feature dataframe for modality {modality} not equal to parameter "
            f"`index_column` which is equal to `{index}`."
        )
        df = features_dataframes[modality]
        modality2cols[modality] = sorted(list(set(df.columns) - set([index])))
        if aligned_df is None:
            aligned_df = df
        else:
            n_rows_before_merge = aligned_df.shape[0]
            if not aligned_df.columns.intersection(df.columns).empty:
                logger.warning(
                    f"Found the same columns twice when merging the {modality} dataset"
                    f" : {aligned_df.columns.intersection(df.columns).values}. Columns"
                    " from the modality dataframe will be kept with the suffix"
                    f" _{modality}."
                )
            aligned_df = merge(
                aligned_df,
                df,
                how=merge_strat,
                left_on=index,
                right_on=index,
                suffixes=("", f"_{modality}"),
            )
            if aligned_df.shape[0] < n_rows_before_merge:
                logger.warning(
                    f"Dropped {n_rows_before_merge - aligned_df.shape[0]} samples when"
                    f" merging {modality}, from {n_rows_before_merge} to"
                    f" {aligned_df.shape[0]}."
                )
            if merge_strat != "inner" and aligned_df.shape[0] > df.shape[0]:
                logger.warning(
                    f"{aligned_df.isnull().any(axis=1).sum()} rows contain NaN after merging features {modality}."
                )

    assert aligned_df is not None
    # align labels dataframes (with the features) and build task2cols
    for task in labels_dataframes:
        assert index == labels_dataframes[task].index.name, (
            "index of label "
            f"dataframe for task {task} not equal to paramater `index_column` which "
            f"is equal to `{index}`."
        )
        df = labels_dataframes[task]
        task2cols[task] = sorted(list(set(df.columns) - set([index])))
        if not aligned_df.columns.intersection(df.columns).empty:
            logger.warning(
                "Found the same columns twice when merging the task dataset :"
                f" {aligned_df.columns.intersection(df.columns).values}. Columns from"
                f" the task dataframe will be kept with the suffix _{task}."
            )
        aligned_df = merge(
            aligned_df,
            df,
            how=merge_strat,
            left_on=index,
            right_on=index,
            suffixes=("", f"_{task}"),
        )
        if merge_strat != "inner" and aligned_df.shape[0] > df.shape[0]:
            logger.warning(f"{aligned_df.isnull().any(axis=1).sum()} rows contain NaN after merging task {task}.")

    # drop duplicates
    if remove_duplicate:
        aligned_df = aligned_df[~aligned_df.index.duplicated(keep="first")]

    # build aligned features dataframes
    aligned_features_dataframes = {}
    for modality, cols in modality2cols.items():
        aligned_features_dataframes[modality] = aligned_df[cols]

    # build aligned labels dataframes
    aligned_labels_dataframes = {}
    for task, cols in task2cols.items():
        aligned_labels_dataframes[task] = aligned_df[cols]

    return aligned_features_dataframes, aligned_labels_dataframes
