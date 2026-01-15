"""Data split function for data preparation."""

from typing import Sequence, Tuple

from loguru import logger
from st_benchmark.core import MultiDataset
from st_benchmark.core.validation.repeated_stratified_group_kfold import (
    repeated_stratified_group_kfold,
)

from st_benchmark.constants import DATA_BATCH_KEY


TrainIndices = Sequence[int]
ValidationIndices = Sequence[int]


def stratified_cross_val_split(
    full_dataset: MultiDataset,
    n_splits: int = 3,
    n_repeats: int = 1,
    group_on: str | None = None,
    stratify_on: str | None = None,
    seed: int = 123,
) -> Sequence[Tuple[TrainIndices, ValidationIndices]]:
    """Return train and validation indices.

    Parameters
    ----------
    full_dataset : MultiDataset
        Dataset containing all data
    n_splits : int
        Number of splits, by default 3
    n_repeats : int
        Number of repetitions, by default 1
    group_on: str
        Variable to group on, by default None
    stratify_on: str
        Variable to stratify on, by default None
    seed : int
        _description_, by default 123

    Returns
    -------
    Sequence[Tuple[TrainIndices, ValidationIndices]]
        _description_
    """
    train_and_validation_indices = []

    # Get cross-validation splits
    df_label = list(full_dataset.labels_dataframes.values())[0]

    groups = None
    if group_on is not None:
        assert group_on in df_label.columns
        groups = df_label[group_on]
    strats = None
    if stratify_on is not None:
        assert stratify_on in df_label.columns
        strats = df_label[stratify_on]

    split_generator = repeated_stratified_group_kfold(
        n=len(df_label),
        groups=groups,
        stratify_on=strats,
        n_splits=n_splits,
        n_repeats=n_repeats,
        seed=seed,
    )

    for _, (train_indices, val_indices) in enumerate(split_generator):
        train_and_validation_indices.append((train_indices, val_indices))

    get_and_log_fold_info(
        full_dataset=full_dataset,
        train_and_validation_indices=train_and_validation_indices,
    )
    return train_and_validation_indices


def identity_split(
    full_dataset: MultiDataset,
    n_splits: int = 3,
    n_repeats: int = 1,
) -> Sequence[Tuple[TrainIndices, ValidationIndices]]:
    """Return train and validation indices where both are the entire dataset.

    Parameters
    ----------
    full_dataset : MultiDataset
        Dataset containing all data
    n_splits : int
        Number of splits, by default 3
    n_repeats : int
        Number of repetitions, by default 1
    group_on: str
        Variable to group on, by default None
    stratify_on: str
        Variable to stratify on, by default None
    seed : int
        _description_, by default 123

    Returns
    -------
    Sequence[Tuple[TrainIndices, ValidationIndices]]
        Sequence of tuples where both train and validation indices are the entire dataset
    """
    train_and_validation_indices = []

    # Get the total number of samples
    df_label = list(full_dataset.labels_dataframes.values())[0]
    total_samples = len(df_label)

    # Create indices for the entire dataset
    all_indices = list(range(total_samples))

    # Create the specified number of splits, each with the entire dataset
    for _ in range(n_splits * n_repeats):
        train_and_validation_indices.append((all_indices, all_indices))

    get_and_log_fold_info(
        full_dataset=full_dataset,
        train_and_validation_indices=train_and_validation_indices,
    )
    return train_and_validation_indices


def stratified_cross_val_split_mix(
    full_dataset: MultiDataset,
    n_splits_ood: int = 3,
    n_splits_iid: int = 3,
    n_repeats: int = 1,
    key_ood: str | None = None,
    seed: int = 123,
) -> Sequence[Tuple[TrainIndices, ValidationIndices]]:
    """Return train and validation indices for ood and iid experiment.

    Parameters
    ----------
    full_dataset : MultiDataset
        Dataset containing all data
    n_splits_ood : int
        Number of splits in ood settings, by default 3
    n_splits_iid : int
        Number of splits in iid settings, by default 3
    n_repeats : int
        Number of repetitions, by default 1
    key_ood: str | None
        Variable to group on for the ood settings, by default None
    seed : int
        _description_, by default 123

    Returns
    -------
    Sequence[Tuple[TrainIndices, ValidationIndices]]
        _description_
    """
    train_and_validation_indices_ood = stratified_cross_val_split(
        full_dataset,
        n_splits_ood,
        n_repeats,
        group_on=key_ood,
        stratify_on=None,
        seed=seed,
    )

    train_and_validation_indices_iid = stratified_cross_val_split(
        full_dataset,
        n_splits_iid,
        n_repeats,
        group_on=None,
        stratify_on=key_ood,
        seed=seed,
    )

    train_and_validation_indices = (
        train_and_validation_indices_iid + train_and_validation_indices_ood  # type: ignore
    )

    return train_and_validation_indices


def stratified_cross_val_valiid_split(
    full_dataset: MultiDataset,
    n_splits_ood: int = 3,
    n_repeats: int = 1,
    ratio_iid: float = 0.1,
    key_ood: str | None = None,
    seed: int = 123,
) -> Sequence[Tuple[TrainIndices, ValidationIndices, ValidationIndices]]:
    """Return train, validation, validation_iid indices for ood experiment.

    Parameters
    ----------
    full_dataset : MultiDataset
        Dataset containing all data
    n_splits_ood : int
        Number of splits in ood settings, by default 3
    n_repeats : int
        Number of repetitions, by default 1
    ratio_iid: float
        ratio of data to separate to evaluate the iid setting
    key_ood: str | None
        Variable to group on for the ood settings, by default None
    seed : int
        _description_, by default 123

    Returns
    -------
    Sequence[Tuple[TrainIndices, ValidationIndices]]
        _description_
    """
    df_label = list(full_dataset.labels_dataframes.values())[0]
    groups = df_label[key_ood]

    # Perform another split on the remaining train data
    split_generator_ood = repeated_stratified_group_kfold(
        n=len(df_label),
        groups=groups,
        stratify_on=None,  # No stratification within the remaining data
        n_splits=n_splits_ood,
        n_repeats=n_repeats,
    )

    test_splits_iid = int(
        1 / ratio_iid
    )  # Adjusted to match the number of unique groups

    train_and_validation_indices = []
    for train_indices, val_indices_ood in split_generator_ood:
        # Create the split generator
        split_generator_iid = repeated_stratified_group_kfold(
            n=len(train_indices),
            groups=None,
            stratify_on=df_label[key_ood].iloc[train_indices],
            n_splits=test_splits_iid,
            n_repeats=1,
            seed=seed,
        )

        # Retrieve the first train/test split
        train_def_indices, val_indices_iid = next(split_generator_iid)

        # Adjust indices to match the original dataset
        adjusted_train_indices = train_indices[train_def_indices]
        adjusted_val_iid_indices = train_indices[val_indices_iid]
        train_and_validation_indices.append(
            (adjusted_train_indices, val_indices_ood, adjusted_val_iid_indices)
        )
    get_and_log_fold_info(
        full_dataset=full_dataset,
        train_and_validation_indices=train_and_validation_indices,
    )

    return train_and_validation_indices


def get_and_log_fold_info(
    full_dataset: MultiDataset,
    train_and_validation_indices: Sequence[Tuple[TrainIndices, ValidationIndices]]
    | Sequence[Tuple[TrainIndices, ValidationIndices, ValidationIndices]],
):
    """Log fold info with loguru.

    Parameters
    ----------
    full_dataset : Multidataset
        _description_
    train_and_validation_indices : outputs of other methods...
        _description_
    """
    for index_fold, fold_subset in enumerate(train_and_validation_indices):
        logger.info("Fold: " + str(index_fold))
        for index_subset, indices_subset in enumerate(fold_subset):
            subset = MultiDataset.get_subset(full_dataset, indices_subset)
            batches = subset.labels_dataframes["celltype"][DATA_BATCH_KEY].unique()

            logger.info(
                "Subset index: "
                + str(index_subset)
                + ".\nList batches in subset: "
                + str(batches)
                + ".\nLength subset: "
                + str(len(indices_subset))
            )
