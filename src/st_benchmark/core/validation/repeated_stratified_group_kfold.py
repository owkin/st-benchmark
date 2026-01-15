"""Provides a function for strafified group k-fold stratification.

Source: https://github.com/owkin/jeledouget-gists/blob/main/repeated_stratified_group_kfold.py
"""

from typing import Optional

import numpy as np
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold


def repeated_stratified_group_kfold(
    n: int,
    groups: Optional[np.ndarray] = None,
    stratify_on: Optional[np.ndarray] = None,
    n_splits: int = 5,
    n_repeats: int = 1,
    seed: int = 123,
):
    """Stratified Group K-Fold.

    Generate splits stratified on `stratify_on`, forcing patients within `groups` to
    belong to the same fold.

    The code assumes that the values in the stratify_on array, if given, are constant in each group. For instance,
    it can be used if there are several histology slides per patient, groups=patient_ids
    and stratify_on represents survival labels, which are the same for all slides of a single patient.

    Parameters
    ----------
    n: int
        number of elements
    groups : list, np.array (1D), pd.Series (optional)
        Group encoding (should be categorical).
        Elements of the same group will always find themselves in the same fold.
        Typical use is when several patients have several slides.
    stratify_on : list, np.array (1D), pd.Series (optional)
        Element stratification (should be categorical)
        Folds will be optimized to keep the proportion of this stratification variable within each fold.
        Usage examples: can be used to respect label balance in each fold, or to maintain cancer
        proportions in pan-cancer models.
        If given, the code assumes that the values of stratify_on are the same in each group.
    n_splits : int, optional
        number of splits in the cross validation, by default 5
    n_repeats : int, optional
        number of repetitions, by default 1
    seed : int, optional
        random seed, by default 123

    Returns
    -------
    cv_idx: list[tuple]
        n_repeats*n_splits tuples containing (train_indices, test_indices)
    """
    # groups: if not provided, affect each sample to a different group
    groups = np.array(groups) if groups is not None else np.array(range(n))
    # stratify
    if stratify_on is not None:
        stratify_on = np.array(stratify_on)
    else:
        stratify_on = np.zeros(n)
    # sklearn's splitting class
    SplittingClass = RepeatedStratifiedKFold if stratify_on is not None else RepeatedKFold
    # split on unique groups and then retrieve sample indices
    unique_groups, indices = np.unique(groups, return_index=True)
    rkf = SplittingClass(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    def degroup_idx(grp_idx):
        return np.where(np.isin(groups, unique_groups[grp_idx]))[0]

    split_gen = (
        (degroup_idx(train_idx_grp), degroup_idx(test_idx_grp))
        for train_idx_grp, test_idx_grp in rkf.split(indices, stratify_on[indices])
    )
    return split_gen
