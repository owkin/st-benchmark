"""MNN-correct transformation."""

import numpy as np
import pandas as pd
import scipy.sparse
from inmoose.pycombat import pycombat_norm, pycombat_seq
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from st_benchmark.core import BaseTransform


class CombatTransform(BaseTransform):
    """ComBat transform.

    Aligns the batch distribution of the data using ComBat.


    Parameters
    ----------
    use_raw_counts : bool
        Whether to use raw counts or normalized counts for the alignment.
    anchor_origin : str | None
        Origin to use as reference for the alignment, by default None.
    modality : str
        The data modality to process (e.g. 'rnaseq', 'visium'), by default 'visium'

    Attributes
    ----------
    ref_batch : pd.DataFrame
        Reference data (train) to align to.
    metadata : pd.DataFrame
        Metadata dataframe.
    origin_col : int
        Column index of the origin in the metadata dataframe.
    origin_locs : Dict[str, np.ndarray[bool]]
        Dictionary with the locations of each origin in the reference dataframe.
    """

    def __init__(
        self,
        use_raw_counts: bool = True,
        anchor_origin: str | None = None,
        modality: str = "visium",
        DATA_BATCH_KEY: str = "sample_id",
    ) -> None:
        self.combat = pycombat_seq if use_raw_counts else pycombat_norm
        self.anchor_origin = anchor_origin
        self.modality = modality
        super().__init__()
        # Define attributes
        self.ref_batch: pd.DataFrame
        self.metadata: pd.DataFrame
        self.origin_col: int
        self.origin_locs: dict[str, np.ndarray]
        self.batch_key = DATA_BATCH_KEY

        # to check if there are losses for the plots
        self.do_plot_losses = False

    def fit(self, train_dataset: MultiDatasetSplit):  # pylint: disable=unused-argument
        """Save the train data for future corrections."""
        # Save the reference batch
        self.ref_batch = train_dataset.get_x(self.modality, True)

        # Save reference metadata
        self.metadata = train_dataset.features_dataframes["metadata"]
        # get metadata labels
        data_cols = list(self.metadata.columns)
        self.origin_col = data_cols.index(self.batch_key)
        self.origin_locs = {}
        for origin in np.unique(self.metadata[self.batch_key]):
            self.origin_locs[origin] = self.metadata[self.batch_key] == origin
        del train_dataset

    def transform(self, batch: types.Batch):
        """Transform by aligning to reference data with ComBat."""
        if self.modality in batch["features"]:
            x = batch["features"][self.modality]
            metadata = batch["features"]["metadata"]

            # Align with reference batch, origin by origin
            x_aligned = scipy.sparse.lil_matrix(x.shape)  # Initialize as sparse
            for origin in np.unique(metadata[:, self.origin_col]):
                logger.info("origin: ", origin)
                origin_locs = metadata[:, self.origin_col] == origin
                # Use as reference batch all train samples except those from the origin
                # TO MODIFY FOR OOD
                # if origin not in self.origin_locs.keys():
                #    for key, value in self.origin_locs.items():
                #        value = pd.concat((value, pd.Series()))
                #    self.origin_locs[origin] = self.metadata[self.batch_key] == origin

                x_reference = self.ref_batch[~self.origin_locs[origin]]
                # Convert pandas DataFrame to sparse array for consistent concatenation
                x_reference_sparse = scipy.sparse.csr_matrix(x_reference.values)
                x_combat = scipy.sparse.vstack([x_reference_sparse, x[origin_locs]])
                batch_combat = (
                    self.metadata.loc[~self.origin_locs[origin]][
                        self.batch_key
                    ].tolist()
                    + [origin] * x[origin_locs].shape[0]
                )

                # Convert to dense for combat since it expects dense arrays
                x_combat_dense = x_combat.toarray()
                x_combat_aligned = self.combat(
                    (
                        x_combat_dense.transpose().astype(int)
                        if self.combat == pycombat_seq
                        else x_combat_dense.transpose()
                    ),
                    batch_combat,
                    ref_batch=self.anchor_origin,
                ).transpose()

                # Extract aligned data for current origin and update x_aligned
                aligned_slice = x_combat_aligned[-x[origin_locs].shape[0] :]
                x_aligned[origin_locs] = aligned_slice

                # Clean up temporary dense arrays to free memory
                del x_combat_dense
                del x_combat_aligned

            # Convert sparse result to dense for output and clean up
            x_aligned_dense = x_aligned.toarray()
            batch["features"][f"{self.modality}_aligned"] = x_aligned_dense
            batch["feature_names"][f"{self.modality}_aligned"] = batch["feature_names"][
                self.modality
            ]

            # Clean up temporary objects to free memory
            del x_aligned
            del x_aligned_dense

        return batch
