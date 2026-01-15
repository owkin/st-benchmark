from scvi.external import SCVIVA

from st_benchmark.transforms.preprocessing_transforms.rnaseqpreprocessing_transform import (
    RnaSeqPreproTransform,
)


class ScVivaPreprocessing(RnaSeqPreproTransform):
    """
    Preprocessing for scVIVA.
    Filters for HVGs with Seuratv3. Then runs scVIVA preprocessing, returns necessary modalities.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def fit(self, train_dataset):
        super().fit(train_dataset)
        self.scviva = SCVIVA(train_dataset)

    def transform(self, batch):
        batch = super().transform(batch)
        batch = self.scviva.transform(batch)
        return batch
