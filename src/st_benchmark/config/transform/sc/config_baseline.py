"""Transform config: how to pre-process data, train representations etc."""

import os
from ml_collections import config_dict

from st_benchmark.constants import DATA_BATCH_KEY
from st_benchmark.transforms.CCLS_align_transform.pca_transform import PCATransform
from st_benchmark.transforms.postprocessing_transforms.mlp_transform import MLPPredictorTransform
from st_benchmark.transforms.preprocessing_transforms.rnaseqpreprocessing_transform import RnaSeqPreproTransform
from st_benchmark.transforms.transform_pipeline import train_pipeline_transforms


def set_transform_config(config):
    """Set transform config."""
    config.transform = config_dict.ConfigDict()
    config.transform.train_transform_fn = config_dict.ConfigDict(
        {
            "_target_": train_pipeline_transforms,
            "_partial_": True,
            "do_prediction": True,
            "do_preprocessing": True,
            "preprocessing": RnaSeqPreproTransform,
            "preprocessing_kwargs": {
                "max_genes": 3000,
                "scaling_method": "log",
                "filtering_method": "variance",
                "dataset_origin": ("metadata", DATA_BATCH_KEY),
                "protein_coding_only": False,
                "ranking_method": "normal",
                "preprocessing_kwargs": {
                    "min_genes_per_pathway": 5,
                },
                "path_ontology_information": os.getenv(
                    "GENE_ONTOLOGY_PATH",
                    "data/gene_ontology_C5_msigdb.gmt"
                ),
            },
            "alignment": PCATransform,
            "alignment_kwargs": {
                "n_components": 50,
            },
            "prediction": MLPPredictorTransform,
            "prediction_kwargs": {
                "model_kwargs": {
                    "hidden_layer_sizes": (24,),
                },
            },
        }
    )
    # config.transform.other_datasets = None
