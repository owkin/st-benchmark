# """Data config: how to load data."""

# from ml_collections import config_dict

# from st_benchmark.datasets.mosaic_dataset import MosaicDataset


# def set_data_config(config):
#     """Set data config."""
#     config.data = config_dict.ConfigDict()
#     config.data.enabled_modalities = (
#         "rnaseq",
#         "metadata",
#     )
#     config.data.enabled_tasks = ("celltype",)
#     config.data.align_fn = None

#     mosaic_dataset = MosaicDataset(
#         cohorts=("CHUV", "UKER"), manual_annotations=True, celltype_level=4
#     )
#     # hccadataset = HumanCommonsCellAtlasDataset()
#     config.data.dataset = config_dict.ConfigDict(
#         {
#             # "tissue": hccadataset.tissue,
#             # "load_existing_data": hccadataset.load_existing_data,
#         }
#     )

#     config.data.labels_loading = config_dict.ConfigDict(
#         {
#             "celltype": {
#                 "_target_": mosaic_dataset.load_labels,
#             }
#         }
#     )
#     config.data.modalities_loading = config_dict.ConfigDict(
#         {
#             "rnaseq": {
#                 "_target_": mosaic_dataset.load_features,
#             },
#             "metadata": {
#                 "_target_": mosaic_dataset.load_labels,
#             },
#         }
#     )
