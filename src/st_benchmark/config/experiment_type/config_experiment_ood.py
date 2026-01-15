# """Experiment config: seed, data split method."""

# from ml_collections import config_dict

# from st_benchmark.constants import DATA_BATCH_KEY
# from st_benchmark.datasets.alignment_split import stratified_cross_val_split


# def set_experiment_config(config):
#     """Set experiment config."""
#     config.experiment = config_dict.ConfigDict()
#     config.experiment.seed = 12345
#     config.experiment.experiment_name = "fail"
#     config.experiment.save_trainer = False
#     config.experiment.save_transform = False
#     config.experiment.postprocessing_fn = None
#     config.experiment.data_split_method = config_dict.ConfigDict(
#         {
#             "_target_": stratified_cross_val_split,
#             "_partial_": True,
#             "n_splits": 3,
#             "n_repeats": 1,
#             "group_on": DATA_BATCH_KEY,
#             "stratify_on": None,
#             "seed": config.experiment.get_ref("seed") + 123,
#         }
#     )
