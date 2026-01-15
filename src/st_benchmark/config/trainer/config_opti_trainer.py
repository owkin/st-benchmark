# """Trainer config: trainer instantiation & preprocessing. TO DO: modify the config to have several trainer for the different models."""

# from ml_collections import config_dict

# from st_benchmark.trainer import optimised_trainer


# def set_trainer_config(config):
#     """Set trainer config.

#     Parameters
#     ----------
#     config : config_dict.ConfigDict
#         Config to update with trainer settings
#     """
#     config.trainer = config_dict.ConfigDict(
#         {
#             "_target_": optimised_trainer.OptimisedTrainer,
#             "_partial_": True,
#             "compute_metrics": True,
#             "distance_metric": "euclidean",
#             "save_aligned_space": False,
#             "plot_alignment": False,
#             "base_output_dir": config.base_output_dir,
#             "base_experiment_name": config.experiment.experiment_name,
#             "run_ray": False,
#             "compute_metrics_total": True,
#             "modality": config.modality,
#         }
#     )
