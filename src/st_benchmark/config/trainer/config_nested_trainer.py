# """Trainer config: trainer instantiation & preprocessing. TO DO: modify the config to have several trainer for the different models."""

# from st_benchmark.core.nested_crossval_metatrainer import NestedCVMetaTrainer
# from ml_collections import config_dict

# from st_benchmark.config.experiment_type import config_experiment_iid
# from st_benchmark.config.ray.config_ray_baseline import config_ray_baseline
# from st_benchmark.config.trainer.config_opti_trainer import config_opti_trainer
# from st_benchmark.config.transform.sc import config_baseline


# def set_trainer_config(config):
#     """Set nested-trainer config."""
#     inner_config = config_dict.ConfigDict()
#     inner_config.base_output_dir = config.base_output_dir
#     inner_config.data = None
#     config_experiment_iid.set_experiment_config(inner_config)
#     inner_config.experiment.experiment_name = config.experiment.experiment_name
#     config_baseline.set_transform_config(inner_config)
#     config_opti_trainer.set_trainer_config(inner_config)
#     inner_config.trainer.run_ray = True
#     config_ray_baseline.set_ray_config(inner_config)

#     config.trainer = config_dict.ConfigDict(
#         {
#             "_target_": NestedCVMetaTrainer,
#             "_partial_": True,
#             "inner_config": inner_config,
#             "is_nested": True,
#             "metric": "test_cla_bal_acc",
#         }
#     )
