"""Record built-in training presets using fixed experiment metadata."""

from dataclasses import replace
from pathlib import Path

from nerfstudio.configs.method_configs import method_configs


def describe_preset(name):
    config = replace(
        method_configs[name],
        output_dir=Path("runs"),
        experiment_name="scene",
        timestamp="fixed",
    )
    return {
        "method": config.method_name,
        "base_dir": config.get_base_dir().as_posix(),
        "checkpoint_dir": config.get_checkpoint_dir().as_posix(),
        "iterations": config.max_num_iterations,
        "save_every": config.steps_per_save,
        "eval_batch_every": config.steps_per_eval_batch,
        "eval_image_every": config.steps_per_eval_image,
        "eval_all_images_every": config.steps_per_eval_all_images,
        "mixed_precision": config.mixed_precision,
        "grad_scaler": config.use_grad_scaler,
        "save_only_latest": config.save_only_latest_checkpoint,
        "visualization": config.vis,
        "optimizer_groups": sorted(config.optimizers),
    }


def scenario_nerfacto_preset():
    return describe_preset("nerfacto")


def scenario_nerfacto_big_preset():
    return describe_preset("nerfacto-big")


def scenario_nerfacto_huge_preset():
    return describe_preset("nerfacto-huge")


def scenario_vanilla_nerf_preset():
    return describe_preset("vanilla-nerf")


def scenario_dnerf_preset():
    return describe_preset("dnerf")


def scenario_splatfacto_mcmc_preset():
    return describe_preset("splatfacto-mcmc")


def scenario_neus_preset():
    return describe_preset("neus")


def scenario_tensorf_preset():
    return describe_preset("tensorf")
