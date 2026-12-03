"""Record the programs' errors just outside the random seed bounds."""

import runpy
import sys


def run_with_seed(program, seed, tmp_path):
    original_arguments = sys.argv
    try:
        sys.argv = [program, "--prompt", "a cube", "--seed", str(seed), "--save-path", str(tmp_path / "image.png")]
        runpy.run_path(program, run_name="__main__")
    finally:
        sys.argv = original_arguments


def scenario_deepfloyd_seed_below_minimum(tmp_path):
    return run_with_seed("nerfstudio/generative/deepfloyd.py", -9223372036854775809, tmp_path)


def scenario_deepfloyd_seed_above_maximum(tmp_path):
    return run_with_seed("nerfstudio/generative/deepfloyd.py", 18446744073709551616, tmp_path)


def scenario_stable_diffusion_seed_below_minimum(tmp_path):
    return run_with_seed("nerfstudio/generative/stable_diffusion.py", -9223372036854775809, tmp_path)


def scenario_stable_diffusion_seed_above_maximum(tmp_path):
    return run_with_seed("nerfstudio/generative/stable_diffusion.py", 18446744073709551616, tmp_path)
