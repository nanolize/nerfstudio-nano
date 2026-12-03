"""Exercise the generation programs without downloading model weights."""

import runpy
import sys
from pathlib import Path

import pytest
import torch

PROGRAMS = (
    ("nerfstudio/generative/deepfloyd.py", "test_deepfloyd.png"),
    ("nerfstudio/generative/stable_diffusion.py", "test_sd.png"),
)


@pytest.fixture
def missing_diffusers():
    """Make the optional dependency unavailable and restore its import state afterward."""
    was_loaded = "diffusers" in sys.modules
    original_module = sys.modules.get("diffusers")
    # Python treats a None module-cache entry as an unavailable import, even if installed.
    sys.modules["diffusers"] = None
    try:
        yield
    finally:
        if was_loaded:
            sys.modules["diffusers"] = original_module
        else:
            del sys.modules["diffusers"]


def run_program(program, arguments):
    original_arguments = sys.argv
    try:
        sys.argv = [program, *arguments]
        with torch.random.fork_rng(devices=[]):
            runpy.run_path(program, run_name="__main__")
    finally:
        sys.argv = original_arguments


@pytest.mark.parametrize(("program", "default_path"), PROGRAMS)
def test_help_lists_required_prompt_and_generation_defaults(program, default_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        run_program(program, ["--help"])
    assert stopped.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.splitlines()[0] == f"usage: {Path(program).name} [-h] [OPTIONS]"
    option_text = " ".join(
        " ".join(line.strip("│ ").split()) for line in captured.out.splitlines() if line.startswith("│")
    )
    assert option_text == (
        "-h, --help show this help message and exit "
        "--prompt STR The prompt to use. (required) "
        "--negative STR The negative prompt to use. (default: '') "
        "--seed INT The random seed to use. (default: 0) "
        "--steps INT The number of steps to use. (default: 50) "
        f"--save-path PATH The path to save the image to. (default: {default_path})"
    )


@pytest.mark.parametrize("program", [item[0] for item in PROGRAMS])
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "The following arguments are required: --prompt"),
        (["--prompt"], "expected 1 argument"),
        (
            ["--prompt", "a cube", "--steps", "many"],
            "Error parsing --steps: invalid literal for int() with base 10: 'many'",
        ),
        (["--prompt", "a cube", "--seed", "no"], "Error parsing --seed: invalid literal for int() with base 10: 'no'"),
        (["--prompt", "a cube", "--guidance-scale", "7.5"], "Unrecognized options: --guidance-scale"),
    ],
)
def test_invalid_cli_arguments(program, arguments, message, capsys):
    with pytest.raises(SystemExit) as stopped:
        run_program(program, arguments)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


@pytest.mark.parametrize("program", [item[0] for item in PROGRAMS])
@pytest.mark.parametrize(
    "arguments",
    [
        ["--prompt", "a red cube"],
        ["--prompt", ""],
        ["--prompt", "a cube", "--negative", "blur", "--seed", "-9223372036854775808", "--steps", "0"],
        ["--prompt", "a cube", "--negative", "", "--seed", "18446744073709551615", "--steps", "1"],
    ],
)
def test_missing_optional_packages_report_installation_on_repeated_calls(
    program, arguments, capsys, tmp_path, missing_diffusers
):
    destination = tmp_path / "generated image.png"
    for _ in range(2):
        with pytest.raises(SystemExit) as stopped:
            run_program(program, [*arguments, "--save-path", str(destination)])
        assert stopped.value.code == 1
        captured = capsys.readouterr()
        assert captured.err == ""
        assert captured.out.splitlines() == [
            "Missing Stable Diffusion packages.",
            "Install using pip install nerfstudio[gen]",
            "or pip install -e .[gen] if installing from source.",
        ]
        assert not destination.exists()

    # A failed generation must not prevent a later invocation from showing help.
    with pytest.raises(SystemExit) as stopped:
        run_program(program, ["--help"])
    assert stopped.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith(f"usage: {Path(program).name} [-h] [OPTIONS]\n")
