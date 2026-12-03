# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import runpy
import sys
from pathlib import Path

import pytest

PROGRAM = Path(__file__).resolve().parents[3] / "nerfstudio/scripts/viewer/sync_viser_message_defs.py"


def run_message_sync(arguments):
    previous = sys.argv
    try:
        sys.argv = ["ns-dev-sync-viser-message-defs", *arguments]
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = previous


def plain_text(output):
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).replace("│", " ").split())


def test_message_sync_help_and_help_after_rejected_option(capsys):
    with pytest.raises(SystemExit) as result:
        run_message_sync(["--help"])
    assert result.value.code == 0
    captured = capsys.readouterr()
    output = plain_text(captured.out)
    assert "usage: sync_viser_message_defs.py [-h]" in output
    assert "Generate viser message definitions for TypeScript, by parsing Python dataclasses." in output
    assert "-h, --help show this help message and exit" in output
    assert re.findall(r"--[a-z][a-z.-]*", output) == ["--help"]
    assert captured.err == ""

    with pytest.raises(SystemExit) as result:
        run_message_sync(["--output", "messages.ts"])
    assert result.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Unrecognized options: --output" in plain_text(captured.err)
    assert "For full helptext, run sync_viser_message_defs.py --help" in plain_text(captured.err)

    with pytest.raises(SystemExit) as result:
        run_message_sync(["-h"])
    assert result.value.code == 0
    captured = capsys.readouterr()
    assert plain_text(captured.out) == output
    assert captured.err == ""
