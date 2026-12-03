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

import runpy
import sys
from pathlib import Path

PROGRAM = Path(__file__).resolve().parents[3] / "nerfstudio/scripts/viewer/sync_viser_message_defs.py"


def scenario_message_sync_positional_output_filename():
    previous = sys.argv
    try:
        sys.argv = ["ns-dev-sync-viser-message-defs", "messages.ts"]
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = previous


def scenario_message_sync_unknown_short_option():
    previous = sys.argv
    try:
        sys.argv = ["ns-dev-sync-viser-message-defs", "-o", "messages.ts"]
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = previous
