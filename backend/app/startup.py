# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""How config.py treats a wrong setting. Normally it ends the process with one line. app/doctor.py sets `report` before it
imports the settings: config.py then puts every problem in that list and carries on."""
from pathlib import Path

REFUSING = "voice-bench: refusing to start: "
report: list[str] | None = None
scratch = Path()  # with `report`: the folder for files a start would write to DATA_DIR
