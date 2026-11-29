"""
Review the trials of a recorded run: ``python -m experiments.trial_review <database>``.
"""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

from experiments.trial_review.viewer import TrialReviewWindow
from experiments.trial_review.world_view import restart_with_egl_rendering

# %% command line

if __name__ == "__main__":
    restart_with_egl_rendering()
    parser = ArgumentParser(description="Review the trials of a recorded run.")
    parser.add_argument(
        "database", type=Path, help="the trials.sqlite file of the run to review"
    )
    sys.exit(TrialReviewWindow.run_until_closed(parser.parse_args().database))
