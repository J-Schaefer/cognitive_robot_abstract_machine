"""
Command line entry point of the DAiSy cable recovery experiments::

    python -m experiments.daisy_cable_recovery replan --output <run> --recovery pan-turn
"""

from __future__ import annotations

from experiments.daisy_cable_recovery.command_line import run_from_command_line

if __name__ == "__main__":
    run_from_command_line()
