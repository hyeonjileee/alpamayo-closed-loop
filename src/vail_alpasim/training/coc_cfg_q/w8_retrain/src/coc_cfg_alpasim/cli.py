"""One fresh process per research stage, with a shared portable config file."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

COMMANDS = {
    "prepare": ("prepare_protocol", []),
    "validate-protocol": ("validate_protocol", []),
    "calibrate-reward": ("calibrate_reward", []),
    "freeze-d3": ("freeze_d3_q3_protocol", []),
    "freeze-d4": ("freeze_d4_q4_protocol", []),
    "evaluate-q1": ("evaluate_q1", []),
    "evaluate-q2": ("evaluate_q_policy", ["--stage", "q2"]),
    "evaluate-q3": ("evaluate_q_policy", ["--stage", "q3"]),
    "evaluate-q4": ("evaluate_q4_policy", ["--stage", "q4"]),
    "evaluate-fixed": ("evaluate_fixed_extremes", []),
    "analyze-q1": ("analyze_q1_evaluation", []),
    "analyze-q2": ("analyze_q_policy_evaluation", ["--stage", "q2"]),
    "analyze-q3": ("analyze_q_policy_evaluation", ["--stage", "q3"]),
    "analyze-q4": ("analyze_q4_evaluation", []),
    "analyze-fixed": ("analyze_fixed_extremes", []),
}
for _stage in range(1, 5):
    for _verb, _prefix in (("capture", "d"), ("train", "q"), ("validate", "d")):
        COMMANDS[f"{_verb}-{_prefix}{_stage}"] = (f"{_verb}_{_prefix}{_stage}", [])
    COMMANDS[f"validate-q{_stage}"] = (f"validate_q{_stage}", [])
    COMMANDS[f"analyze-validation-q{_stage}"] = (f"analyze_q{_stage}_validation", [])

# These historical scripts have no argparse; reject extras rather than silently
# ignoring --help or accidentally starting a stage.
NO_ARGUMENTS = {
    "prepare",
    "validate-protocol",
    "freeze-d3",
    "freeze-d4",
    "analyze-q1",
    "analyze-fixed",
    "analyze-validation-q1",
    "analyze-validation-q2",
    "analyze-validation-q3",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON config; paths relative to its location")
    parser.add_argument("command", choices=sorted([*COMMANDS, "verify-release"]))
    parser.add_argument("stage_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.config:
        os.environ["COC_CFG_CONFIG"] = str(args.config.expanduser().resolve())
    if args.command == "verify-release":
        if args.stage_args:
            parser.error("verify-release takes no extra arguments")
        from .release import verify_release

        verify_release()
        return
    if args.command in NO_ARGUMENTS and args.stage_args:
        if args.stage_args in (["--help"], ["-h"]):
            print(f"{args.command}: reads inputs from --config; no stage-specific arguments.")
            return
        parser.error(f"{args.command} takes no stage-specific arguments")
    module_name, preset = COMMANDS[args.command]
    if "--stage" in args.stage_args:
        parser.error("stage is selected by the command name")
    sys.argv = [f"coc-cfg-alpasim {args.command}", *preset, *args.stage_args]
    module = importlib.import_module(f".pipeline.{module_name}", package=__package__)
    module.main()
