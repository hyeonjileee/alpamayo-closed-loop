"""Command-line interface for the frozen Q2B04 release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .constants import DEFAULT_CHECKPOINTS, DEFAULT_SPLITS, MODEL_ID, PACKAGE_ROOT


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _doctor(_args: argparse.Namespace) -> None:
    import importlib.util
    from .q_policy import checkpoint_paths
    from .utils import load_json, sha256_file

    manifest_path = PACKAGE_ROOT / "provenance" / "manifest.json"
    manifest = load_json(manifest_path)
    checked, failures = 0, []
    for record in manifest.get("files", []):
        path = PACKAGE_ROOT / record["path"]
        checked += 1
        if not path.is_file():
            failures.append({"path": record["path"], "error": "missing"})
        elif sha256_file(path) != record["sha256"]:
            failures.append({"path": record["path"], "error": "sha256 mismatch"})
    q1 = checkpoint_paths(DEFAULT_CHECKPOINTS / "q1")
    q2 = checkpoint_paths(DEFAULT_CHECKPOINTS / "q2b04")
    report = {
        "status": "PASS" if not failures and len(q1) == len(q2) == 4 else "FAIL",
        "package_root": str(PACKAGE_ROOT),
        "manifest_files_checked": checked,
        "failures": failures,
        "q1_members": len(q1),
        "q2b04_members": len(q2),
        "optional_modules": {
            name: importlib.util.find_spec(name) is not None
            for name in ("alpamayo1_5", "tensorflow", "waymo_open_dataset")
        },
    }
    _print(report)
    if report["status"] != "PASS":
        raise SystemExit(1)


def _prepare(args: argparse.Namespace) -> None:
    from .data import prepare_from_split

    _print(prepare_from_split(args.waymo_root, args.scene_ids, args.output, split=args.split, overwrite=args.overwrite))


def _generate_coc(args: argparse.Namespace) -> None:
    from .coc import generate_directory

    _print(generate_directory(args.scenes, args.output, args.model_id, device=args.device, attention=args.attention, overwrite=args.overwrite, max_scenes=args.max_scenes))


def _capture(args: argparse.Namespace) -> None:
    from .capture import capture_directory

    _print(capture_directory(args.stage, args.scenes, args.coc, args.scene_ids, args.output, args.model_id, q1_dir=args.q1_dir, device=args.device, max_scenes=args.max_scenes))


def _train(args: argparse.Namespace) -> None:
    from .train import train_ensemble

    _print(train_ensemble(args.stage, args.d1, args.output, d2_path=args.d2, q1_dir=args.q1_dir, epochs=args.epochs, device=args.device))


def _check_replay(args: argparse.Namespace) -> None:
    from .train import validate_replay

    _print(validate_replay(args.replay, strict=not args.allow_partial))


def _evaluate(args: argparse.Namespace) -> None:
    from .evaluate import evaluate_directory

    _print(evaluate_directory(args.scenes, args.coc, args.scene_ids, args.output, args.checkpoints, args.model_id, device=args.device, seed=args.seed, max_scenes=args.max_scenes, overwrite=args.overwrite))


def _submit(args: argparse.Namespace) -> None:
    from .submission import create_submission
    from .utils import load_json

    _print(create_submission(args.results, args.frames, args.output, load_json(args.metadata)))


def _validate_submission(args: argparse.Namespace) -> None:
    from .submission import _frame_map, validate_submission

    expected = set(_frame_map(args.frames)) if args.frames else None
    _print(validate_submission(args.archive, expected_count=args.expected_count, expected_frames=expected, method_name=args.method_name))


def _view_transform_check(_args: argparse.Namespace) -> None:
    from .view_transform import coverage

    _print({"coverage_percent": coverage()})


def _common_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--device", default="cuda:0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="q2b04", description="Frozen Q2B04 Waymo E2E pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="verify bundled artifacts and optional runtime modules")
    doctor.set_defaults(func=_doctor)

    prepare = commands.add_parser("prepare", help="extract portable scene caches from Waymo E2E TFRecords")
    prepare.add_argument("--waymo-root", required=True, type=Path)
    prepare.add_argument("--split", choices=("val", "test"), default="val")
    prepare.add_argument("--scene-ids", type=Path, default=DEFAULT_SPLITS / "train120.txt")
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(func=_prepare)

    coc = commands.add_parser("generate-coc", help="generate external Qwen CoC plus native Alpamayo PPL")
    coc.add_argument("--scenes", required=True, type=Path)
    coc.add_argument("--output", required=True, type=Path)
    coc.add_argument("--attention", default=None, help="optional Transformers attention override")
    coc.add_argument("--max-scenes", type=int)
    coc.add_argument("--overwrite", action="store_true")
    _common_model(coc)
    coc.set_defaults(func=_generate_coc)

    capture = commands.add_parser("capture", help="collect D1 or D2 all-action replay")
    capture.add_argument("--stage", required=True, choices=("d1", "d2"))
    capture.add_argument("--scenes", required=True, type=Path)
    capture.add_argument("--coc", required=True, type=Path)
    capture.add_argument("--scene-ids", type=Path, default=DEFAULT_SPLITS / "train120.txt")
    capture.add_argument("--output", required=True, type=Path)
    capture.add_argument("--q1-dir", type=Path, default=DEFAULT_CHECKPOINTS / "q1")
    capture.add_argument("--max-scenes", type=int)
    _common_model(capture)
    capture.set_defaults(func=_capture)

    train = commands.add_parser("train", help="train the four-member Q1 or Q2B04 ensemble")
    train.add_argument("--stage", required=True, choices=("q1", "q2"))
    train.add_argument("--d1", required=True, type=Path)
    train.add_argument("--d2", type=Path)
    train.add_argument("--q1-dir", type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--epochs", type=int, default=180)
    train.add_argument("--device")
    train.set_defaults(func=_train)

    replay = commands.add_parser("check-replay", help="validate a D1/D2 replay contract")
    replay.add_argument("replay", type=Path)
    replay.add_argument("--allow-partial", action="store_true")
    replay.set_defaults(func=_check_replay)

    evaluate = commands.add_parser("evaluate", help="run Eval358 or test inference")
    evaluate.add_argument("--scenes", required=True, type=Path)
    evaluate.add_argument("--coc", required=True, type=Path)
    evaluate.add_argument("--scene-ids", type=Path, default=DEFAULT_SPLITS / "eval358.txt")
    evaluate.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS / "q2b04")
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--max-scenes", type=int)
    evaluate.add_argument("--overwrite", action="store_true")
    _common_model(evaluate)
    evaluate.set_defaults(func=_evaluate)

    submit = commands.add_parser("submit", help="build and validate the Waymo test archive")
    submit.add_argument("--results", required=True, type=Path)
    submit.add_argument("--frames", required=True, type=Path)
    submit.add_argument("--metadata", required=True, type=Path)
    submit.add_argument("--output", required=True, type=Path)
    submit.set_defaults(func=_submit)

    validate = commands.add_parser("validate-submission", help="strictly inspect a submission archive")
    validate.add_argument("archive", type=Path)
    validate.add_argument("--frames", type=Path)
    validate.add_argument("--expected-count", type=int, default=1505)
    validate.add_argument("--method-name")
    validate.set_defaults(func=_validate_submission)

    view = commands.add_parser("view-transform-check", help="build the final LUTs and report pixel coverage")
    view.set_defaults(func=_view_transform_check)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
