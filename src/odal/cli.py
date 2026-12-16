"""Shared CLI helpers: YAML config + dotted overrides, and run provenance records."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def config_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-c", "--config", type=Path, required=True, help="YAML config file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a dotted config key, e.g. --set train.epochs=12 (value parsed as YAML)",
    )
    return parser


def load_config(path: Path, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(path.read_text())
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise SystemExit(f"--set {key}: {part!r} is not a config section")
            node = node[part]
        if leaf not in node:
            raise SystemExit(f"--set {key}: unknown key {leaf!r} (add it to the config file first)")
        node[leaf] = yaml.safe_load(raw)
    return cfg


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def write_invocation(
    out_dir: Path, args: argparse.Namespace, filename: str = "run_invocation.json"
) -> None:
    record = {
        "script": Path(sys.argv[0]).name,
        "argv": sys.argv[1:],
        "args": vars(args),
        "git": git_state(),
    }
    (out_dir / filename).write_text(json.dumps(record, indent=2, default=str))  # Paths


def init_wandb(cfg: dict, run_dir: Path, **kwargs) -> None:
    """Start the W&B run with the full resolved config and git state (not Ultralytics' own run);
    kwargs go to wandb.init (e.g. id and resume). Set WANDB_MODE=disabled for smoke runs."""
    import wandb  # heavy: only for the training CLIs

    wb = cfg["wandb"]
    wandb.init(
        project=wb["project"],
        group=wb["group"],
        name=wb["name"],
        config={**cfg, "git": git_state(), "run_dir": str(run_dir)},
        # W&B's local files go to local disk: it symlinks media files, which the outputs share
        # does not support (D32, D38); the run directory remains the record.
        dir=".cache",
        **kwargs,
    )
