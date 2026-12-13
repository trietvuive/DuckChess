#!/usr/bin/env python3
"""Generate or update a lichess-bot config.yml with randomized greetings and optional env overrides."""

from __future__ import annotations

import argparse
import os
import random
import stat
import sys
import tempfile
import yaml

PLACEHOLDER_TOKENS = {"", "SET_VIA_ENV", "lip_your_token_here", "REPLACE_ME"}

UCI_INT_OVERRIDES = (
    ("DUCKCHESS_THREADS", "Threads", 1),
    ("DUCKCHESS_HASH", "Hash", 1),
    ("DUCKCHESS_MOVE_OVERHEAD", "Move Overhead", 0),
)

HELLOS = [
    "Hi! I'm {me}. Can you beat a duck at chess? Quack!",
    "Hello from {me}! Let's see what you've got, {opponent}.",
    "{me} reporting for duty. Prepare to be outplayed... or not. Good luck!",
    "Quack quack! {me} here. No take-backs! Well, maybe some.",
    "Hey {opponent}! I'm {me}, a Rust-powered chess engine. Let's go!",
    "{me} has entered the pond. Ready to play, {opponent}?",
    "Beep boop. I'm {me}. I think in centipawns. Good luck, {opponent}!",
    "Hi {opponent}! {me} here. May the best silicon win.",
]

GOODBYES = [
    "Good game, {opponent}! Thanks for playing!",
    "GG! That was fun. Rematch anytime!",
    "Thanks for the game, {opponent}! Quack!",
    "Well played! See you next time, {opponent}.",
    "Good game! {me} needs a nap now.",
    "GG WP! Hope you had fun, {opponent}!",
]

HELLOS_SPEC = [
    "Hi spectators! I'm {me}, a UCI engine written in Rust. Enjoy the show!",
    "Welcome! {me} here. Grab some popcorn!",
    "Hey there! Thanks for watching {me} play.",
    "Quack! Thanks for tuning in to watch {me}.",
]

GOODBYES_SPEC = [
    "Thanks for watching!",
    "Hope you enjoyed the game! See you next time.",
    "Thanks for spectating! Quack!",
    "That's all folks! Thanks for watching.",
]


def apply_uci_env_overrides(cfg: dict) -> str | None:
    """Apply optional DUCKCHESS_* integer env overrides to engine.uci_options.

    Returns an error message string on invalid input, or None on success.
    """
    pending: list[tuple[str, int]] = []
    for env_name, option_name, min_value in UCI_INT_OVERRIDES:
        raw = os.environ.get(env_name)
        if raw is None or raw.strip() == "":
            continue
        try:
            value = int(raw.strip())
        except ValueError:
            return f"Error: environment variable {env_name} must be an integer (got {raw!r})."
        if value < min_value:
            return (
                f"Error: environment variable {env_name} must be >= {min_value} "
                f"(got {value})."
            )
        pending.append((option_name, value))

    if pending:
        engine_cfg = cfg.setdefault("engine", {})
        if not isinstance(engine_cfg, dict):
            return "Error: 'engine' section in config template must be a mapping."
        uci_options = engine_cfg.setdefault("uci_options", {})
        if not isinstance(uci_options, dict):
            return "Error: 'engine.uci_options' section in config template must be a mapping."
        for option_name, value in pending:
            uci_options[option_name] = value

    return None


def write_yaml_atomic(output_path: str, cfg: dict, restrict_mode: bool) -> None:
    """Atomically write YAML config to output_path via a same-directory temporary file."""
    abs_output = os.path.abspath(output_path)
    out_dir = os.path.dirname(abs_output) or "."

    existing_mode: int | None = None
    if not restrict_mode:
        try:
            existing_mode = stat.S_IMODE(os.stat(abs_output).st_mode)
        except OSError:
            existing_mode = None

    fd, tmp_path = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=out_dir)
    fd_closed = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd_closed = True
            yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())

        target_mode = (stat.S_IRUSR | stat.S_IWUSR) if restrict_mode else existing_mode
        if target_mode is not None:
            try:
                os.chmod(tmp_path, target_mode)
            except OSError:
                pass

        os.replace(tmp_path, abs_output)
    except BaseException:
        if not fd_closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, help="Input YAML config path")
    parser.add_argument("--output", required=True, help="Output YAML config path")
    parser.add_argument(
        "--token-env",
        default=None,
        help="Environment variable name supplying the Lichess API token (required if specified)",
    )
    args = parser.parse_args()

    with open(args.template, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        print("Error: config template root must be a YAML mapping.", file=sys.stderr)
        return 1

    if args.token_env is not None:
        token = os.environ.get(args.token_env, "").strip()
        if token in PLACEHOLDER_TOKENS:
            print(
                f"Error: environment variable {args.token_env} must be set to a valid Lichess API token.",
                file=sys.stderr,
            )
            return 1
        cfg["token"] = token

    override_err = apply_uci_env_overrides(cfg)
    if override_err is not None:
        print(override_err, file=sys.stderr)
        return 1

    cfg["greeting"] = {
        "hello": random.choice(HELLOS),
        "goodbye": random.choice(GOODBYES),
        "hello_spectators": random.choice(HELLOS_SPEC),
        "goodbye_spectators": random.choice(GOODBYES_SPEC),
    }

    write_yaml_atomic(args.output, cfg, restrict_mode=(args.token_env is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
