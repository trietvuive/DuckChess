#!/usr/bin/env python3
"""Generate or update a lichess-bot config.yml with randomized greetings and optional env token."""

import argparse
import os
import random
import stat
import sys
import yaml

PLACEHOLDER_TOKENS = {"", "SET_VIA_ENV", "lip_your_token_here"}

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

    if args.token_env is not None:
        token = os.environ.get(args.token_env, "").strip()
        if token in PLACEHOLDER_TOKENS:
            print(
                f"Error: environment variable {args.token_env} must be set to a valid Lichess API token.",
                file=sys.stderr,
            )
            return 1
        cfg["token"] = token

    cfg["greeting"] = {
        "hello": random.choice(HELLOS),
        "goodbye": random.choice(GOODBYES),
        "hello_spectators": random.choice(HELLOS_SPEC),
        "goodbye_spectators": random.choice(GOODBYES_SPEC),
    }

    with open(args.output, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

    if args.token_env is not None:
        try:
            os.chmod(args.output, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
