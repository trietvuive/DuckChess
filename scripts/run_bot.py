#!/usr/bin/env python3
"""Fail-safe lichess-bot launcher adding randomized duck-themed chat and !quack."""

from __future__ import annotations

from collections import defaultdict
import logging
import os
import random
import runpy
import sys
from typing import Any

logger = logging.getLogger(__name__)

# Curated, sporty, wholesome duck-themed message pools (Lichess-compliant).
PLAYER_HELLOS: tuple[str, ...] = (
    "Quack! Hi {opponent}, I'm {me} — a Rust + NNUE chess duck. Good luck! Try !help or !quack.",
    "Waddle on in, {opponent}! {me} is warmed up and ready for a great game. Type !help or !quack anytime!",
    "Hey {opponent}! {me} here, paddling in from the Rust pond. Have fun — try !quack or !help!",
    "Hello {opponent}! I'm {me}. Calm above the water, calculating furiously underneath. GLHF! (!help / !quack)",
    "Quack quack, {opponent}! {me} reporting to the board. Wishing you a sharp game! Type !help for commands.",
    "Hi {opponent}! {me} is fluffing its feathers for this match. Good luck and have fun! (!quack)",
    "Welcome to the pond, {opponent}! {me} here — powered by Rust, NNUE, and bread crumbs. GLHF! Try !help.",
    "Greetings, {opponent}! {me} has all its ducks in a row. Let's play a fun one! (!help / !quack)",
    "Hey there, {opponent}! {me} here — may our moves be crisp and our blunders be few. Try !quack!",
    "Quack! Ready when you are, {opponent}. {me} wishes you a great game! Type !help for commands.",
)

PLAYER_GOODBYES_WIN: tuple[str, ...] = (
    "Good game, {opponent}! Tough fight — thanks for playing {me}!",
    "GG, {opponent}! That was a fun battle across the pond. Rematch anytime!",
    "Well played, {opponent}! {me} managed to squeak this one out — thanks for the game!",
    "Thanks for the game, {opponent}! You kept {me}'s flippers paddling hard. GG!",
    "GG WP, {opponent}! Great sportsmanship — hope to see you back at the pond soon!",
    "Quack! Good game, {opponent}! Thanks for a sharp match with {me}!",
)

PLAYER_GOODBYES_LOSS: tuple[str, ...] = (
    "Well played, {opponent}! You outplayed this duck fair and square. GG!",
    "GG, {opponent}! Hats off — {me} is flying back to the pond to study that one!",
    "Great game, {opponent}! You ruffled {me}'s feathers nicely. Congrats on the win!",
    "Tip of the beak to you, {opponent}! That was crisp play. Thanks for the game!",
    "GG WP, {opponent}! {me} got out-quacked today — rematch anytime!",
    "Bravo, {opponent}! Strong play against {me}. Thanks for the fun match!",
)

PLAYER_GOODBYES_DRAW: tuple[str, ...] = (
    "Good game, {opponent}! A fair split of the breadcrumbs — honor is shared!",
    "GG, {opponent}! Neither side would budge. A hard-fought draw with {me}!",
    "Quack! Evenly matched, {opponent}! {me} enjoyed sharing the pond on that draw!",
    "Well played, {opponent}! Dead even from start to finish — rematch anytime?",
    "GG WP, {opponent}! Half a point each and plenty of good chess. Thanks for playing!",
    "Nice game, {opponent}! {me} and you split the loaf right down the middle. GG!",
)

PLAYER_GOODBYES_FALLBACK: tuple[str, ...] = (
    "Thanks for stopping by the pond, {opponent}! See you next game!",
    "Good game, {opponent}! Thanks for playing with {me}. Quack!",
    "Thanks for the match, {opponent}! Feel free to challenge {me} again anytime!",
    "Quack! Catch you next time on the board, {opponent}!",
    "Thanks for playing, {opponent}! {me} will be swimming right here for a rematch.",
)

PLAYER_GOODBYE_POOLS: dict[str, tuple[str, ...]] = {
    "win": PLAYER_GOODBYES_WIN,
    "loss": PLAYER_GOODBYES_LOSS,
    "draw": PLAYER_GOODBYES_DRAW,
    "fallback": PLAYER_GOODBYES_FALLBACK,
}

SPECTATOR_HELLOS: tuple[str, ...] = (
    "Quack! Welcome spectators! {me} is in action — try !eval for engine stats or !quack for a duck fact!",
    "Hi spectators! Pull up a chair by the pond and watch {me} vs {opponent}. Try !eval or !quack!",
    "Welcome to the rail! {me} is a Rust + NNUE chess engine. Type !eval to peek at the search or !quack for fun!",
    "Quack quack, spectators! Grab some popcorn for {me} vs {opponent} — !eval and !quack are live!",
    "Hey railbirds! Thanks for watching {me} play {opponent}. Use !eval for live eval or !quack to say hi!",
    "Welcome, everyone! {me} is paddling hard in this one — try !eval for search stats, !quack for duck lore, or !help!",
)

SPECTATOR_GOODBYES: tuple[str, ...] = (
    "Thanks for watching {me} vs {opponent}! See you at the pond next game!",
    "That's a wrap! Thanks for spectating {me} — quack!",
    "Hope you enjoyed the show! Thanks for cheering from the rail!",
    "GG everyone! Thanks for tuning in to watch {me} play!",
    "Feathers smoothed and pieces packed up — thanks for spectating!",
    "Quack! Thanks for watching {me} in action. Catch you next match!",
)

QUACK_RESPONSES: tuple[str, ...] = (
    "Quack! Fun fact: despite the name, DuckChess plays standard chess — no rubber duck blocking your squares today!",
    "Quack quack! DuckChess is written in Rust and evaluates positions with an embedded NNUE neural network.",
    "Calm on the surface, paddling millions of nodes per second underneath. Quack!",
    "Quack! DuckChess uses Lazy SMP alpha-beta search, SIMD-accelerated SCReLU NNUE, and Finny tables.",
    "A duck walks up to a chessboard and asks: 'Got any passed pawns?' Quack!",
    "Quack! Every DuckChess upgrade is battle-tested with SPRT before taking flight on Lichess.",
    "Waddle, calculate, repeat! Ducks have waterproof feathers — and DuckChess has a transposition table.",
    "Quack! Did you know mallards can sleep with one eye open? DuckChess keeps one eye on the clock with pondering!",
    "Breadcrumbs are nice, but DuckChess prefers tasty centipawns. Quack!",
    "Quack! DuckChess runs zero-allocation hot search loops in Rust so its flippers never miss a beat.",
    "No fowl play here — just clean standard chess, one quack at a time!",
    "Quack! Tip: spectators can type !eval to peek at my live search evaluation and depth.",
)

HELP_REPLY: str = (
    "Supported commands: !wait (wait a minute for my first move), !name, "
    "!eval (or any text starting with !eval), !queue, !quack"
)

_DRAW_STATUSES = frozenset({"draw", "stalemate", "outoftime"})


def ensure_lichess_bot_on_path() -> None:
    """Ensure the current working directory (when containing lichess-bot's lib/) is on sys.path."""
    cwd = os.getcwd()
    if os.path.isdir(os.path.join(cwd, "lib")) and cwd not in sys.path:
        sys.path.insert(0, cwd)


def build_keyword_map(game: Any) -> defaultdict[str, str]:
    """Build a safe format_map dict with {me} and {opponent} from a lichess-bot Game."""
    me_obj = getattr(game, "me", None)
    opp_obj = getattr(game, "opponent", None)
    me_name = getattr(me_obj, "name", None) or getattr(game, "username", None) or "DuckChess"
    opp_name = getattr(opp_obj, "name", None) or "opponent"
    return defaultdict(str, me=str(me_name), opponent=str(opp_name))


def is_game_finished(game: Any) -> bool:
    """Return True if the game state indicates the game is no longer in progress."""
    state = getattr(game, "state", None)
    if not isinstance(state, dict):
        return False
    status = state.get("status")
    if status is None:
        return False
    status_str = str(status).strip().lower()
    return bool(status_str) and status_str != "started"


def determine_outcome(game: Any) -> str:
    """Classify the finished game outcome as 'win', 'loss', 'draw', or 'fallback'."""
    try:
        state = getattr(game, "state", None)
        if not isinstance(state, dict):
            return "fallback"

        raw_winner = state.get("winner")
        winner = str(raw_winner).strip().lower() if raw_winner is not None else ""

        raw_status = state.get("status")
        status = str(raw_status).strip().lower() if raw_status is not None else ""

        my_color = getattr(game, "my_color", None)
        if isinstance(my_color, str):
            my_color = my_color.strip().lower()
        if my_color not in ("white", "black"):
            is_white = getattr(game, "is_white", None)
            if isinstance(is_white, bool):
                my_color = "white" if is_white else "black"

        if winner in ("white", "black") and my_color in ("white", "black"):
            return "win" if winner == my_color else "loss"

        if status in _DRAW_STATUSES:
            return "draw"
    except Exception:
        return "fallback"

    return "fallback"


def pick_greeting(
    room: str,
    game: Any,
    *,
    is_goodbye: bool | None = None,
    rng: random.Random | None = None,
) -> str | None:
    """Select and format a randomized duck-themed greeting for the given room and game state.

    Returns None if the room is not 'player' or 'spectator'.
    """
    chooser = rng if rng is not None else random
    finished = is_game_finished(game) if is_goodbye is None else is_goodbye

    if room == "player":
        if finished:
            outcome = determine_outcome(game)
            pool = PLAYER_GOODBYE_POOLS.get(outcome, PLAYER_GOODBYES_FALLBACK)
        else:
            pool = PLAYER_HELLOS
    elif room == "spectator":
        pool = SPECTATOR_GOODBYES if finished else SPECTATOR_HELLOS
    else:
        return None

    template = chooser.choice(pool)
    return template.format_map(build_keyword_map(game))


def pick_quack(rng: random.Random | None = None) -> str:
    """Select a random duck quip or DuckChess fact for the !quack command."""
    chooser = rng if rng is not None else random
    return chooser.choice(QUACK_RESPONSES)


def patch_conversation_class(conversation_cls: type[Any]) -> bool:
    """Patch a lichess-bot Conversation class in place with randomized greetings and !quack.

    Idempotent and fail-safe: returns False without raising if expected hooks are missing.
    """
    if getattr(conversation_cls, "_duckchess_chat_patched", False):
        return True

    orig_send_message = getattr(conversation_cls, "send_message", None)
    orig_command = getattr(conversation_cls, "command", None)
    orig_send_reply = getattr(conversation_cls, "send_reply", None)
    if not (callable(orig_send_message) and callable(orig_command) and callable(orig_send_reply)):
        logger.warning(
            "DuckChess chat patch skipped: unexpected Conversation interface on %r",
            conversation_cls,
        )
        return False

    def duck_send_message(self: Any, room: str, message: str) -> None:
        if not message:
            return
        try:
            chosen = pick_greeting(room, getattr(self, "game", None))
            if chosen:
                orig_send_message(self, room, chosen)
                return
        except Exception as exc:
            logger.warning(
                "DuckChess greeting selection failed (%s); falling back to default message",
                exc,
            )
        orig_send_message(self, room, message)

    def duck_command(self: Any, line: Any, cmd: str) -> None:
        try:
            normalized = cmd.strip().lower() if isinstance(cmd, str) else ""
            if normalized == "quack":
                self.send_reply(line, pick_quack())
                return
            if normalized in ("commands", "help"):
                self.send_reply(line, HELP_REPLY)
                return
        except Exception as exc:
            logger.warning(
                "DuckChess command handler failed (%s); falling back to default handler",
                exc,
            )
        orig_command(self, line, cmd)

    conversation_cls.send_message = duck_send_message
    conversation_cls.command = duck_command
    conversation_cls._duckchess_chat_patched = True
    return True


def install_chat_patches() -> bool:
    """Import upstream lib.conversation.Conversation and apply DuckChess chat patches safely."""
    try:
        from lib import conversation as conv_mod

        conversation_cls = getattr(conv_mod, "Conversation", None)
        if conversation_cls is None:
            logger.warning(
                "DuckChess chat patch skipped: lib.conversation.Conversation not found"
            )
            return False
        return patch_conversation_class(conversation_cls)
    except Exception as exc:
        logger.warning(
            "DuckChess chat enhancements disabled; continuing with standard lichess-bot: %s",
            exc,
        )
        return False


def _fallback_run_lichess_bot() -> int:
    """Fallback launcher executing lichess-bot.py directly if lib.lichess_bot changed."""
    bot_script = os.path.join(os.getcwd(), "lichess-bot.py")
    if not os.path.isfile(bot_script):
        bot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lichess-bot.py")
    runpy.run_path(bot_script, run_name="__main__")
    return 0


def main() -> int:
    """Install DuckChess chat enhancements and launch lichess-bot."""
    ensure_lichess_bot_on_path()
    install_chat_patches()

    try:
        from lib.lichess_bot import start_program
    except Exception as exc:
        logger.warning(
            "Could not import lib.lichess_bot.start_program (%s); falling back to lichess-bot.py",
            exc,
        )
        return _fallback_run_lichess_bot()

    start_program()
    return 0


# lichess-bot calls multiprocessing.set_start_method("spawn") and plays games in Pool workers.
# Each spawned worker imports this entry script as "__mp_main__", so installing patches here
# guarantees every game worker process gets randomized greetings and !quack automatically.
if __name__ == "__mp_main__":
    ensure_lichess_bot_on_path()
    install_chat_patches()
elif __name__ == "__main__":
    raise SystemExit(main())
