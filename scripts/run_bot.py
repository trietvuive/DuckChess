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

# Randomized Lichess chat message pools for DuckChess.
PLAYER_HELLOS: tuple[str, ...] = (
    "Hi {opponent}, I'm {me}, a chess engine written in Rust. Good luck, and try !help or !quack.",
    "Hey {opponent}, welcome to a game with {me}. Regular chess here, no duck variant, and !help lists commands.",
    "Good luck, {opponent}. My name is {me}, a Rust bot with an NNUE eval, and !quack works in chat.",
    "Quack, {opponent}. {me} here and ready when you are, and you can type !quack or !help anytime.",
    "Hello {opponent}, hope we get a fun game. This is {me}, and !help shows the chat commands.",
    "Nice to play you, {opponent}. I'm {me}, and typing !quack prints a short note about how I work.",
    "Glad to get a match in, {opponent}. You're playing {me}; try !help or !quack whenever.",
    "Good to see you on the board, {opponent}. {me} is a small Rust engine, and !help lists what works here.",
    "Ready to play, {opponent}. Despite the name {me}, I play standard chess, and !quack works in chat.",
    "All set on my side, {opponent}. {me} here, you can run !help or !quack anytime.",
)

PLAYER_GOODBYES_WIN: tuple[str, ...] = (
    "Good game, {opponent}, thanks for playing.",
    "GG {opponent}, feel free to send another challenge anytime.",
    "Well played, {opponent}, hope to catch you for another match.",
    "Thanks for the game, {opponent}. Enjoy the rest of your day.",
    "Nice game, {opponent}, happy to run a rematch whenever you like.",
    "GG, {opponent}. Quack, and see you around on Lichess.",
)

PLAYER_GOODBYES_LOSS: tuple[str, ...] = (
    "Well played, {opponent}, you got me on that one.",
    "GG {opponent}, nice win. You had the better of it today.",
    "Congrats on the win, {opponent}, you outplayed the duck.",
    "You got me there, {opponent}, rematch anytime if you want.",
    "Nice win, {opponent}, well earned.",
    "Fair play, {opponent}, you took the full point.",
)

PLAYER_GOODBYES_DRAW: tuple[str, ...] = (
    "Good game, {opponent}, half a point each.",
    "Even match, {opponent}. Happy to play a tiebreaker anytime.",
    "GG {opponent}, we split the point on that one.",
    "Hard to separate us there, {opponent}, solid draw.",
    "A fair draw, {opponent}, thanks for the game.",
    "Split the breadcrumbs on that one, {opponent}, gg.",
)

PLAYER_GOODBYES_FALLBACK: tuple[str, ...] = (
    "Catch you next time, {opponent}.",
    "See you around on Lichess, {opponent}.",
    "Challenge me again later if you want a game, {opponent}.",
    "No worries, {opponent}, maybe we can get a game in another time.",
    "Quack, see you next time, {opponent}.",
)

PLAYER_GOODBYE_POOLS: dict[str, tuple[str, ...]] = {
    "win": PLAYER_GOODBYES_WIN,
    "loss": PLAYER_GOODBYES_LOSS,
    "draw": PLAYER_GOODBYES_DRAW,
    "fallback": PLAYER_GOODBYES_FALLBACK,
}

SPECTATOR_HELLOS: tuple[str, ...] = (
    "Hi spectators, {me} vs {opponent}. Type !eval for the engine score, or try !quack.",
    "Welcome to spectator chat for {me} vs {opponent}. Try !eval for search info or !quack.",
    "Hey everyone watching {me} vs {opponent}. Both !eval and !quack work in this chat.",
    "Spectators are welcome for {me} vs {opponent}. You can use !eval for live eval or !quack.",
    "{me} vs {opponent} is underway. Use !eval to check the evaluation, or !quack for an engine fact.",
    "Quack to everyone watching {me} vs {opponent}. Type !eval for search stats, or !quack for a duck fact.",
)

SPECTATOR_GOODBYES: tuple[str, ...] = (
    "Game over for {me} vs {opponent}, thanks for watching.",
    "That finishes {me} vs {opponent}. See you in the next game.",
    "Done for this one, appreciate everyone who watched.",
    "GG everyone, thanks for hanging out in spectator chat.",
    "All done here. Quack, and catch you next match.",
    "End of the game for {me} vs {opponent}, enjoy the rest of your day.",
)

QUACK_RESPONSES: tuple[str, ...] = (
    "Despite the name, I play standard chess, not the variant where a rubber duck blocks squares.",
    "I'm written in Rust and evaluate board positions with an embedded NNUE neural network.",
    "My search uses Lazy SMP and alpha-beta pruning, paired with a SIMD SCReLU network and Finny tables.",
    "A duck walks up to a chessboard and asks if you have any passed pawns.",
    "New versions have to pass an SPRT match against the previous build before going live on Lichess.",
    "I keep a transposition table in memory so I don't have to re-search positions I've already seen.",
    "Mallards can sleep with one eye open, and I keep pondering on during your turn for a similar reason.",
    "Breadcrumbs are fine, though I mostly care about centipawns.",
    "The hot search loop runs in Rust without heap allocations to keep node speed up.",
    "Quack. Standard chess only, even if the username says otherwise.",
    "Spectators can type !eval to check my current search evaluation and depth.",
    "Down to seven pieces on the board, I can query Lichess's online tablebase instead of guessing the endgame.",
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
