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
    "Hey {opponent}! I'm {me}, a happy little Rust chess duck. Have fun, and try !quack or !help!",
    "Waddle on in, {opponent}! I'm {me} and my flippers are all warmed up. Type !help or !quack anytime!",
    "Hi {opponent}, welcome to my pond! I'm {me}, I play normal chess (no rubber ducky), and !quack works in chat.",
    "Quack! Good to see you, {opponent}! I'm {me}, paddling over with a Rust NNUE engine. Try !help or !quack.",
    "Hello {opponent}! I'm {me}, calm on top of the pond and frantically paddling underneath. GLHF! (!help / !quack)",
    "Yay, a game! Hi {opponent}, I'm {me}. I promise not to drop a rubber duck on e4, and !help lists commands.",
    "Splash! Hey {opponent}, I'm {me} and I've got all my ducks in a row for this one. Type !quack or !help!",
    "Howdy {opponent}! You're playing {me}, a chess duck fueled by Rust and wishful thinking. Try !quack!",
    "Nice to meet you on the board, {opponent}! I'm {me}. Hope we play a wild one, and !help shows chat commands.",
    "Oh sweet, a challenger! Hey {opponent}, I'm {me}. Toss me a !quack anytime if you want a silly duck fact!",
)

PLAYER_GOODBYES_WIN: tuple[str, ...] = (
    "GG {opponent}! That was a super fun match, thanks for paddling across the board with me!",
    "Good game, {opponent}! You really kept my flippers busy on that one. Rematch anytime!",
    "Thanks for the game, {opponent}! Happy little victory waddle over here, hope we play again soon!",
    "Well played, {opponent}! You made me work for every breadcrumb there. GG!",
    "What a fun game, {opponent}! Thanks for hanging out at the pond with me, challenge me again whenever!",
    "GG {opponent}, quack! Always happy to run it back whenever you want a rematch.",
)

PLAYER_GOODBYES_LOSS: tuple[str, ...] = (
    "GG {opponent}! You totally out-quacked me on that one, awesome win!",
    "Well played, {opponent}! My feathers are officially ruffled. Nice win!",
    "Whoa, nice game {opponent}! I'm waddling back to the pond to figure out what hit me. GG!",
    "You got me fair and square, {opponent}! Tip of the beak to you, that was great play!",
    "Haha, ouch! Congrats on the win, {opponent}, you really cooked this duck today!",
    "GG {opponent}! Hats off to you, I'll bring extra breadcrumbs for our rematch!",
)

PLAYER_GOODBYES_DRAW: tuple[str, ...] = (
    "GG {opponent}! We split the breadcrumbs right down the middle on that one!",
    "What a close one, {opponent}! Half a point each, and I'm always down for a tiebreaker!",
    "Good game, {opponent}! Neither of us was giving up an inch of the pond there. Nice draw!",
    "Draw! Great game, {opponent}, we practically split the whole loaf on that one!",
    "Well played, {opponent}! Dead even at the finish line, rematch anytime if you want to settle it!",
    "Fun draw, {opponent}! We shared the pond and shared the point, thanks for playing!",
)

PLAYER_GOODBYES_FALLBACK: tuple[str, ...] = (
    "No worries at all, {opponent}! I'll be bobbing around the pond whenever you feel like playing!",
    "Catch you next time, {opponent}! Feel free to toss me another challenge whenever you're free!",
    "All good, {opponent}! I'll just be over here snacking on breadcrumbs till next time!",
    "See you around on Lichess, {opponent}! Quack at me anytime if you want to play later.",
    "Maybe next time, {opponent}! My pond is always open whenever you're up for a game!",
)

PLAYER_GOODBYE_POOLS: dict[str, tuple[str, ...]] = {
    "win": PLAYER_GOODBYES_WIN,
    "loss": PLAYER_GOODBYES_LOSS,
    "draw": PLAYER_GOODBYES_DRAW,
    "fallback": PLAYER_GOODBYES_FALLBACK,
}

SPECTATOR_HELLOS: tuple[str, ...] = (
    "Hey spectators! Pull up a chair by the pond for {me} vs {opponent}! Try !eval or !quack.",
    "Welcome to the pond rail, everyone! Watching {me} vs {opponent}? Type !eval for my score or !quack for fun!",
    "Hi everyone! Grab some snacks for {me} vs {opponent}! Both !eval and !quack work in here.",
    "Quack! Happy to have company for {me} vs {opponent}! Use !eval to peek at my search, or !quack for a duck bit.",
    "Ooh, spectators! Welcome to {me} vs {opponent}! Toss in !eval for live search info or !quack anytime.",
    "Hello railbirds! Thanks for swinging by {me} vs {opponent}! Try !eval to see what I'm thinking, or !quack.",
)

SPECTATOR_GOODBYES: tuple[str, ...] = (
    "Thanks for hanging out by the pond for {me} vs {opponent}! Catch you in the next game!",
    "GG everyone! Thanks for cheering from the rail during {me} vs {opponent}!",
    "All done with {me} vs {opponent}! Appreciate you stopping by, see you next match!",
    "And that's game for {me} vs {opponent}! Quack, and have an awesome rest of your day!",
    "Pieces packed up and feathers smoothed! Thanks for watching {me} vs {opponent}, everyone!",
    "Waddling off to the next board! Thanks for watching {me} vs {opponent}, see you soon!",
)

QUACK_RESPONSES: tuple[str, ...] = (
    "Fun fact: despite my name, I play normal chess! No rubber ducky sneaking onto e4 to block your queen today.",
    "I'm written in Rust and judge positions with a baked-in NNUE neural net. Pretty fancy for a pond bird!",
    "A duck waddles up to a chessboard and asks the arbiter: got any passed pawns?",
    "Calm on top of the water, frantically paddling through Lazy SMP alpha-beta search underneath!",
    "Under the hood I run a SIMD SCReLU network with Finny tables so my little flippers stay fast!",
    "Every update has to win an SPRT match against older me before I'm allowed back on Lichess. Tough crowd!",
    "Breadcrumbs are great and all, don't get me wrong, but have you ever tasted a fresh centipawn?",
    "Mallards can sleep with one eye open, and I keep pondering on during your turn for basically the same reason!",
    "I keep a transposition table in memory so I don't keep staring at the exact same board twice. My duck brain needs help!",
    "My hot search loop runs in Rust with zero heap allocations, which is nerd-speak for very speedy paddling!",
    "Down to 7 pieces on the board I phone a friend (Lichess's online tablebase) so I don't fumble the endgame!",
    "Psst, spectators! You can type !eval to peek at my current search score and depth. No peeking at my snacks though!",
    "Quack! Friendly reminder to drink some water and definitely don't hang your queen!",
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
