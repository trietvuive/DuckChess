#!/usr/bin/env python3
"""Unit tests for DuckChess bot chat enhancements (scripts/run_bot.py & configure_bot.py)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import random
import re
import string
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_bot  # noqa: E402


def make_game(
    *,
    me: str = "DuckChessEngine",
    opponent: str = "MagnusFan",
    is_white: bool = True,
    my_color: str | None = None,
    status: str = "started",
    winner: str | None = None,
) -> SimpleNamespace:
    state: dict[str, object] = {"status": status}
    if winner is not None:
        state["winner"] = winner
    resolved_color = my_color if my_color is not None else ("white" if is_white else "black")
    return SimpleNamespace(
        id="abcd1234",
        username=me,
        me=SimpleNamespace(name=me),
        opponent=SimpleNamespace(name=opponent),
        is_white=is_white,
        my_color=resolved_color,
        state=state,
    )


def make_fake_conversation_class() -> type:
    """Create a minimal Conversation double mirroring upstream lib.conversation.Conversation."""

    class FakeChatLine:
        def __init__(self, room: str, username: str, text: str) -> None:
            self.room = room
            self.username = username
            self.text = text

    class FakeConversation:
        command_prefix = "!"

        def __init__(self, game: SimpleNamespace) -> None:
            self.game = game
            self.sent: list[tuple[str, str]] = []
            self.orig_commands: list[str] = []

        def react(self, line: FakeChatLine) -> None:
            if line.text and line.text[0] == self.command_prefix:
                self.command(line, line.text[1:].lower())

        def command(self, line: FakeChatLine, cmd: str) -> None:
            self.orig_commands.append(cmd)
            if cmd in ("commands", "help"):
                self.send_reply(line, "upstream help")
            elif cmd == "name":
                self.send_reply(line, f"{self.game.me.name} running duck_chess")

        def send_reply(self, line: FakeChatLine, reply: str) -> None:
            self.sent.append((line.room, reply))

        def send_message(self, room: str, message: str) -> None:
            if message:
                self.send_reply(FakeChatLine(room, "", ""), message)

    FakeConversation.ChatLine = FakeChatLine  # type: ignore[attr-defined]
    return FakeConversation


class TestMessagePools(unittest.TestCase):
    def test_pool_sizes_and_placeholders(self) -> None:
        self.assertGreaterEqual(len(run_bot.PLAYER_HELLOS), 8)
        self.assertGreaterEqual(len(run_bot.PLAYER_GOODBYES_WIN), 5)
        self.assertGreaterEqual(len(run_bot.PLAYER_GOODBYES_LOSS), 5)
        self.assertGreaterEqual(len(run_bot.PLAYER_GOODBYES_DRAW), 5)
        self.assertGreaterEqual(len(run_bot.PLAYER_GOODBYES_FALLBACK), 4)
        self.assertGreaterEqual(len(run_bot.SPECTATOR_HELLOS), 5)
        self.assertGreaterEqual(len(run_bot.SPECTATOR_GOODBYES), 5)
        self.assertGreaterEqual(len(run_bot.QUACK_RESPONSES), 8)

        formatter = string.Formatter()
        all_pools = [
            run_bot.PLAYER_HELLOS,
            run_bot.PLAYER_GOODBYES_WIN,
            run_bot.PLAYER_GOODBYES_LOSS,
            run_bot.PLAYER_GOODBYES_DRAW,
            run_bot.PLAYER_GOODBYES_FALLBACK,
            run_bot.SPECTATOR_HELLOS,
            run_bot.SPECTATOR_GOODBYES,
            run_bot.QUACK_RESPONSES,
        ]
        sample_map = run_bot.build_keyword_map(make_game())
        for pool in all_pools:
            self.assertEqual(len(pool), len(set(pool)), "Pool contains duplicate messages")
            for msg in pool:
                self.assertTrue(msg.strip())
                self.assertFalse(
                    msg.startswith("!"),
                    f"Message must not start with '!': {msg!r}",
                )
                fields = {
                    field_name
                    for _, field_name, _, _ in formatter.parse(msg)
                    if field_name is not None
                }
                self.assertTrue(
                    fields <= {"me", "opponent"},
                    f"Unexpected placeholder(s) {fields} in {msg!r}",
                )
                rendered = msg.format_map(sample_map)
                self.assertNotIn("{", rendered)
                self.assertNotIn("}", rendered)

    def test_hello_command_hints(self) -> None:
        for msg in run_bot.PLAYER_HELLOS:
            self.assertIn("{opponent}", msg)
            self.assertIn("{me}", msg)
            self.assertTrue(
                "!help" in msg or "!quack" in msg,
                f"Player hello should mention !help or !quack: {msg!r}",
            )

        for msg in run_bot.SPECTATOR_HELLOS:
            self.assertIn("!eval", msg)
            self.assertIn("!quack", msg)

    def test_chat_length_and_declauding_style(self) -> None:
        long_sample = run_bot.build_keyword_map(
            make_game(me="DuckChessEngine", opponent="A_TwentyCharUsername")
        )
        all_run_bot_messages = [
            *run_bot.PLAYER_HELLOS,
            *run_bot.PLAYER_GOODBYES_WIN,
            *run_bot.PLAYER_GOODBYES_LOSS,
            *run_bot.PLAYER_GOODBYES_DRAW,
            *run_bot.PLAYER_GOODBYES_FALLBACK,
            *run_bot.SPECTATOR_HELLOS,
            *run_bot.SPECTATOR_GOODBYES,
            *run_bot.QUACK_RESPONSES,
            run_bot.HELP_REPLY,
        ]

        # Also inspect configure_bot.py pools without requiring PyYAML to be installed.
        cfg_tree = ast.parse((SCRIPTS_DIR / "configure_bot.py").read_text(encoding="utf-8"))
        cfg_pools: dict[str, list[str]] = {}
        for node in cfg_tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in (
                        "HELLOS",
                        "GOODBYES",
                        "HELLOS_SPEC",
                        "GOODBYES_SPEC",
                    ):
                        cfg_pools[target.id] = ast.literal_eval(node.value)
        self.assertEqual(set(cfg_pools), {"HELLOS", "GOODBYES", "HELLOS_SPEC", "GOODBYES_SPEC"})
        for pool_name, pool in cfg_pools.items():
            self.assertEqual(len(pool), len(set(pool)), f"Duplicate in configure_bot.{pool_name}")
            for msg in pool:
                self.assertNotIn(
                    "!quack",
                    msg.lower(),
                    f"Fallback config greeting must not advertise !quack: {msg!r}",
                )
        for msg in cfg_pools["HELLOS"]:
            self.assertIn("{opponent}", msg)
            self.assertIn("{me}", msg)
            self.assertIn("!help", msg)
        for msg in cfg_pools["HELLOS_SPEC"]:
            self.assertIn("!eval", msg)
            self.assertIn("!help", msg)

        # Also extract greeting strings from config.docker.yml.
        config_lines = (REPO_ROOT / "config.docker.yml").read_text(encoding="utf-8").splitlines()
        docker_greetings: list[str] = []
        in_greeting = False
        for line in config_lines:
            if line.strip() == "greeting:":
                in_greeting = True
                continue
            if in_greeting:
                if line and not line.startswith(" "):
                    break
                match = re.match(r'\s+\w+:\s*"(.*)"\s*$', line)
                if match:
                    docker_greetings.append(match.group(1))
        self.assertEqual(len(docker_greetings), 4)
        for msg in docker_greetings:
            self.assertNotIn(
                "!quack",
                msg.lower(),
                f"config.docker.yml fallback greeting must not advertise !quack: {msg!r}",
            )

        # Aborted/no-start fallbacks should never claim a game was played.
        for msg in run_bot.PLAYER_GOODBYES_FALLBACK:
            lowered_fb = msg.lower()
            for phrase in ("good game", "nice game", "great game", "well played", "thanks for playing"):
                self.assertNotIn(
                    phrase,
                    lowered_fb,
                    f"Aborted-game fallback should not say {phrase!r}: {msg!r}",
                )
            self.assertNotRegex(
                lowered_fb,
                r"\bgg\b",
                f"Aborted-game fallback should not say 'gg': {msg!r}",
            )

        forbidden_slop = (
            "rust + nnue",
            "rust, nnue, and",
            "battle-tested",
            "quack quack",
            "waddle, calculate, repeat",
            "that's a wrap",
            "hope you enjoyed the show",
        )
        all_messages = [
            *all_run_bot_messages,
            *(msg for pool in cfg_pools.values() for msg in pool),
            *docker_greetings,
        ]
        for msg in all_messages:
            rendered = msg.format_map(long_sample)
            self.assertLessEqual(
                len(rendered),
                140,
                f"Rendered message exceeds 140-char Lichess chat limit ({len(rendered)}): {rendered!r}",
            )
            self.assertNotIn("\u2014", msg, f"Avoid em-dash staging in chat: {msg!r}")
            self.assertNotIn("!!", msg, f"Avoid doubled exclamation marks in chat: {msg!r}")
            lowered = msg.lower()
            for phrase in forbidden_slop:
                self.assertNotIn(
                    phrase,
                    lowered,
                    f"Avoid AI slogan/cliche {phrase!r} in chat: {msg!r}",
                )
            without_commands = re.sub(r"![a-z]+\b", "", msg)
            self.assertLessEqual(
                without_commands.count("!"),
                2,
                f"Avoid stacked exclamation marks (>2) in chat: {msg!r}",
            )


class TestOutcomeAndGreetings(unittest.TestCase):
    def test_determine_outcome_matrix(self) -> None:
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="mate", winner="white")),
            "win",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="resign", winner="black")),
            "loss",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=False, status="mate", winner="black")),
            "win",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=False, status="outoftime", winner="white")),
            "loss",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="draw", winner=None)),
            "draw",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="stalemate", winner=None)),
            "draw",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="outoftime", winner=None)),
            "draw",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="aborted", winner=None)),
            "fallback",
        )
        self.assertEqual(
            run_bot.determine_outcome(make_game(is_white=True, status="noStart", winner=None)),
            "fallback",
        )
        # Works when only is_white is set (without my_color)
        game_no_color = SimpleNamespace(is_white=False, state={"status": "resign", "winner": "black"})
        self.assertEqual(run_bot.determine_outcome(game_no_color), "win")
        # Graceful fallback on malformed game object
        self.assertEqual(run_bot.determine_outcome(None), "fallback")

    def test_pick_greeting_randomization_and_substitution(self) -> None:
        rng = random.Random(42)
        game_start = make_game(me="DuckChessEngine", opponent="Alice", status="started")
        hellos = {run_bot.pick_greeting("player", game_start, rng=rng) for _ in range(40)}
        self.assertGreater(len(hellos), 3)
        for msg in hellos:
            assert msg is not None
            self.assertIn("DuckChessEngine", msg)
            self.assertIn("Alice", msg)

        spec_hellos = {run_bot.pick_greeting("spectator", game_start, rng=rng) for _ in range(40)}
        self.assertGreater(len(spec_hellos), 2)
        for msg in spec_hellos:
            assert msg is not None
            self.assertIn("!eval", msg)
            self.assertIn("!quack", msg)

        for outcome, status, winner in (
            ("win", "mate", "white"),
            ("loss", "resign", "black"),
            ("draw", "draw", None),
            ("fallback", "aborted", None),
        ):
            g = make_game(me="DuckChessEngine", opponent="Bob", is_white=True, status=status, winner=winner)
            expected = {
                t.format_map(run_bot.build_keyword_map(g))
                for t in run_bot.PLAYER_GOODBYE_POOLS[outcome]
            }
            observed = {run_bot.pick_greeting("player", g, rng=rng) for _ in range(40)}
            self.assertGreater(len(observed), 2)
            self.assertTrue(observed <= expected, f"Outcome {outcome} picked outside its pool")

        spec_bye_game = make_game(me="DuckChessEngine", opponent="Bob", status="mate", winner="white")
        expected_spec_byes = {
            t.format_map(run_bot.build_keyword_map(spec_bye_game))
            for t in run_bot.SPECTATOR_GOODBYES
        }
        observed_spec_byes = {
            run_bot.pick_greeting("spectator", spec_bye_game, rng=rng) for _ in range(40)
        }
        self.assertGreater(len(observed_spec_byes), 2)
        self.assertTrue(observed_spec_byes <= expected_spec_byes)
        self.assertIsNone(run_bot.pick_greeting("other_room", game_start, rng=rng))


class TestConversationPatching(unittest.TestCase):
    def test_patched_greetings_and_commands(self) -> None:
        conv_cls = make_fake_conversation_class()
        self.assertTrue(run_bot.patch_conversation_class(conv_cls))
        # Idempotent second call
        self.assertTrue(run_bot.patch_conversation_class(conv_cls))

        game = make_game(me="DuckChessEngine", opponent="Challenger", is_white=True, status="started")
        conv = conv_cls(game)
        chat_line_cls = conv_cls.ChatLine  # type: ignore[attr-defined]

        # Hello messages while started
        conv.send_message("player", "fallback hello")
        conv.send_message("spectator", "fallback spec hello")
        # Empty string stays suppressed (matches upstream behavior)
        conv.send_message("player", "")
        self.assertEqual(len(conv.sent), 2)
        self.assertEqual(conv.sent[0][0], "player")
        self.assertIn("Challenger", conv.sent[0][1])
        self.assertIn("DuckChessEngine", conv.sent[0][1])
        self.assertEqual(conv.sent[1][0], "spectator")
        self.assertIn("!eval", conv.sent[1][1])

        # Commands: !quack, !help, !commands, and pass-through !name
        conv.react(chat_line_cls("player", "Challenger", "!quack"))
        conv.react(chat_line_cls("spectator", "Viewer", "!QUACK "))
        conv.react(chat_line_cls("player", "Challenger", "!help"))
        conv.react(chat_line_cls("spectator", "Viewer", "!commands"))
        conv.react(chat_line_cls("player", "Challenger", "!name"))

        self.assertEqual(conv.sent[2][0], "player")
        self.assertIn(conv.sent[2][1], run_bot.QUACK_RESPONSES)
        self.assertEqual(conv.sent[3][0], "spectator")
        self.assertIn(conv.sent[3][1], run_bot.QUACK_RESPONSES)
        self.assertEqual(conv.sent[4], ("player", run_bot.HELP_REPLY))
        self.assertIn("!quack", conv.sent[4][1])
        self.assertEqual(conv.sent[5], ("spectator", run_bot.HELP_REPLY))
        self.assertEqual(conv.sent[6], ("player", "DuckChessEngine running duck_chess"))
        self.assertEqual(conv.orig_commands, ["name"])

        # Game ends with bot loss -> outcome-aware goodbye + spectator goodbye
        game.state = {"status": "resign", "winner": "black"}
        conv.send_message("player", "fallback goodbye")
        conv.send_message("spectator", "fallback spec goodbye")

        expected_losses = {
            t.format_map(run_bot.build_keyword_map(game))
            for t in run_bot.PLAYER_GOODBYES_LOSS
        }
        expected_spec_byes = {
            t.format_map(run_bot.build_keyword_map(game))
            for t in run_bot.SPECTATOR_GOODBYES
        }
        self.assertEqual(conv.sent[7][0], "player")
        self.assertIn(conv.sent[7][1], expected_losses)
        self.assertEqual(conv.sent[8][0], "spectator")
        self.assertIn(conv.sent[8][1], expected_spec_byes)

    def test_failsafe_on_incompatible_class(self) -> None:
        class BrokenConversation:
            pass

        with self.assertLogs(run_bot.logger, level="WARNING"):
            self.assertFalse(run_bot.patch_conversation_class(BrokenConversation))

    def test_spawn_worker_receives_chat_patches(self) -> None:
        """Verify multiprocessing 'spawn' workers auto-patch lib.conversation via __mp_main__."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            lib_dir = tmp / "lib"
            lib_dir.mkdir()
            (lib_dir / "__init__.py").write_text("", encoding="utf-8")
            (lib_dir / "conversation.py").write_text(
                (
                    "class ChatLine:\n"
                    "    def __init__(self, info):\n"
                    "        self.room = info['room']\n"
                    "        self.username = info['username']\n"
                    "        self.text = info['text']\n"
                    "class Conversation:\n"
                    "    def __init__(self, game):\n"
                    "        self.game = game\n"
                    "        self.replies = []\n"
                    "    def command(self, line, cmd):\n"
                    "        self.send_reply(line, 'orig:' + cmd)\n"
                    "    def send_reply(self, line, reply):\n"
                    "        self.replies.append((line.room, reply))\n"
                    "    def send_message(self, room, message):\n"
                    "        if message:\n"
                    "            self.send_reply(ChatLine({'room': room, 'username': '', 'text': ''}), message)\n"
                ),
                encoding="utf-8",
            )
            (lib_dir / "lichess_bot.py").write_text(
                (
                    "import multiprocessing\n"
                    "from types import SimpleNamespace\n"
                    "from lib.conversation import Conversation, ChatLine\n"
                    "def _worker(_):\n"
                    "    g = SimpleNamespace(\n"
                    "        username='DuckChessEngine',\n"
                    "        me=SimpleNamespace(name='DuckChessEngine'),\n"
                    "        opponent=SimpleNamespace(name='SpawnOpp'),\n"
                    "        is_white=True,\n"
                    "        my_color='white',\n"
                    "        state={'status': 'mate', 'winner': 'white'},\n"
                    "    )\n"
                    "    c = Conversation(g)\n"
                    "    c.command(ChatLine({'room': 'player', 'username': 'SpawnOpp', 'text': '!quack'}), 'quack')\n"
                    "    c.send_message('player', 'fallback')\n"
                    "    return getattr(Conversation, '_duckchess_chat_patched', False), c.replies\n"
                    "def start_program():\n"
                    "    multiprocessing.set_start_method('spawn')\n"
                    "    with multiprocessing.Pool(1) as pool:\n"
                    "        patched, replies = pool.apply(_worker, (None,))\n"
                    "    assert patched is True, 'Worker did not patch Conversation'\n"
                    "    assert len(replies) == 2, replies\n"
                    "    assert replies[0][1] != 'orig:quack', replies\n"
                    "    assert 'SpawnOpp' in replies[1][1], replies\n"
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "run_bot.py")],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")


class TestConfigRendering(unittest.TestCase):
    def test_config_docker_fallback_greetings(self) -> None:
        config_text = (REPO_ROOT / "config.docker.yml").read_text(encoding="utf-8")
        self.assertIn("{opponent}", config_text)
        self.assertIn("{me}", config_text)
        self.assertIn("!help", config_text)

    def test_configure_bot_renders_config_docker_yml(self) -> None:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("PyYAML not installed in host Python environment")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "config.yml"
            env = os.environ.copy()
            env["LICHESS_BOT_TOKEN"] = "lip_test_token_12345"
            env["DUCKCHESS_THREADS"] = "4"
            env["DUCKCHESS_HASH"] = "256"
            env["DUCKCHESS_MOVE_OVERHEAD"] = "150"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "configure_bot.py"),
                    "--template",
                    str(REPO_ROOT / "config.docker.yml"),
                    "--output",
                    str(out_path),
                    "--token-env",
                    "LICHESS_BOT_TOKEN",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rendered = yaml.safe_load(out_path.read_text(encoding="utf-8"))
            self.assertEqual(rendered["token"], "lip_test_token_12345")
            self.assertEqual(rendered["engine"]["uci_options"]["Threads"], 4)
            self.assertEqual(rendered["engine"]["uci_options"]["Hash"], 256)
            self.assertEqual(rendered["engine"]["uci_options"]["Move Overhead"], 150)
            greeting = rendered["greeting"]
            self.assertIsInstance(greeting, dict)
            for key in ("hello", "goodbye", "hello_spectators", "goodbye_spectators"):
                self.assertIsInstance(greeting[key], str)
                self.assertTrue(greeting[key].strip())


if __name__ == "__main__":
    unittest.main()
