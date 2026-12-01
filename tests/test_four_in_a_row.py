"""Deterministic checks for the Phase G arena's move deadline."""

import unittest

from mcp.server.fastmcp.exceptions import ToolError

from tools.four_in_a_row.server import FourInARowEngine


class TurnDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.now_ns = 1_000_000_000_000
        self.arena = FourInARowEngine(clock=lambda: self.now_ns)
        self.start = self.arena.start_game(seed=42, turn_ms=1)

    def test_accepts_last_nanosecond_and_starts_next_turn(self):
        self.now_ns += 999_999
        move = self.arena.play_move(self.start["game_id"], self.start["turn_id"], 4)
        self.assertEqual(move["status"], "playing")
        self.assertEqual(move["turn_id"], 2)
        self.assertEqual(move["remaining_ms"], 1)
        self.assertAlmostEqual(move["last_move_elapsed_ms"], 0.999999)

    def test_read_and_stale_move_do_not_extend_deadline(self):
        game_id = self.start["game_id"]
        self.now_ns += 500_000
        self.assertEqual(self.arena.get_state(game_id)["status"], "playing")
        with self.assertRaises(ToolError):
            self.arena.play_move(game_id, self.start["turn_id"] + 1, 4)

        self.now_ns += 500_000
        move = self.arena.play_move(game_id, self.start["turn_id"], 4)
        self.assertEqual(move["status"], "timeout")
        self.assertEqual(move["last_move_elapsed_ms"], 1.0)
        self.assertEqual(move["board"], self.start["board"])
        self.assertEqual(move["history"], [])

    def test_invalid_move_forfeits_without_altering_board(self):
        move = self.arena.play_move(self.start["game_id"], self.start["turn_id"], 0)
        self.assertEqual(move["status"], "invalid_move")
        self.assertEqual(move["board"], self.start["board"])
        self.assertEqual(move["history"], [])


if __name__ == "__main__":
    unittest.main()
