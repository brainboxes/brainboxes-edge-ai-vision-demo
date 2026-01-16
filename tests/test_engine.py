# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo

import pytest
import sys
import os

# Add the parent directory to the path so we can import the modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bb_rps_engine import your_move_mr_puter, calculate_winner, set_game_config
import bb_rps_engine as engine


class TestCalculateWinner:
    """Tests for the calculate_winner function."""

    # Test all standard RPS combinations
    def test_rock_beats_scissors(self):
        assert calculate_winner("rock", "scissors") == "human"

    def test_rock_loses_to_paper(self):
        assert calculate_winner("rock", "paper") == "computer"

    def test_paper_beats_rock(self):
        assert calculate_winner("paper", "rock") == "human"

    def test_paper_loses_to_scissors(self):
        assert calculate_winner("paper", "scissors") == "computer"

    def test_scissors_beats_paper(self):
        assert calculate_winner("scissors", "paper") == "human"

    def test_scissors_loses_to_rock(self):
        assert calculate_winner("scissors", "rock") == "computer"

    # Test tie conditions
    def test_rock_tie(self):
        assert calculate_winner("rock", "rock") == "tie"

    def test_paper_tie(self):
        assert calculate_winner("paper", "paper") == "tie"

    def test_scissors_tie(self):
        assert calculate_winner("scissors", "scissors") == "tie"

    # Test special moves
    def test_none_returns_waiting(self):
        assert calculate_winner("none", "none") == "waiting"

    def test_swear_returns_computer_wins(self):
        assert calculate_winner("swear", "swear") == "computer"

    def test_bb400_returns_human_wins(self):
        assert calculate_winner("bb-400", "bb-400") == "human"


class TestYourMoveMrPuter:
    """Tests for the your_move_mr_puter function (computer move selection)."""

    # Test special moves are returned unchanged
    def test_none_returns_none(self):
        assert your_move_mr_puter("none") == "none"

    def test_swear_returns_swear(self):
        assert your_move_mr_puter("swear") == "swear"

    def test_bb400_returns_bb400(self):
        assert your_move_mr_puter("bb-400") == "bb-400"

    # Test random mode returns valid moves
    def test_random_mode_returns_valid_move(self):
        engine.game_mode = "random"
        for _ in range(100):  # Run multiple times since it's random
            result = your_move_mr_puter("rock")
            assert result in ["rock", "paper", "scissors"]

    # Test humanWin mode - computer should always lose
    def test_human_win_mode_rock(self):
        engine.game_mode = "humanWin"
        assert your_move_mr_puter("rock") == "scissors"

    def test_human_win_mode_paper(self):
        engine.game_mode = "humanWin"
        assert your_move_mr_puter("paper") == "rock"

    def test_human_win_mode_scissors(self):
        engine.game_mode = "humanWin"
        assert your_move_mr_puter("scissors") == "paper"

    # Test computerWin mode - computer should always win
    def test_computer_win_mode_rock(self):
        engine.game_mode = "computerWin"
        assert your_move_mr_puter("rock") == "paper"

    def test_computer_win_mode_paper(self):
        engine.game_mode = "computerWin"
        assert your_move_mr_puter("paper") == "scissors"

    def test_computer_win_mode_scissors(self):
        engine.game_mode = "computerWin"
        assert your_move_mr_puter("scissors") == "rock"


class TestSetGameConfig:
    """Tests for the set_game_config function."""

    def test_set_game_mode_random(self):
        set_game_config({"gameMode": "random"})
        assert engine.game_mode == "random"

    def test_set_game_mode_human_win(self):
        set_game_config({"gameMode": "humanWin"})
        assert engine.game_mode == "humanWin"

    def test_set_game_mode_computer_win(self):
        set_game_config({"gameMode": "computerWin"})
        assert engine.game_mode == "computerWin"

    def test_empty_config_does_not_change_mode(self):
        engine.game_mode = "random"
        set_game_config({})
        assert engine.game_mode == "random"

    def test_config_without_game_mode_does_not_change_mode(self):
        engine.game_mode = "humanWin"
        set_game_config({"otherKey": "value"})
        assert engine.game_mode == "humanWin"


class TestGameModeIntegration:
    """Integration tests verifying game mode affects winner correctly."""

    def test_human_win_mode_always_wins(self):
        engine.game_mode = "humanWin"
        for user_move in ["rock", "paper", "scissors"]:
            computer_move = your_move_mr_puter(user_move)
            winner = calculate_winner(user_move, computer_move)
            assert winner == "human", f"Human should win with {user_move} vs {computer_move}"

    def test_computer_win_mode_always_wins(self):
        engine.game_mode = "computerWin"
        for user_move in ["rock", "paper", "scissors"]:
            computer_move = your_move_mr_puter(user_move)
            winner = calculate_winner(user_move, computer_move)
            assert winner == "computer", f"Computer should win with {computer_move} vs {user_move}"
