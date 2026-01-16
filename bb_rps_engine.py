# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo
# More info: https://www.brainboxes.com/white-papers/ai-vision-systems-demo
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import threading
import numpy as np
from random import choice
import os
import logging
import sys

import dotenv
dotenv.load_dotenv()

logging.basicConfig(stream=sys.stdout, level=os.environ.get('LOG_LEVEL', 'INFO').upper(),)
log = logging.getLogger("rps_engine")


import bb_rps_capture as capture
import bb_rps_inference as inference

# shared game variables
# i've not made it contractual in the code
# but must use the lock to access these variables
user_move = None
computer_move = None
score = None
winner = None
game_mode = "random" # random, humanWin, computerWin
gameFrame = None
gameFrameNumber = -1
lock = threading.Lock()


# callback to update the game state
update_game_callback = None

def set_game_config(json):
    if "gameMode" in json:
        global game_mode
        game_mode = json["gameMode"]


def your_move_mr_puter(user_move):
    """Determine the winner and computer move if any"""
    if user_move in ["none", "swear", "bb-400"] :
        return user_move
    if game_mode == "random":
        return choice(["rock", "paper", "scissors"])
    if game_mode == "humanWin":
        if user_move == "rock":
            return "scissors"
        if user_move == "paper":
            return "rock"
        if user_move == "scissors":
            return "paper"
    else: # game_mode == "computerWin"
        # computer always wins
        if user_move == "rock":
            return "paper"
        if user_move == "paper":
            return "scissors"
        if user_move == "scissors":
            return "rock"

def calculate_winner(user_move, computer_move):
    if user_move == "none":
        return "waiting"
    if user_move == "swear":
        return "computer"
    if user_move == "bb-400":
        return "human"
    # now play actual rock-paper-scissors
    if user_move == computer_move:
        return "tie"
    if user_move == "rock":
        return "human" if computer_move == "scissors" else "computer"
    if user_move == "paper":
        return "human" if computer_move == "rock" else "computer"
    if user_move == "scissors":
        return "human" if computer_move == "paper" else "computer"


def setup(game_callback=None, roiSizeOverride=None, xSpacingOverride=None, ySpacingOverride=None):
    global update_game_callback
    # Set the update game callback
    update_game_callback = game_callback
    # Load the model before the camera, so that the frame buffer doesn't fill while the model loads
    inference.setup()
    capture.setup(roiSizeOverride=inference.IMG_SIZE, xSpacingOverride=xSpacingOverride, ySpacingOverride=ySpacingOverride)

   
def save_train_data(label):
    """Save the training data for the model."""
    with lock:
        if gameFrame is not None and label in inference.CLASS_NAMES:
            return capture.save_train_data(label)
    return False

def play():
    global lock, gameFrame, gameFrameNumber, user_move, score, computer_move, winner
    if capture.cap is None:
        raise Exception("Game not setup call setup() first")
    prev_move_name = winner_name = None
    prev_score = None

    while True:
        # read a frame from the camera
        capture.next_frame()

        # Predict the move
        predictions = inference.predict_move(capture.roi)
        user_move_name, score_name = inference.get_class_and_score(predictions)
        current_score = 100 * np.max(score_name)

        # Only update the computers move if the user has changed their move
        if prev_move_name != user_move_name:
            computer_move_name = your_move_mr_puter(user_move_name)
            winner_name = calculate_winner(user_move_name, computer_move_name)
            prev_move_name = user_move_name

        # update the shared variables
        with lock:
            user_move = user_move_name
            computer_move = computer_move_name
            score = current_score
            winner = winner_name
            gameFrame = capture.frame.copy() # todo: have 2 frames, one for the camera and one for the game
            gameFrameNumber += 1

        # Only send callback if move changed OR score changed significantly (>1%)
        # This reduces WebSocket traffic and browser repaints
        score_changed_significantly = prev_score is None or abs(current_score - prev_score) > 1.0
        if update_game_callback and (prev_move_name != user_move_name or score_changed_significantly):
            update_game_callback(user_move, computer_move, score, winner)
            prev_score = current_score

def end():
    capture.end()
    log.debug("Game ended")
