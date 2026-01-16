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

from flask import Response
from flask import Flask
from flask import render_template
import threading

from idna import encode
import bb_rps_engine as rps
from flask_socketio import SocketIO, send, emit
import dotenv
import os	
import cv2
import logging
import time
import numpy as np

dotenv.load_dotenv()

log = logging.getLogger("rps_web_play")

# Keep track of timings
encode_times = []
MAX_TIMES_TO_STORE = 100

# initialize a flask object and socketio
# Use eventlet async mode for lower latency WebSocket communication
# Install with: pip install eventlet
app = Flask("Brainboxes-Rock-Paper-Scissors", static_folder="static")
socketio = SocketIO(app, async_mode='threading')  # Change to 'eventlet' if installed

@app.route("/")
def index():
	""" return the rendered template, with roi location and signal server location """
	# include location of region of interest as a percentage of the camera resolution
	x1, y1, x2, y2 = rps.capture.roi_coords
	rs = rps.capture.roi_size
	leftPercent 	= f"{(x1/rps.capture.cap_width) * 100:.2f}"
	widthPercent 	= f"{(rs/rps.capture.cap_width) * 100:.2f}"
	topPercent 		= f"{(y1/rps.capture.cap_height) * 100:.2f}"
	heightPercent 	= f"{(rs/rps.capture.cap_height) * 100:.2f}"
	return render_template("index.html", signal_server=os.getenv("SIGNAL_SERVER"), leftPercent=leftPercent, topPercent=topPercent, widthPercent=widthPercent, heightPercent=heightPercent)

@app.route("/train")
def train():
	""" use this page to capture labeled images for training the model """
	return render_template("train.html")

@socketio.on('my event')
def handle_message(json):
	log.debug(f'received message: {str(json)}')
	send(json, json=True)

@socketio.on('capture-image')
def handle_capture_image(label):
	"""Handle the capture-image event."""
	isSaved = rps.save_train_data(label)
	if isSaved:
		send("Saved image "+str(label))

@socketio.on('game-config')
def handle_game_config(json):
	"""Handle the game-config event."""
	log.info(f'received game config: {str(json)}')
	rps.set_game_config(json)
	send("Game config received")

def setup():
	"""Setup the game."""
	log.info("Setting up the game")
	rps.setup(update_game_state_callback)

def update_game_state_callback(user_move, computer_move, score, winner):
	"""Update the game state for all connected clients over websockets."""
	socketio.emit('game', {'userMove': user_move, 'computerMove': computer_move, 'score': score, 'winner': winner})

# JPEG quality for MJPEG streaming (lower = faster encoding, smaller size)
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "20"))

def generate():
	"""Generate a jpeg encoded frame of the game."""
	currentFrameNum = -1
	while True:
		# wait until the lock is acquired
		with rps.lock:
			# check if the output frame is available, and there's a new frame otherwise skip this iteration
			if rps.gameFrame is None or currentFrameNum == rps.gameFrameNumber:
				continue
			currentFrameNum = rps.gameFrameNumber
			start_time = time.perf_counter()
			# encode the frame in JPEG format, reduce quality for speed
			(flag, encodedImage) = cv2.imencode(".jpg", rps.gameFrame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
			encode_time_ms = (time.perf_counter() - start_time) * 1000
			# ensure the frame was successfully encoded
			if not flag:
				continue
		encode_times.append(encode_time_ms)
		log.debug(f"Timing: Encode: {encode_time_ms:.2f} ms")
		if len(encode_times) == MAX_TIMES_TO_STORE:
			avg_encode_time = np.mean(encode_times)
			log.info(f"Avg timing encode: {avg_encode_time:.2f} ms")
			encode_times.clear()
		# yield the output frame in the byte format
		yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
			bytearray(encodedImage) + b'\r\n')

@app.route("/video_feed")
def video_feed():
	"""Video streaming route. send video stream as mjpeg."""
	return Response(generate(),
		mimetype = "multipart/x-mixed-replace; boundary=frame")


# check to see if this is the main thread of execution
if __name__ == '__main__':
	setup()
	isDebug = os.getenv("LOG_LEVEL") == "DEBUG"
	t = threading.Thread(target=rps.play)
	t.daemon = True
	t.start()
	app.run(host="0.0.0.0", 
		 port=os.getenv("PORT"), 
		 debug=isDebug, use_reloader=isDebug,
		 threaded=True)
# release the video stream pointer
rps.end()
