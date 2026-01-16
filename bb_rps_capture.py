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

import logging
import time
import dotenv
import os
from datetime import datetime
import numpy as np

dotenv.load_dotenv()

log = logging.getLogger("rps_capture")

# bb_rps_capture.py
# This module is responsible for capturing the video feed from the camera
# and extracting the region of interest (roi) for inference
# 
# Camera frame 
# ==============
#
# (0,0) is the top left corner of the image
#      cap_width = capture width = default 1920px (HD)
#             __________________________________
#             |                                 | ^
#             |                 (x1,y1)         | y_spacing
# cap_width   |      frame        |_________    | ^    
#    =        |       =           |        |    | ^    
# capture     |     camera        |  roi   |    | |    
#  width      |     captured      |        |    | roi_size    
#    =        |     video frame   |________|    | |    
#  1080px     |                        (x2,y2)  | ^
#             |                                 | y_spacing
#             |_________________________________| ^
#                               <- roi_size -> <- x_spacing -->
#             

# Define camera and display defaults, 
# it camera video resolution dependent
# defaults are for HD camera captures through OpenCV on Mac
# camera resolution is 1920x1080
cap = None
cap_width = 1920 
cap_height = 1080
roi_size = 540  # cap_height / 2
y_spacing = 90  # cap_height / 12
x_spacing = 280 # (cap_width - 2*roi_size) / 3
roi_coords = (0,0,540,540) # x1, y1, x2, y2 for region of interest

# on BB-400 RTSP camera stream set to:
# codec: H264
# Resolution: 640*360
# FPS: 15 
# Fixed Bitrate: 512
# Iframe interval: 1


# the current frame from the camera
frame = None # camera capture video frame
roi = None # region of interest (roi) we perform inference on

# Keep track of timings
read_times = []
MAX_TIMES_TO_STORE = 100

# training data save path
IMG_SAVE_PATH = os.path.abspath(os.path.join('training','training_data'))

# camera location
# 0 use the default camera
# can also use rstp://  to connect to a network camera
CAMERA_LOC = 0 if os.getenv("RTSP_URL_SD") == "0" else os.getenv("RTSP_URL_SD")
# check if running on a BB-400 which uses a Raspberry Pi CM3+ and has hardware decoding capabilities
IS_BB400 = os.getenv("IS_BB400") == "True"

log.info(f"Camera location: {CAMERA_LOC}" )
log.info(f"Running on a BB-400: {IS_BB400}" )


OPENCV_LOG_LEVEL = os.getenv("OPENCV_LOG_LEVEL", "OFF")
# os.environ["OPENCV_PYTHON_DEBUG"] = "1"
os.environ["OPENCV_LOG_LEVEL"] = OPENCV_LOG_LEVEL
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0" if OPENCV_LOG_LEVEL == "OFF" else "1"
os.environ["OPENCV_FFMPEG_DEBUG"] = "0" if OPENCV_LOG_LEVEL == "OFF" else "1"
# os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "32" # or 40 for verbose
# os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "reorder_queue_size;200|video_codec;h264_v4l2m2m|filter:v;crop=IMG_SIZE:IMG_SIZE:0:0" #
# if running on a BB-400, use the hardware decoder
# note opencv has ability to pass through ffmpeg options using environment variables
# but it doesn't pass through everything available on the command line
# it would have been nice to pass through the crop filter: filter:v;crop=IMG_SIZE:IMG_SIZE:0:0
# but it doesn't work and video_codec must be passed using that name not vc or vcodec
# see: https://github.com/opencv/opencv/blob/6eaaaa410ec63ecb66b48a23dd5396674e2f5125/modules/videoio/src/cap_ffmpeg_impl.hpp#L1320
# update: OpenCV 4.10.0.84 does not appear to support the video_codec option
# where as previous versions did
# when running previous version on Pi CM3+ I got a segfault when using the video_codec option
# so i have left this in in the hope that it be fixed in the future as the documentation suggests
# it should work here: https://docs.opencv.org/4.x/d6/dea/tutorial_env_reference.html#autotoc_md1000
if IS_BB400:
    # enable hardware decoding on BB-400
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "video_codec;h264_v4l2m2m"

# set environment variable before importing open cv cv2
import cv2

def setup(roiSizeOverride=None, xSpacingOverride=None, ySpacingOverride=None):
    """Setup the camera and display settings."""
    global cap, cap_width, cap_height, roi_size, x_spacing, y_spacing, roi_coords

    # Load the model before the camera, so that the frame buffer doesnt fill while the model loads
    log.info("Connecting to Camera Feed")
    cap = cv2.VideoCapture(CAMERA_LOC) 
    if cap is None or not cap.isOpened():
        log.fatal(f'Unable to open video source: {CAMERA_LOC}')
        raise Exception(f'Unable to open video source: {CAMERA_LOC}')

    # some cameras and systems support only having the latest frame available
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    log.info(f"Camera connected: {cap.isOpened()}")

    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
    cap_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  
    roi_size = int(cap_height/2) if roiSizeOverride is None else roiSizeOverride
    x_spacing = int((cap_width - 2*roi_size) / 3) if xSpacingOverride is None else xSpacingOverride
    y_spacing = int(cap_height/12) if ySpacingOverride is None else ySpacingOverride

    # Set the region of interest x1, y1, x2, y2
    roi_coords = (roi_size+2*x_spacing, y_spacing, 2*roi_size+2*x_spacing, y_spacing + roi_size)

    log.info(f"frame rate {frame_rate}, width {cap_width}, height {cap_height}")
    log.info(f"x_spacing {x_spacing}, roi_size {roi_size}, y_spacing {y_spacing}")

def save_train_data(label):
    """Save the training data for the model."""
    save_path = os.path.join(IMG_SAVE_PATH, label, '{}.jpg'.format(datetime.now().isoformat()))
    x1, y1, x2, y2 = roi_coords
    roi = frame[y1:y2, x1:x2]
    return cv2.imwrite(save_path, roi)

def next_frame():
    """Get the current frame from the camera."""
    global frame, roi

    # read a frame from the camera
    start_time = time.perf_counter()
    ret, frame = cap.read()
    read_time_ms = (time.perf_counter() - start_time) * 1000

    if not ret:
        return None
    # flip the frame, as users expect a mirror image
    # apply only to local webcam, preconfigure network cam image to be flipped
    # openCV origin is top-left corner
    if CAMERA_LOC == 0:
        frame = cv2.flip(frame, 1)

    x1, y1, x2, y2 = roi_coords
    # Extract the region of interest (roi) from the frame
    # The ROI is the rightmost third of the frame
    # openCV origin is top-left corner
    roi = frame[y1:y2, x1:x2]

    # tensorflow model pixels are RGB while open-cv pixel order is BGR
    # convert the roi to RGB, all other tensorflow operations are
    # done by tensorflow within the rps_inference module
    # this is to clearly separate opencv and tensorflow
    roi = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)

    # draw roi rectangle onto game frame without drawing on the roi
    # 255, 255, 255 is the colour white
    # 2 is the line thickness
    cv2.rectangle(frame, (x1-2, y1-2), (x2+2, y2+2), (255, 255, 255), 2)

    log.debug(f"Timing: Read: {read_time_ms:.2f} ms")
    read_times.append(read_time_ms)
    if len(read_times) == MAX_TIMES_TO_STORE:
        avg_read_time = np.mean(read_times)
        log.info(f"Avg timing Read: {avg_read_time:.2f} ms")
        read_times.clear()


def end():
    """Release the camera and close all windows."""
    log.info("Releasing Camera")
    if cap is not None:
        cap.release()
        cap = None
    cv2.destroyAllWindows()