// Copyright 2023 The MediaPipe Authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//      http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// https://mediapipe-studio.webapps.google.com/studio/demo/gesture_recognizer
import { GestureRecognizer, FilesetResolver, DrawingUtils } from "/static/js/tasks-vision/vision_bundle.mjs";  //"/static/js/tasks-vision@0.10.3/tasks-vision.min.js";
let gestureRecognizer;
const video = document.getElementById("videoElem");
const canvasElement = document.getElementById("gesture-canvas");
const canvasCtx = canvasElement.getContext("2d");
const gestureOutput = document.getElementById("gesture_output");
// Before we can use HandLandmarker class we must wait for it to finish
// loading. Machine Learning models can be large and take a moment to
// get everything needed to run.
const createGestureRecognizer = async () => {
    const vision = await FilesetResolver.forVisionTasks("/static/js/tasks-vision/wasm");
    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: "/static/js/gesture_recognizer.task", //"https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
            delegate: "Xnnpack"
        },
        runningMode: "VIDEO"
    });


};
createGestureRecognizer();


// only attach the event listener after the model is loaded
document.getElementById('logo-tl').addEventListener("click", enableGesture);
video.addEventListener("playing", predictWebcam);

let lastVideoTime = -1;
let results = undefined;
let doGesture = true;

async function enableGesture() {
    doGesture = !doGesture;
    predictWebcam();
}

async function predictWebcam() {
    if (!doGesture) {
        canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
        return;
    }
    
    let nowInMs = Date.now();
    if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        results = gestureRecognizer.recognizeForVideo(video, nowInMs);
    }
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    const drawingUtils = new DrawingUtils(canvasCtx);
    if (results.landmarks) {
        for (const landmarks of results.landmarks) {
            drawingUtils.drawConnectors(landmarks, GestureRecognizer.HAND_CONNECTIONS, {
                color: "black",
                lineWidth: 1
            });
            drawingUtils.drawLandmarks(landmarks, {
                color: "yellow",
                fillColor: "yellow",
                lineWidth: 0,
                radius: 1
            });
        }
    }
    canvasCtx.restore();
    if (gestureOutput) {
        if (results.gestures.length > 0) {
            gestureOutput.style.display = "block";
            gestureOutput.style.width = videoWidth;
            const categoryName = results.gestures[0][0].categoryName;
            const categoryScore = parseFloat(results.gestures[0][0].score * 100).toFixed(2);
            const handedness = results.handednesses[0][0].displayName;
            gestureOutput.innerText = `GestureRecognizer: ${categoryName}\n Confidence: ${categoryScore} %\n Handedness: ${handedness}`;
        }
        else {
            gestureOutput.style.display = "none";
        }
    }
    window.requestAnimationFrame(predictWebcam);
}