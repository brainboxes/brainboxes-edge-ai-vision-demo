// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Brainboxes Limited
// This file is part of Brainboxes Rock Paper Scissors.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

const socket = io(),
    $ = document.getElementById.bind(document),
    score = $('score'),
    videoOverlay = $('video-overlay'),
    userMove = $('user-move'),
    userMoveName = $('user-move-name'),
    computerMove = $('computer-move-name'),
    result = $('result'),
    computerMoveImage = $('computer-move-image'),
    userMoveImage = $('user-move-image'),
    logoBR = $('logo-br'),
    videoFeed = $('video-feed'),
    vs = $('vs'),
    computerImages = {},
    humanImages = {};
// preload images
['rock', 'paper', 'scissors', 'swear', 'bb-400'].forEach(class_name => {
    var img = new Image();
    img.src = '/static/img/human-' + class_name + '.png';
    humanImages[class_name] = img;
    var img2 = new Image();
    img2.src = '/static/img/computer-' + class_name + '.png';
    computerImages[class_name] = img2;
});
//setup
var gameData = { userMove: "none" };
computerMoveImage.style.display = 'none';
userMoveImage.style.display = 'none';
vs.style.display = 'none';
videoOverlay.style.display = 'none';
result.style.display = 'none';
userMove.style.display = "none";

videoOverlay.style.left = ROI.left;
videoOverlay.style.top = ROI.top;
videoOverlay.style.width = ROI.width;
videoOverlay.style.height = ROI.height;

// notify on connect
socket.on('connect', function () {
    socket.emit('my event', { data: 'Client Connected' });
});

// Pending game update for requestAnimationFrame batching
let pendingGameUpdate = null;

// Process game update in animation frame to avoid layout thrashing
function processGameUpdate() {
    if (!pendingGameUpdate) return;
    
    const data = pendingGameUpdate;
    pendingGameUpdate = null;
    
    score.innerHTML = `(${data.score.toFixed(2)}%)`;
    if (gameData.userMove === data.userMove) {
        return;
    }
    gameData = data;
    userMoveName.innerHTML = data.userMove;
    computerMove.innerHTML = data.computerMove;
    if (data.computerMove === 'none') {
        computerMoveImage.style.display = 'none';
    } else {
        computerMoveImage.style.display = '';
        computerMoveImage.src = computerImages[data.computerMove].src;
        if (data.winner == "computer") {
            computerMoveImage.classList.add('winner');
        } else {
            computerMoveImage.classList.remove('winner');
        }
    }
    if (data.userMove === 'none') {
        userMoveImage.style.display = 'none';
        vs.style.display = 'none';
        result.innerHTML = "Waiting for user ...";
        result.classList.add('blink');
        videoOverlay.classList.add('blink');
    } else {
        userMoveImage.style.display = '';
        vs.style.display = '';
        userMoveImage.src = humanImages[data.userMove].src;
        result.innerHTML = "Winner is: " + data.winner;
        result.classList.remove('blink');
        videoOverlay.classList.remove('blink');
        if (data.winner == "human") {
            userMoveImage.classList.add('winner');
            videoOverlay.classList.add('winner');
        } else {
            userMoveImage.classList.remove('winner');
            videoOverlay.classList.remove('winner');
        }
    }
}

// when new game data comes in, schedule update for next animation frame
socket.on('game', function (data) {
    pendingGameUpdate = data;
    requestAnimationFrame(processGameUpdate);
})
// capture training data
// if the user make a shape not recognised by the system
// tell the system what to label the new image and save
document.addEventListener('keydown', function (event) {
    keyMap = {
        'r': 'rock',
        'p': 'paper',
        's': 'scissors',
        'x': 'swear',
        'b': 'bb-400',
        'n': 'none'
    };
    if (event.key in keyMap) {
        socket.emit('capture-image', keyMap[event.key], function (data) {
            console.log(data);
        });
    }
});

logoBR.addEventListener('click', function () {
    videoFeed.style.display = '';
    videoFeed.src = '/video_feed';
});

videoFeed.addEventListener('click', function () {
    videoFeed.style.display = 'none';
    videoFeed.src = '';
});

let stream = new MediaStream();
const suuid = 'ROCK'; // This is the unique identifier for the receiver

let config = {
    iceServers: [{
        urls: ["stun:stun.l.google.com:19302"]
    }]
};

const pc = new RTCPeerConnection(config);
pc.onnegotiationneeded = handleNegotiationNeededEvent;

let log = msg => {
    console.log(msg);
}

pc.ontrack = function (event) {
    stream.addTrack(event.track);
    // i don't know why videoElem is defined in the global scope
    videoElem.srcObject = stream;
    log(event.streams.length + ' track is delivered')

    // the video overlay should be displayed after the video is loaded
    videoElem.onloadedmetadata = function () {
        videoOverlay.style.display = '';
        result.style.display = '';
        userMove.style.display = '';
    }
}

pc.oniceconnectionstatechange = e => log(pc.iceConnectionState)

async function handleNegotiationNeededEvent() {
    let offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    getRemoteSdp();
}


async function getCodecInfo() {
    const url = SignalServer + "/stream/codec/" + suuid;
    try {
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`Response status: ${response.status}`);
        }

        const data = await response.json();
        console.log(data);
        data.forEach(value => {
            pc.addTransceiver(value.Type, {
                'direction': 'recvonly'
            })
        });
    } catch (error) {
        console.error(error.message);
    }
}

let sendChannel = null;

async function getRemoteSdp() {
    const url = SignalServer + "/stream/receiver/" + suuid;
    try {
        const response = await fetch(url, {
            method: "POST",
            headers: {
                "Content-Type": "application/x-www-form-urlencoded",
            },
            body: new URLSearchParams({
                suuid: suuid,
                data: btoa(pc.localDescription.sdp)
            })
        });
        if (!response.ok) {
            throw new Error(`Response status: ${response.status}`);
        }
        const data = await response.text();
        console.log(data);
        pc.setRemoteDescription(new RTCSessionDescription({
            type: 'answer',
            sdp: atob(data)
        }))
    } catch (error) {
        console.error(error.message);
    }
}

function ready(fn) {
    if (document.readyState !== 'loading') {
        fn();
        return;
    }
    document.addEventListener('DOMContentLoaded', fn);
}

ready(function(){
    getCodecInfo();
})
