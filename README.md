# Rock Paper Scissors 🪨📜✂️

> AI-powered Rock Paper Scissors game using Gigabit PoE Vision System and Edge Compute

![playing the game](https://www.brainboxes.com/wp-content/uploads/2025/06/scissors-gesture.gif)

Play rock/paper/scissors against a computer opponent that uses AI to recognize your hand gestures in real-time. Designed for exhibitions and demos showcasing:

- **Gigabit PoE Vision Systems** - IP camera connected via SW-595 https://www.brainboxes.com/product/industrial-ethernet-switches/gigabit-ethernet/sw-595
- **AI Edge Compute** - TensorFlow Lite inference on BB-400 https://www.brainboxes.com/product/industrial-edge-controller/bb-400
- **Low-latency Video Pipeline** - WebRTC streaming with hardware decoding

Complete Write up of project can be found here: https://www.brainboxes.com/white-papers/ai-vision-systems-demo 

## Features

- 🎮 **Web-based gameplay** - Progressive Web App (PWA) installable on mobile and desktop
- 🤖 **Real-time AI inference** - Hand gesture recognition using MobileNetV2
- 📹 **Dual video streams** - HD for display, SD for inference
- 🔧 **Training interface** - Capture labelled images to improve the model
- ⚡ **Optimized for edge** - <20ms inference on Brainboxes BB-400

## Quick Start

### Prerequisites

- Python 3.11
- FFmpeg (for video processing)
- IP camera with RTSP support

### Installation

```bash
# Install system dependencies (BB-400)
apt-get update && apt-get install ffmpeg

# Install Python packages
pip3 install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your camera and server settings
```

### Running

```bash
# Start the web server
python3 bb_rps_play_web.py
```

Open `http://<device-ip>:5000` in your browser.

### Install as PWA

On mobile (Android/iOS) or desktop (Chrome/Edge):
1. Open the game in your browser
2. Tap "Add to Home Screen" or the install icon in the address bar
3. Launch from your home screen for a fullscreen experience

## Architecture

```
┌─────────────┐     RTSP      ┌─────────────┐     WebRTC     ┌─────────────┐
│  IP Camera  │──────────────▶│   BB-400    │───────────────▶│   Browser   │
│  (SW-595)   │               │  (Flask +   │    Socket.IO   │   (PWA)     │
└─────────────┘               │  TFLite)    │◀──────────────▶│             │
                              └─────────────┘                └─────────────┘
```

## Project Structure

| File | Description |
|------|-------------|
| `bb_rps_play_web.py` | Flask web server with Socket.IO |
| `bb_rps_engine.py` | Game logic and state management |
| `bb_rps_capture.py` | OpenCV camera capture and ROI extraction |
| `bb_rps_inference.py` | TensorFlow Lite model inference |
| `rock-paper-scissors.service` | Systemd service for auto-start |

### Models

| Model | Size | Use Case |
|-------|------|----------|
| `rps-model-mobilenetv2-035-224-optimised.tflite` | ~1MB | Production (BB-400) |
| `rps-model-mobilenetv2-035-224.tflite` | ~3MB | Development |
| `rps-model-sequential.keras` | ~80MB | Training/evaluation |

### Web App

The frontend is a Progressive Web App with:
- **Service Worker** for offline caching (`static/js/sw.js`)
- **Web App Manifest** for installability (`static/img/favicon/site.webmanifest`)
- **MediaPipe integration** for client-side gesture recognition fallback

## Development

### BB-400 Deployment

```bash
# Deploy to BB-400
make deploy

# Deploy and run all tests
make test-bb400

# Quick tests (skip latency)
make test-bb400-quick

# SSH into BB-400
make ssh-bb400

# Watch for changes and auto-deploy
make watch
```

### Local Testing

```bash
# Run all tests
make test

# Run quick tests
make test-quick

# Benchmark latency comparison
make benchmark
```

### Environment Configuration

```bash
make env-dev      # Switch to development environment
make env-bb400    # Switch to BB-400 environment
make env-show     # Show current configuration
```

### Training

1. Open `/train` in your browser
2. Capture labeled images for each gesture
3. Use the Jupyter notebooks in `training/` to retrain:
   - `image-classification.ipynb` - Basic sequential model
   - `retraining-an-image-classifier.ipynb` - Fine-tuned MobileNetV2

## Performance

### AI Vision Pipeline Latency (BB-400)

| Stage | Time |
|-------|------|
| Frame Capture | 50-200ms (blocking for next frame depending on camera framerate) |
| Resize | 0.14ms |
| Normalize | 2ms |
| Inference | 20ms |
| MJPEG Encode | 8.15ms |

### Key Optimizations

- **Quantized TFLite model** - INT8 quantization for faster inference
- **Hardware video decoding** - `h264_v4l2m2m` on BB-400
- **Separate HD/SD streams** - HD for display, SD for inference
- **WebRTC for browser** - Low-latency video using [RTSPtoWebRTC](https://github.com/deepch/RTSPtoWebRTC)

## Lessons Learned

- **Python dependencies are tricky** - TensorFlow, NumPy, and Keras versions must align carefully. This has been tested with Python 3.11.9
- **Training data variety matters** - Model won't generalize without diverse examples
- **NVIDIA GPU not required** - This model size trains fine on CPU (just a little slower)
- **RTSP is universal** - Most IP cameras support it; OpenCV + FFmpeg handles decoding

## License

MIT License - see [LICENSE](LICENSE) for details.

More Info: https://www.brainboxes.com/white-papers/ai-vision-systems-demo


© 2025 Brainboxes Limited
