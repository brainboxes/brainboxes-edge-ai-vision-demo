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

"""
Inference pipeline with separated, testable stages.

This module refactors the inference pipeline into discrete, independently testable steps.
Each stage is a pure function where possible, making unit testing straightforward.

Pipeline stages:
    1. resize_image() - Resize to model input size
    2. normalize_image() - Convert uint8 to float32, scale to 0-1
    3. run_inference() - Execute TFLite model
    4. postprocess_predictions() - Softmax and class extraction

Example:
    >>> pipeline = InferencePipeline("models/rps-model.tflite")
    >>> result = pipeline.predict(image)
    >>> print(result.class_name, result.confidence)
"""

import tensorflow as tf
import numpy as np
import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import os

log = logging.getLogger("rps_inference")

# Constants
CLASS_NAMES = ('bb-400', 'none', 'paper', 'rock', 'scissors', 'swear')
DEFAULT_IMG_SIZE = 224


# =============================================================================
# Data Classes for Pipeline Results
# =============================================================================

@dataclass
class TimingInfo:
    """Timing information for each pipeline stage."""
    resize_ms: float = 0.0
    normalize_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    
    @property
    def total_ms(self) -> float:
        return self.resize_ms + self.normalize_ms + self.inference_ms + self.postprocess_ms


@dataclass
class PredictionResult:
    """Result from the inference pipeline."""
    class_name: str
    confidence: float
    raw_predictions: np.ndarray
    probabilities: np.ndarray
    timing: Optional[TimingInfo] = None


@dataclass
class TimingStats:
    """Aggregated timing statistics."""
    resize_times: List[float] = field(default_factory=list)
    normalize_times: List[float] = field(default_factory=list)
    inference_times: List[float] = field(default_factory=list)
    max_samples: int = 100
    
    def add(self, timing: TimingInfo):
        self.resize_times.append(timing.resize_ms)
        self.normalize_times.append(timing.normalize_ms)
        self.inference_times.append(timing.inference_ms)
        
        if len(self.inference_times) >= self.max_samples:
            self._log_and_clear()
    
    def _log_and_clear(self):
        log.info(
            f"Avg timing - Inference: {np.mean(self.inference_times):.2f}ms, "
            f"Resize: {np.mean(self.resize_times):.2f}ms, "
            f"Normalize: {np.mean(self.normalize_times):.2f}ms"
        )
        self.resize_times.clear()
        self.normalize_times.clear()
        self.inference_times.clear()


# =============================================================================
# Pure Functions - Each stage is independently testable
# =============================================================================

def resize_image(
    img: np.ndarray, 
    target_size: int = DEFAULT_IMG_SIZE,
    method: int = None  # Kept for API compatibility, uses cv2.INTER_NEAREST
) -> np.ndarray:
    """
    Resize image to target size if needed using OpenCV (faster than TensorFlow).
    
    Args:
        img: Input image array of shape (H, W, 3)
        target_size: Target height and width (square)
        method: Unused, kept for API compatibility
        
    Returns:
        Resized image array of shape (target_size, target_size, 3)
        
    Example:
        >>> img = np.random.randint(0, 255, (540, 540, 3), dtype=np.uint8)
        >>> resized = resize_image(img, target_size=224)
        >>> assert resized.shape == (224, 224, 3)
    """
    import cv2
    
    if img.shape[0] != target_size or img.shape[1] != target_size:
        # Use INTER_NEAREST for speed (matches original TF behavior)
        img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    
    return img


def normalize_image(img: np.ndarray) -> np.ndarray:
    """
    Normalize image for model input using NumPy (faster than TensorFlow).
    
    Converts uint8 (0-255) to float32 (0.0-1.0) and adds batch dimension.
    
    Args:
        img: Image array of shape (H, W, 3)
        
    Returns:
        Normalized array of shape (1, H, W, 3) with float32 values in [0, 1]
        
    Example:
        >>> img = np.array([[[128, 128, 128]]], dtype=np.uint8)
        >>> normalized = normalize_image(img)
        >>> assert normalized.shape == (1, 1, 1, 3)
        >>> assert normalized.dtype == np.float32
        >>> assert np.allclose(normalized, 0.502, atol=0.01)
    """
    # Convert to numpy if needed (for backwards compatibility with tf.Tensor)
    if hasattr(img, 'numpy'):
        img = img.numpy()
    
    # Add batch dimension and normalize to 0-1 in one operation
    return (img.astype(np.float32) / 255.0)[np.newaxis, ...]


def run_inference(interpreter: tf.lite.Interpreter, img_array: np.ndarray) -> np.ndarray:
    """
    Run TFLite model inference.
    
    Args:
        interpreter: Loaded TFLite interpreter
        img_array: Preprocessed image array of shape (1, H, W, 3)
        
    Returns:
        Raw model predictions of shape (1, num_classes)
        
    Example:
        >>> interpreter = tf.lite.Interpreter("model.tflite")
        >>> interpreter.allocate_tensors()
        >>> predictions = run_inference(interpreter, normalized_img)
        >>> assert predictions.shape == (1, 6)
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    
    return interpreter.get_tensor(output_details[0]['index'])


def postprocess_predictions(
    predictions: np.ndarray, 
    class_names: Tuple[str, ...] = CLASS_NAMES
) -> Tuple[str, float, np.ndarray]:
    """
    Convert raw predictions to class name and confidence.
    
    Args:
        predictions: Raw model output of shape (1, num_classes)
        class_names: Tuple of class name strings
        
    Returns:
        Tuple of (class_name, confidence, probabilities)
        
    Example:
        >>> preds = np.array([[0.1, 0.1, 0.8, 0.1, 0.1, 0.1]])
        >>> class_name, confidence, probs = postprocess_predictions(preds)
        >>> assert class_name == "paper"
        >>> assert confidence > 0.5
    """
    probabilities = tf.nn.softmax(predictions).numpy()
    class_idx = np.argmax(predictions)
    class_name = class_names[class_idx]
    confidence = float(probabilities[0, class_idx])
    
    return class_name, confidence, probabilities


# =============================================================================
# Pipeline Class - Orchestrates stages with optional timing
# =============================================================================

class InferencePipeline:
    """
    Inference pipeline that orchestrates preprocessing, inference, and postprocessing.
    
    This class manages the TFLite interpreter and provides a clean interface
    for running predictions with optional timing collection.
    
    Attributes:
        interpreter: TFLite interpreter instance
        img_size: Expected input image size
        class_names: Tuple of class name strings
        timing_stats: Optional timing statistics collector
        
    Example:
        >>> pipeline = InferencePipeline("models/rps-model.tflite")
        >>> result = pipeline.predict(image)
        >>> print(f"Detected: {result.class_name} ({result.confidence:.1%})")
    """
    
    def __init__(
        self, 
        model_path: str,
        img_size: int = DEFAULT_IMG_SIZE,
        class_names: Tuple[str, ...] = CLASS_NAMES,
        collect_timing: bool = True
    ):
        """
        Initialize the inference pipeline.
        
        Args:
            model_path: Path to TFLite model file
            img_size: Input image size for the model
            class_names: Class names corresponding to model outputs
            collect_timing: Whether to collect timing statistics
        """
        self.img_size = img_size
        self.class_names = class_names
        self.timing_stats = TimingStats() if collect_timing else None
        
        log.debug(f"Loading AI model: {model_path}")
        try:
            # Use 4 threads for parallel inference on multi-core CPUs
            # BB-400 has 4 ARM Cortex-A53 cores
            self.interpreter = tf.lite.Interpreter(model_path, num_threads=4)
            self.interpreter.allocate_tensors()
        except Exception as e:
            log.fatal(f"Error loading TFLite model: {e}")
            raise
    
    def predict(self, img: np.ndarray, collect_timing: bool = True) -> PredictionResult:
        """
        Run the full prediction pipeline.
        
        Args:
            img: Input image array of shape (H, W, 3), uint8
            collect_timing: Whether to time this prediction
            
        Returns:
            PredictionResult with class name, confidence, and timing info
        """
        timing = TimingInfo() if collect_timing else None
        
        # Stage 1: Resize
        start = time.perf_counter()
        img_tensor = resize_image(img, self.img_size)
        if timing:
            timing.resize_ms = (time.perf_counter() - start) * 1000
        
        # Stage 2: Normalize
        start = time.perf_counter()
        img_tensor = normalize_image(img_tensor)
        if timing:
            timing.normalize_ms = (time.perf_counter() - start) * 1000
        
        # Stage 3: Inference
        start = time.perf_counter()
        predictions = run_inference(self.interpreter, img_tensor)
        if timing:
            timing.inference_ms = (time.perf_counter() - start) * 1000
        
        # Stage 4: Postprocess
        start = time.perf_counter()
        class_name, confidence, probabilities = postprocess_predictions(
            predictions, self.class_names
        )
        if timing:
            timing.postprocess_ms = (time.perf_counter() - start) * 1000
        
        # Collect timing stats
        if timing and self.timing_stats:
            self.timing_stats.add(timing)
            log.debug(
                f"Timing: Inference: {timing.inference_ms:.2f}ms, "
                f"Resize: {timing.resize_ms:.2f}ms, "
                f"Normalize: {timing.normalize_ms:.2f}ms"
            )
        
        return PredictionResult(
            class_name=class_name,
            confidence=confidence,
            raw_predictions=predictions,
            probabilities=probabilities,
            timing=timing
        )
    
    # Expose individual stages for testing/benchmarking
    def resize(self, img: np.ndarray) -> tf.Tensor:
        """Resize image to model input size."""
        return resize_image(img, self.img_size)
    
    def normalize(self, img_tensor: tf.Tensor) -> tf.Tensor:
        """Normalize image for model input."""
        return normalize_image(img_tensor)
    
    def infer(self, img_tensor: tf.Tensor) -> np.ndarray:
        """Run model inference on preprocessed image."""
        return run_inference(self.interpreter, img_tensor)
    
    def postprocess(self, predictions: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Convert raw predictions to class and confidence."""
        return postprocess_predictions(predictions, self.class_names)


# =============================================================================
# Backwards Compatibility Layer
# =============================================================================

# Module-level state for backwards compatibility with existing code
_pipeline: Optional[InferencePipeline] = None
_model_name = os.getenv("MODEL_NAME", "rps-model-mobilenetv2-035-224-optimised.tflite")

# Re-export constants
IMG_SIZE = DEFAULT_IMG_SIZE


def setup(model_path: Optional[str] = None):
    """
    Load the AI model (backwards compatible).
    
    Args:
        model_path: Optional path to model file. If None, uses MODEL_NAME env var.
    """
    global _pipeline
    if model_path is None:
        model_path = f"models/{_model_name}"
    _pipeline = InferencePipeline(model_path)


def predict_move(img: np.ndarray) -> np.ndarray:
    """
    Predict the move using the model (backwards compatible).
    
    Args:
        img: Input image array
        
    Returns:
        Raw predictions array of shape (1, 6)
    """
    if _pipeline is None:
        raise RuntimeError("Call setup() before predict_move()")
    result = _pipeline.predict(img)
    return result.raw_predictions


def get_class_and_score(predictions: np.ndarray) -> Tuple[str, np.ndarray]:
    """
    Get the class name and scores from predictions (backwards compatible).
    
    Args:
        predictions: Raw model output
        
    Returns:
        Tuple of (class_name, softmax_scores)
    """
    class_name, _, probs = postprocess_predictions(predictions)
    return class_name, probs
