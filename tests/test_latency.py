# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo
#
# Latency tests for the inference pipeline
# These tests measure and validate the performance of each stage
# Run with: pytest tests/test_latency.py -v -s

import pytest
import numpy as np
import time
import os
import sys
import platform

# Add the parent directory to the path so we can import the modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the inference module functions directly
from bb_rps_inference import (
    resize_image,
    normalize_image,
    postprocess_predictions,
    InferencePipeline,
    CLASS_NAMES,
    DEFAULT_IMG_SIZE,
)

# Skip all tests in this module if TensorFlow is not available or model not loaded
pytestmark = pytest.mark.latency

# Platform detection for threshold selection
# BB-400 is ARM Cortex-A53 (aarch64), significantly slower than desktop x86/ARM64 Mac
# We detect ARM embedded by checking for aarch64 on Linux (not macOS ARM)
_machine = platform.machine()
_system = platform.system()
IS_EMBEDDED_ARM = _machine == 'aarch64' and _system == 'Linux'  # BB-400 runs Linux on ARM64

# Thresholds based on actual measured performance
# BB-400 thresholds are generous to allow for variance
THRESHOLDS = {
    'resize': 15.0 if IS_EMBEDDED_ARM else 5.0,           # BB: ~8ms, Desktop: ~0.4ms
    'normalize': 10.0 if IS_EMBEDDED_ARM else 5.0,        # BB: ~4ms, Desktop: ~0.2ms  
    'inference': 60.0 if IS_EMBEDDED_ARM else 20.0,       # BB: ~38-47ms, Desktop: ~1.4ms
    'postprocess': 3.0 if IS_EMBEDDED_ARM else 1.0,       # BB: ~1.4ms, Desktop: ~0.03ms
    'encode': 150.0 if IS_EMBEDDED_ARM else 50.0,         # BB: ~110ms, Desktop: ~8.6ms
    'flip': 30.0 if IS_EMBEDDED_ARM else 10.0,            # BB: ~24ms, Desktop: ~0.4ms
    'color_convert': 10.0 if IS_EMBEDDED_ARM else 5.0,    # BB: ~5ms, Desktop: ~0.3ms
    'full_pipeline': 100.0 if IS_EMBEDDED_ARM else 50.0,  # BB: ~57ms, Desktop: ~1.8ms
    'rectangle_draw': 10.0 if IS_EMBEDDED_ARM else 5.0,   # BB: ~7ms, Desktop: ~0.1ms
    'no_resize': 2.0 if IS_EMBEDDED_ARM else 1.0,         # BB: ~1ms, Desktop: ~0.01ms
}


def record_latency(test_name: str, metric_name: str, stats: dict):
    """Helper to record latency to the global collector."""
    # Import the collector from conftest at runtime (pytest handles the import)
    import tests.conftest as conftest
    if conftest._latency_collector is not None:
        conftest._latency_collector.record(test_name, metric_name, stats)


class TestInferenceLatency:
    """Latency tests for the inference pipeline stages."""

    @pytest.fixture(scope="class")
    def pipeline(self):
        """Setup inference pipeline with model loaded."""
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "rps-model-mobilenetv2-035-224-optimised.tflite"
        )
        return InferencePipeline(model_path)

    # sample_image_224, sample_image_540, sample_image_1080 are defined in conftest.py

    def measure_latency(self, func, *args, iterations=10, warmup=3, **kwargs):
        """
        Measure latency of a function over multiple iterations.
        
        Args:
            func: Function to measure
            iterations: Number of timed iterations
            warmup: Number of warmup iterations (not timed)
            
        Returns:
            dict with min, max, mean, std latency in milliseconds
        """
        # Warmup runs
        for _ in range(warmup):
            func(*args, **kwargs)
        
        # Timed runs
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            times.append(elapsed_ms)
        
        return {
            'min': np.min(times),
            'max': np.max(times),
            'mean': np.mean(times),
            'std': np.std(times),
            'times': times
        }

    # ========== Resize Latency Tests ==========

    def test_resize_latency_no_resize_needed(self, pipeline, sample_image_224):
        """Test resize latency when image is already correct size (should be ~0ms)."""
        stats = self.measure_latency(resize_image, sample_image_224, target_size=224)
        print(f"\nResize (no-op, 224→224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "resize_no_op_224", stats)
        
        # Should be very fast when no resize needed
        assert stats['mean'] < THRESHOLDS['no_resize'], f"No-resize should be < {THRESHOLDS['no_resize']}ms, got {stats['mean']:.3f}ms"

    def test_resize_latency_from_540(self, pipeline, sample_image_540):
        """Test resize latency from 540x540 to 224x224."""
        stats = self.measure_latency(resize_image, sample_image_540, target_size=224)
        print(f"\nResize (540→224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "resize_540_to_224", stats)
        
        # Resize should be reasonably fast
        assert stats['mean'] < THRESHOLDS['resize'], f"Resize should be < {THRESHOLDS['resize']}ms, got {stats['mean']:.3f}ms"

    def test_resize_latency_from_1080(self, pipeline, sample_image_1080):
        """Test resize latency from 1080x1080 to 224x224."""
        stats = self.measure_latency(resize_image, sample_image_1080, target_size=224)
        print(f"\nResize (1080→224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "resize_1080_to_224", stats)
        
        # Larger resize takes more time but should still be reasonable
        # 1080→224 is ~3x larger than 540→224, so scale threshold accordingly
        assert stats['mean'] < THRESHOLDS['resize'] * 4, f"Resize should be < {THRESHOLDS['resize']*4}ms, got {stats['mean']:.3f}ms"

    # ========== Normalization Latency Tests ==========

    def test_normalize_latency(self, pipeline, sample_image_224):
        """Test normalization latency (uint8 → float32, divide by 255)."""
        # normalize_image now accepts numpy arrays directly
        stats = self.measure_latency(normalize_image, sample_image_224)
        print(f"\nNormalize (224x224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "normalize_224", stats)
        
        # Normalization should be fast
        assert stats['mean'] < THRESHOLDS['normalize'], f"Normalize should be < {THRESHOLDS['normalize']}ms, got {stats['mean']:.3f}ms"

    # ========== Full Inference Latency Tests ==========

    def test_inference_latency(self, pipeline, sample_image_224):
        """Test full inference latency (model prediction only)."""
        stats = self.measure_latency(
            pipeline.predict, 
            sample_image_224,
            iterations=20,
            warmup=5
        )
        print(f"\nFull predict (224x224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        print(f"  Min: {stats['min']:.3f}ms, Max: {stats['max']:.3f}ms")
        
        record_latency("TestInferenceLatency", "full_predict_224", stats)
        
        # Full inference should complete in reasonable time
        # BB-400 target is ~42ms, desktop should be faster
        assert stats['mean'] < THRESHOLDS['inference'], f"Inference should be < {THRESHOLDS['inference']}ms, got {stats['mean']:.3f}ms"

    def test_inference_latency_with_resize(self, pipeline, sample_image_540):
        """Test inference latency including resize from 540x540."""
        stats = self.measure_latency(
            pipeline.predict,
            sample_image_540,
            iterations=20,
            warmup=5
        )
        print(f"\nFull predict (540→224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        print(f"  Min: {stats['min']:.3f}ms, Max: {stats['max']:.3f}ms")
        
        record_latency("TestInferenceLatency", "full_predict_540_to_224", stats)
        
        assert stats['mean'] < THRESHOLDS['full_pipeline'], f"Inference with resize should be < {THRESHOLDS['full_pipeline']}ms, got {stats['mean']:.3f}ms"

    # ========== Post-processing Latency Tests ==========

    def test_softmax_latency(self, pipeline):
        """Test softmax and class extraction latency."""
        # Simulate model output
        predictions = np.random.randn(1, 6).astype(np.float32)
        
        stats = self.measure_latency(postprocess_predictions, predictions, iterations=100)
        print(f"\nPost-process (softmax + argmax): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "postprocess_softmax", stats)
        
        # Post-processing should be very fast
        assert stats['mean'] < THRESHOLDS['postprocess'], f"Post-process should be < {THRESHOLDS['postprocess']}ms, got {stats['mean']:.3f}ms"

    # ========== Individual Stage Latency via Pipeline ==========

    def test_pipeline_resize_stage(self, pipeline, sample_image_540):
        """Test resize stage through pipeline interface."""
        stats = self.measure_latency(pipeline.resize, sample_image_540)
        print(f"\nPipeline.resize (540→224): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "pipeline_resize_540", stats)
        
        assert stats['mean'] < THRESHOLDS['resize']

    def test_pipeline_normalize_stage(self, pipeline, sample_image_224):
        """Test normalize stage through pipeline interface."""
        resized = pipeline.resize(sample_image_224)
        stats = self.measure_latency(pipeline.normalize, resized)
        print(f"\nPipeline.normalize: {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "pipeline_normalize", stats)
        
        assert stats['mean'] < THRESHOLDS['normalize']

    def test_pipeline_infer_stage(self, pipeline, sample_image_224):
        """Test inference stage through pipeline interface."""
        resized = pipeline.resize(sample_image_224)
        normalized = pipeline.normalize(resized)
        stats = self.measure_latency(pipeline.infer, normalized, iterations=20, warmup=5)
        print(f"\nPipeline.infer (model only): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "pipeline_infer_model_only", stats)
        
        assert stats['mean'] < THRESHOLDS['inference']

    def test_pipeline_postprocess_stage(self, pipeline):
        """Test postprocess stage through pipeline interface."""
        predictions = np.random.randn(1, 6).astype(np.float32)
        stats = self.measure_latency(pipeline.postprocess, predictions, iterations=100)
        print(f"\nPipeline.postprocess: {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestInferenceLatency", "pipeline_postprocess", stats)
        
        assert stats['mean'] < THRESHOLDS['postprocess']


class TestOpenCVLatency:
    """Latency tests for OpenCV operations."""

    # sample_frame_hd is defined in conftest.py

    def measure_latency(self, func, *args, iterations=10, warmup=3, **kwargs):
        """Measure latency of a function."""
        for _ in range(warmup):
            func(*args, **kwargs)
        
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            times.append(elapsed_ms)
        
        return {
            'min': np.min(times),
            'max': np.max(times),
            'mean': np.mean(times),
            'std': np.std(times),
            'times': times
        }

    def test_color_conversion_latency(self, sample_frame_hd):
        """Test BGR to RGB color conversion latency."""
        import cv2
        
        # Extract a 540x540 ROI first (typical use case)
        roi = sample_frame_hd[90:630, 1100:1640]
        
        stats = self.measure_latency(cv2.cvtColor, roi, cv2.COLOR_BGR2RGB)
        print(f"\nColor convert BGR→RGB (540x540): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestOpenCVLatency", "color_convert_bgr_rgb_540", stats)
        
        assert stats['mean'] < THRESHOLDS['color_convert'], f"Color conversion should be < {THRESHOLDS['color_convert']}ms, got {stats['mean']:.3f}ms"

    def test_flip_latency(self, sample_frame_hd):
        """Test frame flip latency (for webcam mirror effect)."""
        import cv2
        
        stats = self.measure_latency(cv2.flip, sample_frame_hd, 1)
        print(f"\nFlip HD frame: {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestOpenCVLatency", "flip_hd_frame", stats)
        
        assert stats['mean'] < THRESHOLDS['flip'], f"Flip should be < {THRESHOLDS['flip']}ms, got {stats['mean']:.3f}ms"

    def test_jpeg_encode_latency(self, sample_frame_hd):
        """Test JPEG encoding latency (for MJPEG streaming)."""
        import cv2
        
        def encode_jpeg(frame, quality=80):
            return cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        
        # Test different quality levels
        for quality in [60, 80, 95]:
            stats = self.measure_latency(encode_jpeg, sample_frame_hd, quality)
            print(f"\nJPEG encode HD (quality={quality}): {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
            record_latency("TestOpenCVLatency", f"jpeg_encode_hd_q{quality}", stats)
        
        # Quality 80 should be reasonably fast
        stats = self.measure_latency(encode_jpeg, sample_frame_hd, 80)
        assert stats['mean'] < THRESHOLDS['encode'], f"JPEG encode should be < {THRESHOLDS['encode']}ms, got {stats['mean']:.3f}ms"

    def test_rectangle_draw_latency(self, sample_frame_hd):
        """Test ROI rectangle drawing latency."""
        import cv2
        
        def draw_roi(frame):
            frame_copy = frame.copy()
            cv2.rectangle(frame_copy, (1098, 88), (1642, 632), (255, 255, 255), 2)
            return frame_copy
        
        stats = self.measure_latency(draw_roi, sample_frame_hd)
        print(f"\nDraw ROI rectangle: {stats['mean']:.3f}ms ± {stats['std']:.3f}ms")
        
        record_latency("TestOpenCVLatency", "rectangle_draw_hd", stats)
        
        assert stats['mean'] < THRESHOLDS['rectangle_draw'], f"Rectangle draw should be < {THRESHOLDS['rectangle_draw']}ms, got {stats['mean']:.3f}ms"


class TestEndToEndLatency:
    """End-to-end pipeline latency tests."""

    @pytest.fixture(scope="class")
    def pipeline(self):
        """Setup inference pipeline."""
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "rps-model-mobilenetv2-035-224-optimised.tflite"
        )
        return InferencePipeline(model_path)

    # sample_frame_hd is defined in conftest.py

    def test_full_pipeline_latency(self, pipeline, sample_frame_hd):
        """Test complete pipeline: ROI extract → preprocess → inference → postprocess."""
        import cv2
        
        def full_pipeline(frame):
            # 1. Extract ROI
            roi = frame[90:630, 1100:1640]
            
            # 2. Color convert
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            
            # 3. Full inference via pipeline (includes resize, normalize, model, postprocess)
            result = pipeline.predict(roi_rgb)
            
            return result.class_name, result.confidence
        
        # Warmup
        for _ in range(5):
            full_pipeline(sample_frame_hd)
        
        # Measure
        times = []
        for _ in range(20):
            start = time.perf_counter()
            result = full_pipeline(sample_frame_hd)
            elapsed_ms = (time.perf_counter() - start) * 1000
            times.append(elapsed_ms)
        
        mean_time = np.mean(times)
        std_time = np.std(times)
        
        stats = {
            'mean': mean_time,
            'std': std_time,
            'min': np.min(times),
            'max': np.max(times),
            'times': times
        }
        
        print(f"\n{'='*60}")
        print(f"FULL PIPELINE (ROI → inference → result)")
        print(f"{'='*60}")
        print(f"Mean: {mean_time:.3f}ms ± {std_time:.3f}ms")
        print(f"Min:  {np.min(times):.3f}ms")
        print(f"Max:  {np.max(times):.3f}ms")
        print(f"P95:  {np.percentile(times, 95):.3f}ms")
        print(f"P99:  {np.percentile(times, 99):.3f}ms")
        print(f"{'='*60}")
        
        record_latency("TestEndToEndLatency", "full_pipeline_roi_to_result", stats)
        
        # Pipeline should complete in reasonable time for real-time use
        # Target: < 100ms for 10 FPS minimum
        assert mean_time < THRESHOLDS['full_pipeline'], f"Full pipeline should be < {THRESHOLDS['full_pipeline']}ms, got {mean_time:.3f}ms"

    def test_pipeline_with_timing_info(self, pipeline, sample_frame_hd):
        """Test that pipeline returns detailed timing breakdown."""
        import cv2
        
        roi = sample_frame_hd[90:630, 1100:1640]
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        
        result = pipeline.predict(roi_rgb, collect_timing=True)
        
        assert result.timing is not None
        print(f"\nTiming breakdown:")
        print(f"  Resize:      {result.timing.resize_ms:.3f}ms")
        print(f"  Normalize:   {result.timing.normalize_ms:.3f}ms")
        print(f"  Inference:   {result.timing.inference_ms:.3f}ms")
        print(f"  Postprocess: {result.timing.postprocess_ms:.3f}ms")
        print(f"  Total:       {result.timing.total_ms:.3f}ms")
        
        # Record individual timing breakdown
        record_latency("TestEndToEndLatency", "timing_resize", {'mean': result.timing.resize_ms, 'std': 0, 'min': result.timing.resize_ms, 'max': result.timing.resize_ms, 'times': [result.timing.resize_ms]})
        record_latency("TestEndToEndLatency", "timing_normalize", {'mean': result.timing.normalize_ms, 'std': 0, 'min': result.timing.normalize_ms, 'max': result.timing.normalize_ms, 'times': [result.timing.normalize_ms]})
        record_latency("TestEndToEndLatency", "timing_inference", {'mean': result.timing.inference_ms, 'std': 0, 'min': result.timing.inference_ms, 'max': result.timing.inference_ms, 'times': [result.timing.inference_ms]})
        record_latency("TestEndToEndLatency", "timing_postprocess", {'mean': result.timing.postprocess_ms, 'std': 0, 'min': result.timing.postprocess_ms, 'max': result.timing.postprocess_ms, 'times': [result.timing.postprocess_ms]})
        record_latency("TestEndToEndLatency", "timing_total", {'mean': result.timing.total_ms, 'std': 0, 'min': result.timing.total_ms, 'max': result.timing.total_ms, 'times': [result.timing.total_ms]})


class TestLatencyRegression:
    """
    Regression tests to catch performance degradation.
    Uses the module-level THRESHOLDS dict which is platform-aware.
    """

    @pytest.fixture(scope="class")
    def pipeline(self):
        """Setup inference pipeline."""
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "rps-model-mobilenetv2-035-224-optimised.tflite"
        )
        return InferencePipeline(model_path)

    def test_resize_regression(self, pipeline):
        """Ensure resize hasn't regressed beyond threshold."""
        img = np.random.randint(0, 255, (540, 540, 3), dtype=np.uint8)
        
        times = []
        for _ in range(20):
            start = time.perf_counter()
            resize_image(img, target_size=224)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        mean_time = np.mean(times[5:])  # Skip warmup
        stats = {'mean': mean_time, 'std': np.std(times[5:]), 'min': np.min(times[5:]), 'max': np.max(times[5:]), 'times': times[5:]}
        record_latency("TestLatencyRegression", "resize_540", stats)
        
        assert mean_time < THRESHOLDS['resize'], \
            f"Resize regression: {mean_time:.2f}ms > {THRESHOLDS['resize']}ms threshold"

    def test_normalize_regression(self, pipeline):
        """Ensure normalization hasn't regressed beyond threshold."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        times = []
        for _ in range(20):
            start = time.perf_counter()
            normalize_image(img)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        mean_time = np.mean(times[5:])
        stats = {'mean': mean_time, 'std': np.std(times[5:]), 'min': np.min(times[5:]), 'max': np.max(times[5:]), 'times': times[5:]}
        record_latency("TestLatencyRegression", "normalize_224", stats)
        
        assert mean_time < THRESHOLDS['normalize'], \
            f"Normalize regression: {mean_time:.2f}ms > {THRESHOLDS['normalize']}ms threshold"

    def test_inference_regression(self, pipeline):
        """Ensure inference hasn't regressed beyond threshold."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        times = []
        for _ in range(20):
            start = time.perf_counter()
            pipeline.predict(img, collect_timing=False)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        mean_time = np.mean(times[5:])
        stats = {'mean': mean_time, 'std': np.std(times[5:]), 'min': np.min(times[5:]), 'max': np.max(times[5:]), 'times': times[5:]}
        record_latency("TestLatencyRegression", "inference_224", stats)
        
        assert mean_time < THRESHOLDS['inference'], \
            f"Inference regression: {mean_time:.2f}ms > {THRESHOLDS['inference']}ms threshold"

    def test_encode_regression(self):
        """Ensure JPEG encoding hasn't regressed beyond threshold."""
        import cv2
        
        frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        
        times = []
        for _ in range(20):
            start = time.perf_counter()
            cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        mean_time = np.mean(times[5:])
        stats = {'mean': mean_time, 'std': np.std(times[5:]), 'min': np.min(times[5:]), 'max': np.max(times[5:]), 'times': times[5:]}
        record_latency("TestLatencyRegression", "jpeg_encode_hd_q80", stats)
        
        assert mean_time < THRESHOLDS['encode'], \
            f"Encode regression: {mean_time:.2f}ms > {THRESHOLDS['encode']}ms threshold"
