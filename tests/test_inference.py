# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo
#
# Tests for refactored inference pipeline
# These demonstrate how the separated stages are easier to test

import pytest
import numpy as np
import tensorflow as tf
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bb_rps_inference import (
    # Pure functions - easy to test in isolation
    resize_image,
    normalize_image,
    postprocess_predictions,
    # Data classes
    TimingInfo,
    PredictionResult,
    # Constants
    CLASS_NAMES,
    DEFAULT_IMG_SIZE,
)


class TestResizeImage:
    """Tests for the resize_image pure function."""

    def test_no_resize_when_correct_size(self):
        """Image at target size should pass through unchanged."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = resize_image(img, target_size=224)
        assert result.shape == (224, 224, 3)

    def test_resize_from_540_to_224(self):
        """Should resize 540x540 to 224x224."""
        img = np.random.randint(0, 255, (540, 540, 3), dtype=np.uint8)
        result = resize_image(img, target_size=224)
        assert result.shape == (224, 224, 3)

    def test_resize_from_1080_to_224(self):
        """Should resize 1080x1080 to 224x224."""
        img = np.random.randint(0, 255, (1080, 1080, 3), dtype=np.uint8)
        result = resize_image(img, target_size=224)
        assert result.shape == (224, 224, 3)

    def test_resize_non_square(self):
        """Should handle non-square images."""
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = resize_image(img, target_size=224)
        assert result.shape == (224, 224, 3)

    def test_resize_preserves_channels(self):
        """Should preserve 3 color channels."""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = resize_image(img, target_size=50)
        assert result.shape[2] == 3

    def test_resize_custom_target_size(self):
        """Should respect custom target size."""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = resize_image(img, target_size=128)
        assert result.shape == (128, 128, 3)

    def test_resize_returns_tensor(self):
        """Should return a TensorFlow tensor."""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = resize_image(img, target_size=50)
        assert isinstance(result, tf.Tensor)


class TestNormalizeImage:
    """Tests for the normalize_image pure function."""

    def test_adds_batch_dimension(self):
        """Should add batch dimension (shape becomes 4D)."""
        img = tf.constant(np.random.rand(224, 224, 3).astype(np.float32))
        result = normalize_image(img)
        assert len(result.shape) == 4
        assert result.shape[0] == 1

    def test_output_is_float32(self):
        """Output should be float32."""
        img = tf.constant(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        result = normalize_image(img)
        assert result.dtype == tf.float32

    def test_values_normalized_to_0_1(self):
        """Values should be in range [0, 1]."""
        img = tf.constant(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        result = normalize_image(img)
        assert tf.reduce_min(result) >= 0.0
        assert tf.reduce_max(result) <= 1.0

    def test_zero_stays_zero(self):
        """Black pixels (0) should normalize to 0.0."""
        img = tf.constant(np.zeros((10, 10, 3), dtype=np.uint8))
        result = normalize_image(img)
        assert tf.reduce_max(result) == 0.0

    def test_255_becomes_one(self):
        """White pixels (255) should normalize to 1.0."""
        img = tf.constant(np.full((10, 10, 3), 255, dtype=np.uint8))
        result = normalize_image(img)
        assert tf.reduce_min(result) == 1.0

    def test_128_becomes_half(self):
        """Mid-gray (128) should normalize to ~0.5."""
        img = tf.constant(np.full((10, 10, 3), 128, dtype=np.uint8))
        result = normalize_image(img)
        expected = 128 / 255.0
        assert np.allclose(result.numpy(), expected, atol=0.01)

    def test_preserves_spatial_dimensions(self):
        """Should preserve height and width."""
        img = tf.constant(np.random.rand(100, 200, 3).astype(np.float32))
        result = normalize_image(img)
        assert result.shape[1] == 100
        assert result.shape[2] == 200
        assert result.shape[3] == 3


class TestPostprocessPredictions:
    """Tests for the postprocess_predictions pure function."""

    def test_returns_correct_class_paper(self):
        """Should return 'paper' when paper has highest logit."""
        # CLASS_NAMES = ('bb-400', 'none', 'paper', 'rock', 'scissors', 'swear')
        predictions = np.array([[0.1, 0.1, 2.0, 0.1, 0.1, 0.1]])  # paper at index 2
        class_name, confidence, probs = postprocess_predictions(predictions)
        assert class_name == "paper"

    def test_returns_correct_class_rock(self):
        """Should return 'rock' when rock has highest logit."""
        predictions = np.array([[0.1, 0.1, 0.1, 2.0, 0.1, 0.1]])  # rock at index 3
        class_name, confidence, probs = postprocess_predictions(predictions)
        assert class_name == "rock"

    def test_returns_correct_class_scissors(self):
        """Should return 'scissors' when scissors has highest logit."""
        predictions = np.array([[0.1, 0.1, 0.1, 0.1, 2.0, 0.1]])  # scissors at index 4
        class_name, confidence, probs = postprocess_predictions(predictions)
        assert class_name == "scissors"

    def test_probabilities_sum_to_one(self):
        """Probabilities should sum to 1.0."""
        predictions = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        class_name, confidence, probs = postprocess_predictions(predictions)
        assert np.isclose(np.sum(probs), 1.0, atol=0.001)

    def test_confidence_matches_winning_class(self):
        """Confidence should be probability of the winning class."""
        predictions = np.array([[0.0, 0.0, 0.0, 10.0, 0.0, 0.0]])  # rock dominates
        class_name, confidence, probs = postprocess_predictions(predictions)
        assert class_name == "rock"
        assert confidence == probs[0, 3]

    def test_high_confidence_for_dominant_class(self):
        """Strong prediction should give high confidence."""
        predictions = np.array([[0.0, 0.0, 0.0, 100.0, 0.0, 0.0]])  # rock very dominant
        class_name, confidence, probs = postprocess_predictions(predictions)
        assert confidence > 0.99

    def test_low_confidence_for_uncertain_prediction(self):
        """Equal logits should give ~uniform distribution."""
        predictions = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])  # all equal
        class_name, confidence, probs = postprocess_predictions(predictions)
        # With 6 equal classes, each should be ~1/6 ≈ 0.167
        assert 0.15 < confidence < 0.18

    def test_all_classes_can_win(self):
        """Each class should be able to win."""
        for i, expected_class in enumerate(CLASS_NAMES):
            predictions = np.zeros((1, 6))
            predictions[0, i] = 10.0  # Make this class dominant
            class_name, confidence, probs = postprocess_predictions(predictions)
            assert class_name == expected_class

    def test_custom_class_names(self):
        """Should work with custom class names."""
        custom_classes = ('cat', 'dog', 'bird')
        predictions = np.array([[0.1, 2.0, 0.1]])  # dog wins
        class_name, confidence, probs = postprocess_predictions(predictions, custom_classes)
        assert class_name == "dog"


class TestTimingInfo:
    """Tests for the TimingInfo data class."""

    def test_default_values_are_zero(self):
        """Default timing values should be zero."""
        timing = TimingInfo()
        assert timing.resize_ms == 0.0
        assert timing.normalize_ms == 0.0
        assert timing.inference_ms == 0.0
        assert timing.postprocess_ms == 0.0

    def test_total_ms_calculation(self):
        """Total should be sum of all stages."""
        timing = TimingInfo(
            resize_ms=1.0,
            normalize_ms=2.0,
            inference_ms=3.0,
            postprocess_ms=4.0
        )
        assert timing.total_ms == 10.0

    def test_individual_timing_assignment(self):
        """Should be able to set individual timings."""
        timing = TimingInfo()
        timing.resize_ms = 5.5
        assert timing.resize_ms == 5.5


class TestPredictionResult:
    """Tests for the PredictionResult data class."""

    def test_contains_all_fields(self):
        """Should contain all expected fields."""
        result = PredictionResult(
            class_name="rock",
            confidence=0.95,
            raw_predictions=np.array([[0.1, 0.1, 0.1, 0.9, 0.1, 0.1]]),
            probabilities=np.array([[0.05, 0.05, 0.05, 0.75, 0.05, 0.05]])
        )
        assert result.class_name == "rock"
        assert result.confidence == 0.95
        assert result.raw_predictions is not None
        assert result.probabilities is not None

    def test_timing_is_optional(self):
        """Timing should be optional (None by default)."""
        result = PredictionResult(
            class_name="paper",
            confidence=0.8,
            raw_predictions=np.array([[0]]),
            probabilities=np.array([[1.0]])
        )
        assert result.timing is None

    def test_timing_can_be_attached(self):
        """Should be able to attach timing info."""
        timing = TimingInfo(inference_ms=42.0)
        result = PredictionResult(
            class_name="scissors",
            confidence=0.9,
            raw_predictions=np.array([[0]]),
            probabilities=np.array([[1.0]]),
            timing=timing
        )
        assert result.timing.inference_ms == 42.0


class TestPipelineIntegration:
    """Integration tests for the full pipeline."""

    @pytest.fixture(scope="class")
    def pipeline(self):
        """Create pipeline with real model."""
        from bb_rps_inference import InferencePipeline
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "rps-model-mobilenetv2-035-224-optimised.tflite"
        )
        return InferencePipeline(model_path)

    def test_pipeline_predict_returns_result(self, pipeline):
        """Pipeline should return a PredictionResult."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = pipeline.predict(img)
        assert isinstance(result, PredictionResult)

    def test_pipeline_result_has_valid_class(self, pipeline):
        """Result should have a valid class name."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = pipeline.predict(img)
        assert result.class_name in CLASS_NAMES

    def test_pipeline_result_has_confidence(self, pipeline):
        """Result should have confidence between 0 and 1."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = pipeline.predict(img)
        assert 0.0 <= result.confidence <= 1.0

    def test_pipeline_result_has_timing(self, pipeline):
        """Result should include timing information."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = pipeline.predict(img, collect_timing=True)
        assert result.timing is not None
        assert result.timing.inference_ms > 0

    def test_pipeline_handles_different_sizes(self, pipeline):
        """Pipeline should handle various input sizes."""
        for size in [100, 224, 540, 1080]:
            img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
            result = pipeline.predict(img)
            assert result.class_name in CLASS_NAMES

    def test_individual_stages_accessible(self, pipeline):
        """Individual stages should be accessible for testing."""
        img = np.random.randint(0, 255, (540, 540, 3), dtype=np.uint8)
        
        # Test each stage individually
        resized = pipeline.resize(img)
        assert resized.shape == (224, 224, 3)
        
        normalized = pipeline.normalize(resized)
        assert normalized.shape == (1, 224, 224, 3)
        
        predictions = pipeline.infer(normalized)
        assert predictions.shape == (1, 6)
        
        class_name, confidence, probs = pipeline.postprocess(predictions)
        assert class_name in CLASS_NAMES


class TestBackwardsCompatibility:
    """Tests ensuring backwards compatibility with existing code."""

    @pytest.fixture(scope="class", autouse=True)
    def setup_module(self):
        """Setup the module-level pipeline."""
        from bb_rps_inference import setup
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "rps-model-mobilenetv2-035-224-optimised.tflite"
        )
        setup(model_path)

    def test_predict_move_returns_array(self):
        """predict_move should return numpy array."""
        from bb_rps_inference import predict_move
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = predict_move(img)
        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 6)

    def test_get_class_and_score_returns_tuple(self):
        """get_class_and_score should return (class_name, scores)."""
        from bb_rps_inference import predict_move, get_class_and_score
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        predictions = predict_move(img)
        class_name, scores = get_class_and_score(predictions)
        assert isinstance(class_name, str)
        assert class_name in CLASS_NAMES
