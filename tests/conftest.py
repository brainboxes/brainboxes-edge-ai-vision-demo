# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo

import pytest
import numpy as np
import sys
import os
import json
import platform
from datetime import datetime

# Add the parent directory to the path so we can import the modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# Latency Results Storage
# =============================================================================

LATENCY_RESULTS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "latency_results.json"
)


def get_system_info():
    """Collect system information for the results."""
    return {
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "is_embedded_arm": platform.machine() == 'aarch64' and platform.system() == 'Linux',
    }


def load_latency_results():
    """Load existing latency results from file."""
    if os.path.exists(LATENCY_RESULTS_FILE):
        try:
            with open(LATENCY_RESULTS_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"runs": []}
    return {"runs": []}


def save_latency_results(results):
    """Save latency results to file."""
    with open(LATENCY_RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)


class LatencyResultsCollector:
    """Collects latency measurements during test runs."""
    
    def __init__(self):
        self.measurements = {}
        self.start_time = datetime.now().isoformat()
    
    def record(self, test_name: str, metric_name: str, stats: dict):
        """Record a latency measurement."""
        key = f"{test_name}:{metric_name}"
        self.measurements[key] = {
            "test": test_name,
            "metric": metric_name,
            "mean_ms": round(stats.get('mean', 0), 3),
            "std_ms": round(stats.get('std', 0), 3),
            "min_ms": round(stats.get('min', 0), 3),
            "max_ms": round(stats.get('max', 0), 3),
            "p95_ms": round(np.percentile(stats.get('times', [0]), 95), 3) if 'times' in stats else None,
            "p99_ms": round(np.percentile(stats.get('times', [0]), 99), 3) if 'times' in stats else None,
        }
    
    def save(self):
        """Save all collected measurements to the results file."""
        if not self.measurements:
            return
        
        results = load_latency_results()
        
        run_data = {
            "timestamp": self.start_time,
            "system_info": get_system_info(),
            "measurements": self.measurements,
        }
        
        results["runs"].append(run_data)
        
        # Keep only the last 100 runs to avoid file bloat
        if len(results["runs"]) > 100:
            results["runs"] = results["runs"][-100:]
        
        save_latency_results(results)
        print(f"\n📊 Latency results saved to: {LATENCY_RESULTS_FILE}")


# Global collector instance - will be set per session
_latency_collector = None


@pytest.fixture(scope="session")
def latency_collector():
    """Provides access to the latency results collector."""
    global _latency_collector
    if _latency_collector is None:
        _latency_collector = LatencyResultsCollector()
    return _latency_collector


def pytest_sessionstart(session):
    """Called after the Session object has been created."""
    global _latency_collector
    _latency_collector = LatencyResultsCollector()


def pytest_sessionfinish(session, exitstatus):
    """Called after whole test run finished, right before returning the exit status."""
    global _latency_collector
    if _latency_collector is not None:
        _latency_collector.save()


@pytest.fixture
def sample_predictions():
    """Sample prediction array mimicking model output."""
    # Shape (1, 6) with logits for each class
    # CLASS_NAMES = ('bb-400', 'none', 'paper', 'rock', 'scissors', 'swear')
    return np.array([[0.1, 0.1, 0.8, 0.1, 0.1, 0.1]])  # paper has highest score


@pytest.fixture
def rock_prediction():
    """Prediction array where rock has the highest score."""
    return np.array([[0.1, 0.1, 0.1, 0.9, 0.1, 0.1]])  # rock has highest score


@pytest.fixture
def scissors_prediction():
    """Prediction array where scissors has the highest score."""
    return np.array([[0.1, 0.1, 0.1, 0.1, 0.9, 0.1]])  # scissors has highest score


@pytest.fixture
def sample_image_224():
    """Create a 224x224 RGB image (model input size)."""
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def sample_image():
    """Alias for sample_image_224 for backwards compatibility."""
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_540():
    """Create a 540x540 RGB image (typical ROI size for HD camera)."""
    return np.random.randint(0, 255, (540, 540, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_1080():
    """Create a 1080x1080 RGB image (large ROI)."""
    return np.random.randint(0, 255, (1080, 1080, 3), dtype=np.uint8)


@pytest.fixture
def sample_frame():
    """Create a sample camera frame for testing (HD resolution)."""
    return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def sample_frame_hd():
    """Create a 1920x1080 BGR frame (HD camera resolution)."""
    return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
