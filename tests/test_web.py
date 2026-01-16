# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo

import pytest
import sys
import os

# Add the parent directory to the path so we can import the modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestFlaskApp:
    """Tests for Flask application structure.
    
    Note: Full Flask app testing requires the camera and model to be available.
    These tests verify the application file structure without importing the full app.
    """

    def test_web_app_file_exists(self):
        """Test that the web app file exists."""
        app_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "bb_rps_play_web.py"
        )
        assert os.path.exists(app_path)

    def test_web_app_imports_flask(self):
        """Test that the web app imports Flask."""
        app_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "bb_rps_play_web.py"
        )
        with open(app_path, 'r') as f:
            content = f.read()
        assert 'from flask import' in content or 'import flask' in content

    def test_web_app_has_routes(self):
        """Test that the web app defines routes."""
        app_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "bb_rps_play_web.py"
        )
        with open(app_path, 'r') as f:
            content = f.read()
        assert '@app.route("/")' in content
        assert '@app.route("/train")' in content
        assert '@app.route("/video_feed")' in content


class TestTemplates:
    """Tests for template files existence."""

    def test_index_template_exists(self):
        """Test that index.html template exists."""
        template_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "templates",
            "index.html"
        )
        assert os.path.exists(template_path)

    def test_train_template_exists(self):
        """Test that train.html template exists."""
        template_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "templates",
            "train.html"
        )
        assert os.path.exists(template_path)


class TestStaticFiles:
    """Tests for static files existence."""

    def test_css_style_exists(self):
        """Test that main stylesheet exists."""
        css_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static",
            "css",
            "style.css"
        )
        assert os.path.exists(css_path)

    def test_js_rps_exists(self):
        """Test that main JavaScript file exists."""
        js_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static",
            "js",
            "rock-paper-scissors.js"
        )
        assert os.path.exists(js_path)

    def test_socket_io_exists(self):
        """Test that socket.io library exists."""
        js_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static",
            "js",
            "socket.io.min.js"
        )
        assert os.path.exists(js_path)


class TestROIPercentageCalculations:
    """Tests for ROI percentage calculations used in templates."""

    def test_roi_percentage_calculations(self):
        """Test that ROI percentages are calculated correctly."""
        # Simulate the calculation done in the index route
        import bb_rps_capture as capture
        
        x1, y1, x2, y2 = capture.roi_coords
        rs = capture.roi_size
        
        left_percent = (x1 / capture.cap_width) * 100
        width_percent = (rs / capture.cap_width) * 100
        top_percent = (y1 / capture.cap_height) * 100
        height_percent = (rs / capture.cap_height) * 100
        
        # All percentages should be between 0 and 100
        assert 0 <= left_percent <= 100
        assert 0 <= width_percent <= 100
        assert 0 <= top_percent <= 100
        assert 0 <= height_percent <= 100
        
        # ROI should not extend beyond frame
        assert left_percent + width_percent <= 100
        assert top_percent + height_percent <= 100
