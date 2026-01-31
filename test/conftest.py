"""
Pytest configuration and fixtures.

This module provides common fixtures used across all tests.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory) -> Path:
    """Create temporary directory for test data."""
    data_dir = tmp_path_factory.mktemp("test_data")
    return data_dir


@pytest.fixture(scope="session")
def sample_image_rgb() -> np.ndarray:
    """Create a sample RGB image for testing."""
    # Create a colorful test pattern
    image = np.zeros((256, 256, 3), dtype=np.uint8)

    # Red gradient
    image[:, :, 0] = np.linspace(0, 255, 256, dtype=np.uint8).reshape(1, -1)

    # Green gradient
    image[:, :, 1] = np.linspace(0, 255, 256, dtype=np.uint8).reshape(-1, 1)

    # Blue checkerboard
    for i in range(0, 256, 32):
        for j in range(0, 256, 32):
            if (i // 32 + j // 32) % 2 == 0:
                image[i : i + 32, j : j + 32, 2] = 255

    return image


@pytest.fixture(scope="session")
def sample_image_grayscale() -> np.ndarray:
    """Create a sample grayscale image for testing."""
    # Create a gradient
    image = np.linspace(0, 255, 256 * 256, dtype=np.uint8).reshape(256, 256)
    return image


@pytest.fixture
def sample_image_file(test_data_dir, sample_image_rgb) -> Path:
    """Create a sample image file."""
    file_path = test_data_dir / "sample.png"
    Image.fromarray(sample_image_rgb).save(file_path)
    return file_path


@pytest.fixture
def sample_metadata_dict() -> dict:
    """Sample metadata dictionary for testing."""
    return {
        "version": "1.0",
        "author": {"name": "Test Author", "email": "test@example.com"},
        "title": "Test Image",
        "description": "A test image for unit tests",
        "copyright": {
            "statement": "© 2025 Test Author",
            "license": "All Rights Reserved",
            "usage_terms": "For testing only",
            "year": 2025,
        },
        "do_not_train": True,
        "do_not_scrape": True,
    }


@pytest.fixture
def cleanup_output_files():
    """Cleanup fixture that removes test output files after tests."""
    created_files = []

    def track_file(file_path: Path):
        created_files.append(file_path)
        return file_path

    yield track_file

    # Cleanup
    for file_path in created_files:
        if file_path.exists():
            file_path.unlink()
