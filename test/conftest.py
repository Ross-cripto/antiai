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


@pytest.fixture(scope="session")
def sample_image_medium() -> np.ndarray:
    """Create a medium-sized test image (512x512) with gradients and texture."""
    size = 512
    image = np.zeros((size, size, 3), dtype=np.uint8)

    # Create gradient pattern
    for i in range(size):
        image[i, :, 0] = int(255 * i / size)  # R gradient vertical
        image[:, i, 1] = int(255 * i / size)  # G gradient horizontal

    # Add diagonal blue gradient
    for i in range(size):
        for j in range(size):
            image[i, j, 2] = int(255 * (i + j) / (2 * size))

    # Add some texture (noise)
    noise = np.random.randint(0, 15, (size, size, 3), dtype=np.uint8)
    image = np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)

    return image


@pytest.fixture(scope="session")
def sample_image_large() -> np.ndarray:
    """Create a large test image (1024x1024) with radial gradient."""
    size = 1024
    image = np.zeros((size, size, 3), dtype=np.uint8)

    # Create radial gradient (simulates photo-like content)
    center = (size // 2, size // 2)
    max_dist = np.sqrt(2) * size / 2

    for i in range(size):
        for j in range(size):
            dist = np.sqrt((i - center[0]) ** 2 + (j - center[1]) ** 2)
            val = int(255 * max(0, 1 - dist / max_dist))
            image[i, j] = [val, val // 2, 255 - val]

    return image


@pytest.fixture(scope="session")
def gradient_image() -> np.ndarray:
    """Create smooth gradient test image (512x512)."""
    h, w = 512, 512
    image = np.zeros((h, w, 3), dtype=np.uint8)

    # Smooth diagonal gradient
    for i in range(h):
        for j in range(w):
            image[i, j] = [
                int(255 * i / h),
                int(255 * j / w),
                int(255 * (i + j) / (h + w)),
            ]
    return image


@pytest.fixture(scope="session")
def illustration_image() -> np.ndarray:
    """Create flat-color illustration-style test image (512x512)."""
    image = np.ones((512, 512, 3), dtype=np.uint8) * 255

    # Draw colored shapes (simulates illustration style)
    image[50:150, 50:150] = [255, 0, 0]  # Red square
    image[200:350, 100:300] = [0, 255, 0]  # Green rectangle
    image[350:450, 350:450] = [0, 0, 255]  # Blue square
    image[100:200, 300:450] = [255, 255, 0]  # Yellow rectangle

    return image
