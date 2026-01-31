# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AntiAI is a Python library for protecting images against unauthorized AI training, style mimicry, and content theft. It implements three core protection mechanisms:
- **Adversarial Protection** - PGD-based imperceptible perturbations that confuse AI models
- **Invisible Watermarking** - DWT-DCT based watermarks surviving compression
- **Metadata Management** - Complete authorship and copyright tracking

Protected images use a custom `.antiAI` binary format with structured chunks for metadata, watermarks, and image data.

## Commands

```bash
# Install for development
pip install -e ".[dev]"
pre-commit install

# Run all tests
pytest test/ -v

# Run tests with coverage
pytest test/ -v --cov=antiai --cov-report=html

# Run specific test file
pytest test/test_encoder.py -v

# Run tests matching pattern
pytest test/ -v -k "watermark"

# Exclude slow tests
pytest test/ -v -m "not slow"

# Format code
black src/ test/

# Lint (with auto-fix)
ruff check --fix src/ test/

# Sort imports
isort src/ test/

# Type check
mypy src/antiai

# Run all quality checks
pre-commit run --all-files
```

## Architecture

### Core Components (`src/antiai/`)

- **core/encoder.py** - `AntiAIEncoder` class orchestrates protection (adversarial + watermark + metadata)
- **core/decoder.py** - `AntiAIDecoder` extracts protected images and verifies integrity
- **core/format_spec.py** - Binary format specification: magic bytes, headers, chunk structure
- **protection/adversarial.py** - `AdversarialProtection` using Projected Gradient Descent (L∞ bounded)
- **protection/watermark.py** - `InvisibleWatermark` using DWT-DCT mid-frequency embedding
- **protection/metadata.py** - `MetadataBuilder` for authorship/copyright tracking
- **validation/verify.py** - `ProtectionVerifier` for comprehensive file validation

### Binary Format Structure

```
[HEADER - 512 bytes]    Magic: "ANTIAI\x00\x01", version, dimensions, protection flags
[METADATA CHUNK]        Author, copyright, creation date, protection details
[WATERMARK CHUNK]       Invisible watermark data
[IMAGE DATA CHUNK]      PNG-compressed protected image
[SIGNATURE - 256 bytes] SHA-256 integrity signature
```

### Protection Levels (0-10)

| Level | Use Case | Quality Impact |
|-------|----------|----------------|
| 0-2   | Basic protection | Imperceptible |
| 3-5   | General use | Very minor |
| 6-8   | Professional work | Minor |
| 9-10  | High-value art | Noticeable |

## Code Style

- **Line length**: 100 characters (Black)
- **Type hints**: Required on all functions (mypy strict mode)
- **Docstrings**: Google-style with Args, Returns, Raises, Example
- **Imports**: Sorted with isort (Black profile)

## Test Fixtures

Available fixtures in `test/conftest.py`:
- `sample_image_rgb` - 256x256 RGB with gradients/patterns
- `sample_image_grayscale` - 256x256 grayscale
- `sample_image_medium` - 512x512 with texture
- `sample_image_large` - 1024x1024 with radial gradient
- `test_data_dir` - Temporary directory for test outputs
- `cleanup_output_files` - Auto-cleanup fixture for I/O tests
