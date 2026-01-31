# Contributing to AntiAI

Thank you for your interest in contributing to AntiAI! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Code Style Guidelines](#code-style-guidelines)
- [Testing](#testing)
- [Pull Request Process](#pull-request-process)
- [Issue Reporting](#issue-reporting)

## Code of Conduct

Please be respectful and constructive in all interactions. We are committed to providing a welcoming environment for everyone.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/antiai.git
   cd antiai
   ```
3. Add the upstream remote:
   ```bash
   git remote add upstream https://github.com/miguel/antiai.git
   ```

## Development Setup

### Prerequisites

- Python 3.9 or higher
- pip or uv package manager
- Git

### Installation

1. Create a virtual environment:
   ```bash
   # Using uv (recommended)
   uv venv
   source .venv/bin/activate

   # Or using standard venv
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   .\venv\Scripts\activate   # Windows
   ```

2. Install development dependencies:
   ```bash
   # Using uv
   uv pip install -e ".[dev]"

   # Or using pip
   pip install -e ".[dev]"
   ```

3. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

4. Verify installation:
   ```bash
   pytest test/ -v
   ```

### Optional Dependencies

For benchmarking:
```bash
pip install -e ".[benchmark]"
```

For documentation:
```bash
pip install -e ".[docs]"
```

## Code Style Guidelines

We use automated tools to maintain consistent code style:

### Black (Code Formatter)

All Python code must be formatted with Black:
```bash
black src/ test/
```

Configuration in `pyproject.toml`:
- Line length: 100 characters
- Target Python versions: 3.9, 3.10, 3.11, 3.12

### Ruff (Linter)

Code must pass Ruff linting:
```bash
ruff check src/ test/
```

To automatically fix issues:
```bash
ruff check --fix src/ test/
```

### isort (Import Sorting)

Imports should be sorted:
```bash
isort src/ test/
```

### mypy (Type Checking)

All code must pass type checking:
```bash
mypy src/antiai
```

Type hints are required for:
- All function arguments
- All function return types
- Class attributes

### Docstrings

Follow Google-style docstrings:

```python
def function_name(arg1: str, arg2: int = 10) -> bool:
    """
    Brief description of function.

    Longer description if needed, explaining the purpose
    and behavior in more detail.

    Args:
        arg1: Description of arg1
        arg2: Description of arg2 (default: 10)

    Returns:
        Description of return value

    Raises:
        ValueError: When arg1 is empty
        TypeError: When arg2 is not an integer

    Example:
        >>> result = function_name("test", 5)
        >>> result
        True
    """
```

### Pre-commit Hooks

Pre-commit runs automatically on `git commit`. To run manually:
```bash
pre-commit run --all-files
```

## Testing

### Running Tests

Run all tests:
```bash
pytest test/ -v
```

Run with coverage:
```bash
pytest test/ -v --cov=antiai --cov-report=html
```

Run specific test file:
```bash
pytest test/test_watermark.py -v
```

Run tests matching a pattern:
```bash
pytest test/ -v -k "watermark"
```

### Writing Tests

- Place tests in the `test/` directory
- Name test files `test_*.py`
- Name test classes `Test*`
- Name test functions `test_*`
- Use pytest fixtures from `conftest.py`

Example test structure:

```python
"""Tests for new_feature module."""

import numpy as np
import pytest
from antiai import NewFeature


class TestNewFeature:
    """Test suite for NewFeature class."""

    def test_basic_functionality(self, sample_image_rgb):
        """Test basic feature functionality."""
        feature = NewFeature()
        result = feature.process(sample_image_rgb)

        assert result is not None
        assert result.shape == sample_image_rgb.shape

    @pytest.mark.parametrize("param", [1, 5, 10])
    def test_different_parameters(self, sample_image_rgb, param):
        """Test with different parameter values."""
        feature = NewFeature(param=param)
        result = feature.process(sample_image_rgb)

        assert result is not None
```

### Test Categories

| Category | Description | Command |
|----------|-------------|---------|
| Unit | Test individual functions | `pytest test/test_watermark.py` |
| Integration | Test component interactions | `pytest test/test_integration.py` |
| Robustness | Test survival through transforms | `pytest test/test_robustness.py` |
| Benchmark | Performance measurements | `pytest test/test_benchmarks.py` |

Mark slow tests:
```python
@pytest.mark.slow
def test_large_image_processing():
    ...
```

Run excluding slow tests:
```bash
pytest test/ -v -m "not slow"
```

## Pull Request Process

### Before Submitting

1. Sync with upstream:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. Make your changes following code style guidelines

4. Run the full test suite:
   ```bash
   pytest test/ -v
   ```

5. Run all linters:
   ```bash
   black src/ test/
   ruff check src/ test/
   mypy src/antiai
   ```

### Submitting

1. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

2. Create a Pull Request on GitHub

3. Fill out the PR template:
   - Description of changes
   - Related issue numbers
   - Testing performed
   - Screenshots (if applicable)

### PR Requirements

- All tests must pass
- Code coverage should not decrease
- All linters must pass
- At least one reviewer approval
- No merge conflicts

### After Review

- Address all feedback
- Push additional commits (don't force-push)
- Request re-review when ready

## Issue Reporting

### Bug Reports

Include:
- AntiAI version (`pip show antiai`)
- Python version (`python --version`)
- Operating system
- Minimal reproducible example
- Expected vs actual behavior
- Full error traceback

Template:
```markdown
**Version Information**
- AntiAI: 0.1.0
- Python: 3.11.0
- OS: macOS 14.0

**Description**
Clear description of the bug.

**Steps to Reproduce**
1. ...
2. ...
3. ...

**Expected Behavior**
What should happen.

**Actual Behavior**
What actually happens.

**Code Example**
```python
from antiai import AntiAIEncoder
# Minimal code to reproduce
```

**Error Traceback**
```
Full traceback here
```
```

### Feature Requests

Include:
- Clear description of the feature
- Use case / motivation
- Proposed implementation (optional)
- Alternatives considered

### Questions

For questions about usage:
1. Check the documentation
2. Search existing issues
3. Open a new issue with the "question" label

---

## Recognition

Contributors will be recognized in:
- CHANGELOG.md for specific contributions
- README.md acknowledgments section (significant contributions)

Thank you for contributing to AntiAI!
