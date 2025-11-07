# Contributing to Timbre Watermarking

Thank you for your interest in contributing to this project!

## How to Contribute

### Reporting Issues

- Check existing issues before creating a new one
- Use clear, descriptive titles
- Include steps to reproduce bugs
- Provide system information (OS, Python version, etc.)

### Code Contributions

1. **Fork the repository**

   ```bash
   git clone https://github.com/your-username/timbre-watermarking.git
   cd timbre-watermarking
   ```

2. **Create a feature branch**

   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**

   - Follow existing code style
   - Add docstrings to new functions
   - Include type hints where appropriate
   - Add tests for new functionality

4. **Run tests**

   ```bash
   python tests/test_watermarking.py
   ```

5. **Commit your changes**

   ```bash
   git add .
   git commit -m "Add feature: description"
   ```

6. **Push and create pull request**
   ```bash
   git push origin feature/your-feature-name
   ```

## Development Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install in development mode
pip install -e .

# Install development dependencies
pip install pytest black flake8 mypy
```

## Code Style

- Follow PEP 8
- Use meaningful variable names
- Keep functions focused and small
- Add comments for complex logic
- Use type hints for function signatures

### Example:

```python
def calculate_snr(original: torch.Tensor, watermarked: torch.Tensor) -> float:
    """
    Calculate Signal-to-Noise Ratio between original and watermarked audio.

    Args:
        original: Original audio tensor
        watermarked: Watermarked audio tensor

    Returns:
        SNR in decibels
    """
    # Implementation
    pass
```

## Testing

- Add unit tests for new features
- Ensure all tests pass before submitting
- Aim for >80% code coverage

## Documentation

- Update README if adding new features
- Add docstrings to all public functions
- Include usage examples for new scripts
- Update QUICKSTART.md for workflow changes

## Pull Request Process

1. Ensure tests pass
2. Update documentation
3. Describe changes in PR description
4. Link related issues
5. Wait for review and address feedback

## Questions?

Open an issue for discussion or clarification.

Thank you for contributing!
