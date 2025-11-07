# Makefile for Timbre Watermarking Project
# Works on both Windows (via PowerShell) and Unix-like systems

.PHONY: help install test clean train embed extract evaluate

help:
	@echo "Available commands:"
	@echo "  make install    - Install dependencies and package"
	@echo "  make test       - Run test suite"
	@echo "  make clean      - Clean temporary files"
	@echo "  make train      - Train model with default config"
	@echo "  make demo       - Run embedding demo"
	@echo "  make docs       - Show documentation index"

install:
	pip install -r requirements.txt
	pip install -e .
	@echo "✓ Installation complete"

test:
	python tests/test_watermarking.py
	@echo "✓ All tests passed"

clean:
	@echo "Cleaning temporary files..."
	-rm -rf __pycache__ */__pycache__ */*/__pycache__
	-rm -rf *.pyc */*.pyc */*/*.pyc
	-rm -rf .pytest_cache .coverage htmlcov
	-rm -rf build dist *.egg-info
	-rm -rf .ipynb_checkpoints */.ipynb_checkpoints
	@echo "✓ Clean complete"

train:
	python scripts/train.py --config configs/default_config.yaml
	@echo "✓ Training complete"

embed:
	@echo "Usage: make embed INPUT=audio.wav OUTPUT=watermarked.wav CHECKPOINT=model.pt"
	python scripts/embed.py --input $(INPUT) --output $(OUTPUT) --checkpoint $(CHECKPOINT)

extract:
	@echo "Usage: make extract INPUT=watermarked.wav CHECKPOINT=model.pt"
	python scripts/extract.py --input $(INPUT) --checkpoint $(CHECKPOINT)

evaluate:
	@echo "Usage: make evaluate INPUT=test_dir/ CHECKPOINT=model.pt"
	python scripts/evaluate.py --input $(INPUT) --checkpoint $(CHECKPOINT)

demo:
	python examples/demo_embedding.py
	@echo "✓ Demo complete"

docs:
	@echo "Documentation files:"
	@echo "  - QUICKSTART.md         Quick start guide"
	@echo "  - README_USAGE.md       Complete usage guide"
	@echo "  - FAQ.md                Frequently asked questions"
	@echo "  - DOCUMENTATION_INDEX.md Complete index"
	@echo ""
	@echo "View online: cat QUICKSTART.md"

format:
	black src/ scripts/ examples/ tests/
	@echo "✓ Code formatted"

lint:
	flake8 src/ scripts/ examples/ tests/ --max-line-length=100
	@echo "✓ Linting complete"

setup-dev:
	pip install black flake8 pytest mypy
	@echo "✓ Development tools installed"

# Windows-specific commands (use with mingw32-make or via Git Bash)
install-windows:
	python -m pip install -r requirements.txt
	python -m pip install -e .

test-windows:
	python tests\test_watermarking.py

clean-windows:
	if exist __pycache__ rd /s /q __pycache__
	if exist src\__pycache__ rd /s /q src\__pycache__
	if exist .pytest_cache rd /s /q .pytest_cache
	del /s /q *.pyc 2>nul

# Quick commands
quick-test: test
quick-train: train
quick-clean: clean
