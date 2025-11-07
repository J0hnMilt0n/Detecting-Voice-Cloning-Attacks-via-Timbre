# Documentation Index

Complete guide to all documentation files in this repository.

## 🚀 Getting Started

**New users start here:**

1. **[README.md](README.md)** - Project overview and quick links
2. **[QUICKSTART.md](QUICKSTART.md)** - Step-by-step setup and first use
3. **[FAQ.md](FAQ.md)** - Common questions and answers

## 📚 Main Documentation

### Core Guides

- **[README_USAGE.md](README_USAGE.md)** - Complete usage guide with all commands and examples
- **[IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)** - Technical implementation details
- **[PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)** - Complete file structure and organization
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - Guidelines for contributors

### Research Paper

- **[docs/paper.md](docs/paper.md)** - Full research paper (NDSS 2024)
- **[docs/appendix.md](docs/appendix.md)** - Supplementary materials and experiments
- **[docs/references.md](docs/references.md)** - Complete bibliography

### Experimental Results

- **[docs/tables/generalization_results.md](docs/tables/generalization_results.md)**
- **[docs/tables/robustness_results.md](docs/tables/robustness_results.md)**
- **[docs/tables/adaptive_attacks_results.md](docs/tables/adaptive_attacks_results.md)**
- **[docs/tables/realworld_evaluation.md](docs/tables/realworld_evaluation.md)**

## 💻 Code Documentation

### Source Code

**Models** (`src/models/`)

- `modules.py` - Neural network building blocks
  - SkipGatedBlock, ReluBlock
  - Encoders: CarrierEncoder, WatermarkEncoder
  - Embedder: WatermarkEmbedder
  - Extractor & Decoder: WatermarkExtractor, WatermarkDecoder
  - Discriminator
- `distortion.py` - Voice cloning distortion simulation
- `watermarking_model.py` - Main TimbreWatermarkingModel

**Utilities** (`src/utils/`)

- `audio_utils.py` - Audio I/O and preprocessing
- `metrics.py` - Evaluation metrics (SNR, PESQ, SECS, accuracy)
- `dataset.py` - PyTorch dataset classes
- `visualization.py` - Plotting and visualization functions

### Scripts

**Core Scripts** (`scripts/`)

- `train.py` - Model training with full training loop
- `embed.py` - Watermark embedding into audio
- `extract.py` - Watermark extraction from audio
- `evaluate.py` - Comprehensive model evaluation
- `batch_process.py` - Batch processing for large datasets
- `cli.py` - Unified command-line interface
- `model_converter.py` - Export models (ONNX, TorchScript, quantization)

### Examples

**Example Scripts** (`examples/`)

- `demo_embedding.py` - Basic watermark embedding example
- `demo_extraction.py` - Basic watermark extraction example
- `detailed_evaluation.py` - Comprehensive evaluation with metrics
- `robustness_test.py` - Test against various distortions
- `interactive_demo.py` - Interactive demonstration with visualization

### Tests

**Test Suite** (`tests/`)

- `test_watermarking.py` - Comprehensive unit tests
  - Model forward pass
  - Embedding/extraction
  - Audio quality metrics
  - Batch consistency
  - Discriminator
  - Utility functions

### Configuration

**Config Files** (`configs/`)

- `default_config.yaml` - Complete hyperparameter configuration
  - Model architecture settings
  - Training parameters
  - Audio processing settings
  - Dataset paths
  - Loss weights

## 📖 How-To Guides

### Installation

→ See [QUICKSTART.md](QUICKSTART.md) - Installation section

### Training

→ See [README_USAGE.md](README_USAGE.md) - Training section
→ See [FAQ.md](FAQ.md) - Training questions

### Embedding Watermarks

→ See [QUICKSTART.md](QUICKSTART.md) - Embedding section
→ See [examples/demo_embedding.py](examples/demo_embedding.py)

### Extracting Watermarks

→ See [QUICKSTART.md](QUICKSTART.md) - Extraction section
→ See [examples/demo_extraction.py](examples/demo_extraction.py)

### Evaluation

→ See [README_USAGE.md](README_USAGE.md) - Evaluation section
→ See [examples/detailed_evaluation.py](examples/detailed_evaluation.py)

### Batch Processing

→ See [scripts/batch_process.py](scripts/batch_process.py)
→ Run `python scripts/batch_process.py --help`

### Model Export

→ See [scripts/model_converter.py](scripts/model_converter.py)
→ See [FAQ.md](FAQ.md) - Performance & Optimization

### Visualization

→ See [src/utils/visualization.py](src/utils/visualization.py)
→ See [examples/interactive_demo.py](examples/interactive_demo.py)

## 🔧 Configuration

### Model Configuration

**File:** `configs/default_config.yaml`

Key sections:

- `model`: Architecture hyperparameters
- `training`: Training settings (batch size, learning rate, epochs)
- `audio`: Audio processing (sample rate, STFT params)
- `dataset`: Data paths and loading
- `distortion`: Voice cloning simulation settings
- `optimizer`: Adam optimizer parameters

### Training Configuration

- Batch size: 32 (adjustable for GPU memory)
- Learning rate: 2e-5
- Epochs: 100
- Loss weights: λe=1.0, λw=10.0, λadv=0.1

### Audio Configuration

- Sample rate: 22,050 Hz
- Audio length: 2 seconds (44,100 samples)
- STFT: n_fft=1024, hop_length=256, win_length=1024

## 🎯 Quick Reference

### Common Commands

```bash
# Train model
python scripts/train.py --config configs/default_config.yaml

# Embed watermark
python scripts/embed.py --input audio.wav --output watermarked.wav --checkpoint model.pt

# Extract watermark
python scripts/extract.py --input watermarked.wav --checkpoint model.pt

# Evaluate model
python scripts/evaluate.py --input test_dir/ --checkpoint model.pt

# Batch processing
python scripts/batch_process.py --input dir/ --output out_dir/ --checkpoint model.pt

# Run tests
python tests/test_watermarking.py

# Export to ONNX
python scripts/model_converter.py onnx --checkpoint model.pt --output model.onnx

# Interactive demo
python examples/interactive_demo.py
```

### Python API Quick Reference

```python
from src import create_model, load_audio, save_audio
from omegaconf import OmegaConf
import torch

# Load model
config = OmegaConf.load('configs/default_config.yaml')
model = create_model(config)
checkpoint = torch.load('checkpoints/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Embed
audio = load_audio('input.wav')
watermark = torch.tensor([1,0,1,1,0,1,0,0,1,1]).float().unsqueeze(0)
audio_tensor = torch.from_numpy(audio).unsqueeze(0)
watermarked = model.embed_watermark(audio_tensor, watermark)

# Extract
extracted = model.extract_watermark(watermarked)
```

## 📊 Performance Metrics

Target metrics from paper:

- **SNR**: >20 dB (imperceptible distortion)
- **Bit Accuracy**: >98% (robust extraction)
- **PESQ**: >3.5 (perceptual quality)
- **SECS**: >0.95 (speaker similarity)
- **Robustness**: Survives 90% cropping, MP3 compression, voice cloning

## 🐛 Troubleshooting

→ See [FAQ.md](FAQ.md) - Troubleshooting section

Common issues:

- Installation problems → FAQ Installation section
- Training issues → FAQ Training section
- Low accuracy → FAQ Usage section
- Performance → FAQ Performance & Optimization section

## 🤝 Contributing

→ See [CONTRIBUTING.md](CONTRIBUTING.md)

Steps:

1. Fork repository
2. Create feature branch
3. Make changes with tests
4. Submit pull request

## 📝 Citation

```bibtex
@inproceedings{liu2024detecting,
  title={Detecting Voice Cloning Attacks via Timbre Watermarking},
  author={Liu, Chang and Zhang, Jie and Xie, Yi and Chen, Yingying and Ji, Xiaoyu and Xu, Wenyuan},
  booktitle={Network and Distributed System Security (NDSS) Symposium 2024},
  year={2024}
}
```

## 🔗 Quick Links

- **Paper**: [docs/paper.md](docs/paper.md)
- **Quick Start**: [QUICKSTART.md](QUICKSTART.md)
- **FAQ**: [FAQ.md](FAQ.md)
- **API Reference**: [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)
- **Examples**: [examples/](examples/)
- **Tests**: [tests/](tests/)

## 📦 Project Stats

- **Total Files**: 40+
- **Lines of Code**: ~21,000
- **Documentation Pages**: 15+
- **Example Scripts**: 5
- **Test Cases**: 10
- **Scripts**: 7

---

**Need Help?** Start with [QUICKSTART.md](QUICKSTART.md) or check [FAQ.md](FAQ.md)

**Last Updated**: November 7, 2025
