# Detecting Voice Cloning Attacks via Timbre Watermarking

This repository contains the **complete implementation and documentation** for the paper "Detecting Voice Cloning Attacks via Timbre Watermarking" (NDSS 2024).

## Overview

This research presents a timbre-based watermarking framework designed to detect voice cloning attacks. The method embeds imperceptible watermarks into audio recordings that persist even after voice cloning transformations.

## Key Features

- **Time-independent watermarking**: Robust to audio cropping and temporal modifications
- **Frequency domain embedding**: Utilizes STFT-based representation for watermark embedding
- **Adversarial training**: Ensures imperceptibility of watermarks through GAN-based training
- **Distortion resilience**: Survives voice cloning pipeline transformations (normalization, Mel-transform, vocoder)
- **High accuracy**: Achieves >98% bit accuracy with imperceptible audio distortion (SNR >20dB)

## Paper Information

**Title**: Detecting Voice Cloning Attacks via Timbre Watermarking  
**Conference**: Network and Distributed System Security (NDSS) Symposium 2024  
**Authors**: Chang Liu, Jie Zhang, Yi Xie, Yingying Chen, Xiaoyu Ji, Wenyuan Xu

## Documentation Structure

- [Complete Paper](docs/paper.md) - Full research paper content
- [Appendix](docs/appendix.md) - Additional experimental results and details
- [References](docs/references.md) - Complete bibliography
- [Tables](docs/tables/) - All experimental data and results

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd "Detecting Voice Cloning Attacks via Timbre"
```

2. Create a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Install the package:

```bash
pip install -e .
```

## Quick Start

### Training

Train the watermarking model on your audio dataset:

```bash
python scripts/train.py --config configs/default_config.yaml
```

Key configuration parameters in `configs/default_config.yaml`:

- `dataset.train_path`: Path to training audio files
- `training.batch_size`: Batch size (default: 32)
- `training.learning_rate`: Learning rate (default: 2e-5)
- `model.watermark_length`: Watermark length in bits (default: 10)

### Embedding Watermarks

Embed a watermark into an audio file:

```bash
python scripts/embed.py \
  --input input.wav \
  --output watermarked.wav \
  --checkpoint checkpoints/best_model.pt \
  --watermark "1,0,1,1,0,1,0,0,1,1"
```

Process a directory of audio files:

```bash
python scripts/embed.py \
  --input audio_dir/ \
  --output watermarked_dir/ \
  --checkpoint checkpoints/best_model.pt
```

### Extracting Watermarks

Extract watermark from a watermarked audio file:

```bash
python scripts/extract.py \
  --input watermarked.wav \
  --checkpoint checkpoints/best_model.pt \
  --original_watermark "1,0,1,1,0,1,0,0,1,1"
```

Extract from multiple files and save results:

```bash
python scripts/extract.py \
  --input watermarked_dir/ \
  --checkpoint checkpoints/best_model.pt \
  --output_json results.json
```

### Evaluation

Evaluate model performance on a test set:

```bash
python scripts/evaluate.py \
  --input test_audio_dir/ \
  --checkpoint checkpoints/best_model.pt \
  --output_json evaluation_results.json
```

This computes:

- **SNR** (Signal-to-Noise Ratio): Audio quality metric
- **PESQ**: Perceptual quality score
- **SECS**: Speaker similarity score
- **Bit Accuracy**: Watermark extraction accuracy

## Usage Examples

### Python API

```python
import torch
import numpy as np
from src import create_model, load_audio, save_audio
from omegaconf import OmegaConf

# Load model
config = OmegaConf.load('configs/default_config.yaml')
model = create_model(config)
checkpoint = torch.load('checkpoints/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Embed watermark
audio = load_audio('input.wav', sample_rate=22050)
watermark = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.float32)

audio_tensor = torch.from_numpy(audio).unsqueeze(0)
watermark_tensor = torch.from_numpy(watermark).unsqueeze(0)

with torch.no_grad():
    watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)

save_audio('output.wav', watermarked_audio.squeeze(0).numpy())

# Extract watermark
with torch.no_grad():
    extracted = model.extract_watermark(watermarked_audio)

extracted_binary = (extracted.numpy() > 0.5).astype(int)
print(f"Extracted watermark: {extracted_binary}")
```

### Example Scripts

Check the `examples/` directory for complete examples:

- `demo_embedding.py` - Basic watermark embedding
- `demo_extraction.py` - Watermark extraction
- `evaluation_example.py` - Comprehensive evaluation
- `robustness_test.py` - Testing against distortions

## Project Structure

```
├── src/
│   ├── models/
│   │   ├── modules.py           # Neural network building blocks
│   │   ├── distortion.py        # Voice cloning distortion layer
│   │   ├── watermarking_model.py # Main watermarking model
│   │   └── __init__.py
│   └── utils/
│       ├── audio_utils.py       # Audio I/O and processing
│       ├── metrics.py           # Evaluation metrics
│       ├── dataset.py           # PyTorch datasets
│       └── __init__.py
├── scripts/
│   ├── train.py                 # Training script
│   ├── embed.py                 # Embedding script
│   ├── extract.py               # Extraction script
│   └── evaluate.py              # Evaluation script
├── examples/
│   ├── demo_embedding.py
│   ├── demo_extraction.py
│   ├── evaluation_example.py
│   └── robustness_test.py
├── configs/
│   └── default_config.yaml      # Model and training configuration
├── docs/                        # Paper documentation
├── requirements.txt
├── setup.py
└── README.md
```

## Model Architecture

The watermarking framework consists of:

1. **Carrier Encoder**: Encodes original audio into latent representation
2. **Watermark Encoder**: Encodes binary watermark into embedding space
3. **Watermark Embedder**: Combines carrier and watermark in frequency domain
4. **Watermark Extractor**: Extracts watermark features from audio
5. **Watermark Decoder**: Decodes binary watermark from features
6. **Discriminator**: Ensures imperceptibility through adversarial training
7. **Distortion Layer**: Simulates voice cloning pipeline for robust training

## Performance

Based on experiments in the paper:

- **Audio Quality**: SNR >20dB (imperceptible)
- **Extraction Accuracy**: >98% bit accuracy
- **Perceptual Quality**: PESQ >3.5
- **Speaker Similarity**: SECS >0.95
- **Robustness**: Survives cropping, compression, noise, and voice cloning

## Citation

```bibtex
@inproceedings{liu2024detecting,
  title={Detecting Voice Cloning Attacks via Timbre Watermarking},
  author={Liu, Chang and Zhang, Jie and Xie, Yi and Chen, Yingying and Ji, Xiaoyu and Xu, Wenyuan},
  booktitle={Network and Distributed System Security (NDSS) Symposium 2024},
  year={2024},
  month={February},
  location={San Diego, CA, USA},
  doi={10.14722/ndss.2024.24200}
}
```

## Links

- **Audio Samples**: https://timbrewatermarking.github.io/samples
- **ArXiv**: arXiv:2312.03410v1 [cs.SD]
- **DOI**: https://dx.doi.org/10.14722/ndss.2024.24200

## License

This research is published under the Network and Distributed System Security (NDSS) Symposium 2024.
ISBN 1-891562-93-2

## Acknowledgments

This implementation is based on the research paper published at NDSS 2024. For questions or issues, please open a GitHub issue.
