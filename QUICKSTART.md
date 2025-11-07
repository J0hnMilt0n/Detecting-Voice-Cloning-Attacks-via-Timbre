# Quick Start Guide

## Installation

```bash
# Clone repository
git clone <repository-url>
cd "Detecting Voice Cloning Attacks via Timbre"

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

## Quick Test

Run the test suite to verify installation:

```bash
python tests/test_watermarking.py
```

## Train Your First Model

### 1. Prepare Dataset

Organize your audio files:

```
data/
├── train/
│   ├── speaker1/
│   │   ├── audio1.wav
│   │   └── audio2.wav
│   └── speaker2/
│       └── audio3.wav
└── test/
    └── ...
```

### 2. Update Configuration

Edit `configs/default_config.yaml`:

```yaml
dataset:
  train_path: "data/train"
  test_path: "data/test"
```

### 3. Start Training

```bash
python scripts/train.py --config configs/default_config.yaml
```

Training will:

- Run for 100 epochs (configurable)
- Save checkpoints every 10 epochs
- Save best model based on validation loss
- Log to tensorboard

### 4. Monitor Training

```bash
tensorboard --logdir logs/tensorboard
```

Open browser to `http://localhost:6006`

## Use Trained Model

### Embed Watermark

```bash
python scripts/embed.py \
  --input my_audio.wav \
  --output watermarked.wav \
  --checkpoint checkpoints/best_model.pt \
  --watermark "1,0,1,1,0,1,0,0,1,1"
```

### Extract Watermark

```bash
python scripts/extract.py \
  --input watermarked.wav \
  --checkpoint checkpoints/best_model.pt \
  --original_watermark "1,0,1,1,0,1,0,0,1,1"
```

### Batch Processing

```bash
python scripts/batch_process.py \
  --input audio_directory/ \
  --output watermarked_directory/ \
  --checkpoint checkpoints/best_model.pt \
  --watermark "1,0,1,1,0,1,0,0,1,1"
```

## Evaluate Model

```bash
python scripts/evaluate.py \
  --input test_audio/ \
  --checkpoint checkpoints/best_model.pt \
  --output_json results.json
```

Expected results:

- **SNR**: >20 dB
- **Bit Accuracy**: >98%
- **PESQ**: >3.5
- **SECS**: >0.95

## Python API Example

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
audio = load_audio('input.wav')
watermark = torch.tensor([1, 0, 1, 1, 0, 1, 0, 0, 1, 1]).float().unsqueeze(0)
audio_tensor = torch.from_numpy(audio).unsqueeze(0)

with torch.no_grad():
    watermarked = model.embed_watermark(audio_tensor, watermark)

save_audio('output.wav', watermarked.squeeze(0).numpy())

# Extract watermark
with torch.no_grad():
    extracted = model.extract_watermark(watermarked)

print(f"Extracted: {(extracted > 0.5).int()}")
```

## Interactive Demo

For hands-on exploration:

```bash
# Install Jupyter
pip install jupyter matplotlib

# Run interactive demo
python examples/interactive_demo.py
```

This provides:

- Audio visualization
- Playback comparison
- Robustness testing
- Real-time metrics

## Troubleshooting

### CUDA Out of Memory

Reduce batch size in config:

```yaml
training:
  batch_size: 16 # Default is 32
```

### PESQ Installation Failed

PESQ requires specific system libraries:

```bash
# Skip PESQ for now
python scripts/evaluate.py --no_pesq ...
```

### Audio Loading Errors

Check audio file format:

- Supported: WAV, FLAC
- Sample rate: 22050 Hz (will be resampled)
- Channels: Mono (stereo will be converted)

## Next Steps

1. **Read the paper**: See `docs/paper.md` for algorithm details
2. **Explore examples**: Check `examples/` directory
3. **Customize config**: Tune hyperparameters in `configs/`
4. **Run experiments**: Use evaluation scripts for your dataset

## Getting Help

- Check documentation in `docs/`
- Review example scripts in `examples/`
- Run test suite: `python tests/test_watermarking.py`
- Read implementation summary: `IMPLEMENTATION_SUMMARY.md`
