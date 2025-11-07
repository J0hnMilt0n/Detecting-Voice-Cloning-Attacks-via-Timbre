# Implementation Summary

This document provides an overview of the complete source code implementation for "Detecting Voice Cloning Attacks via Timbre Watermarking" (NDSS 2024).

## Completed Components

### 1. Core Models (`src/models/`)

- **modules.py**: Neural network building blocks

  - `SkipGatedBlock`: Gated convolution with skip connections
  - `ReluBlock`: Standard convolution with ReLU activation
  - `CarrierEncoder`: Encodes original audio (5 layers, 64→128 channels)
  - `WatermarkEncoder`: Encodes binary watermark (3 layers, 10→64 channels)
  - `WatermarkEmbedder`: Combines carrier and watermark in frequency domain
  - `WatermarkExtractor`: Extracts watermark features (5 layers)
  - `WatermarkDecoder`: Decodes to binary watermark (3 layers)
  - `Discriminator`: Adversarial network for imperceptibility

- **distortion.py**: Voice cloning distortion simulation

  - `DistortionLayer`: Full pipeline (normalize → mel → inverse → griffin-lim)
  - `SimpleDistortionLayer`: Faster alternative for quick testing

- **watermarking_model.py**: Main integration
  - `TimbreWatermarkingModel`: Complete end-to-end model
  - Methods: `embed_watermark()`, `extract_watermark()`
  - Handles STFT/ISTFT, frequency-domain embedding, time averaging

### 2. Utilities (`src/utils/`)

- **audio_utils.py**: Audio I/O and preprocessing

  - `load_audio()`, `save_audio()`: File operations
  - `normalize_audio()`, `pad_or_trim_audio()`: Preprocessing
  - Augmentations: crop, compress, noise, resample

- **metrics.py**: Evaluation metrics

  - `calculate_snr()`: Signal-to-noise ratio
  - `calculate_pesq()`: Perceptual quality
  - `calculate_secs()`: Speaker similarity
  - `calculate_bit_accuracy()`: Watermark accuracy
  - `MetricsCalculator`: Batch accumulator

- **dataset.py**: PyTorch data loaders
  - `AudioDataset`: Training with random watermarks
  - `FixedWatermarkDataset`: Testing with fixed watermark
  - `InferenceDataset`: Inference-only mode
  - `create_dataloader()`: Helper function

### 3. Training & Scripts (`scripts/`)

- **train.py**: Complete training script

  - Trainer class with full training loop
  - Loss computation: Le (embedding), Lw (extraction), Ladv (adversarial)
  - Discriminator training
  - Checkpointing, early stopping, tensorboard logging
  - Command: `python scripts/train.py --config configs/default_config.yaml`

- **embed.py**: Watermark embedding

  - Single file or batch processing
  - Custom or random watermark generation
  - Command: `python scripts/embed.py --input audio.wav --output watermarked.wav --checkpoint model.pt`

- **extract.py**: Watermark extraction

  - Batch extraction with JSON output
  - Accuracy computation against original watermark
  - Command: `python scripts/extract.py --input watermarked.wav --checkpoint model.pt`

- **evaluate.py**: Comprehensive evaluation

  - Computes SNR, PESQ, SECS, bit accuracy
  - Batch processing with aggregated results
  - Command: `python scripts/evaluate.py --input test_dir/ --checkpoint model.pt`

- **cli.py**: Unified CLI interface
  - Single entry point for all operations
  - Command: `python scripts/cli.py [train|embed|extract|evaluate] [args]`

### 4. Configuration (`configs/`)

- **default_config.yaml**: Complete hyperparameters
  - Model: watermark_length=10, channel configs
  - Training: batch_size=32, lr=2e-5, loss weights
  - Audio: sample_rate=22050, STFT params
  - Distortion: mel_bands=128, vocoder iterations

### 5. Examples (`examples/`)

- **demo_embedding.py**: Basic watermark embedding example
- **demo_extraction.py**: Basic watermark extraction example
- **detailed_evaluation.py**: Comprehensive evaluation with metrics
- **robustness_test.py**: Testing against various distortions

### 6. Package Setup

- **requirements.txt**: All dependencies (torch, torchaudio, librosa, etc.)
- **setup.py**: Package installation configuration
- **src/**init**.py**: Top-level package exports

## Key Features Implemented

### Time-Independent Design

- Repeated watermark embedding across frequency dimension
- Time-averaged extraction for robustness to cropping
- No sequential processing required

### Frequency Domain Embedding

- STFT-based representation (n_fft=1024, hop_length=256)
- Watermark embedded in magnitude spectrum
- Phase preservation for audio quality

### Adversarial Training

- Discriminator ensures imperceptibility
- Three-component loss: Le + λw·Lw + λadv·Ladv
- Discriminator loss: D(real) → 1, D(watermarked) → 0

### Distortion Layer

- Models voice cloning pipeline transformations
- Normalizes, converts to Mel, applies Griffin-Lim
- Training with distortion ensures generalization

## Usage Workflow

### 1. Training

```bash
# Prepare dataset (organize audio files)
# Configure default_config.yaml
python scripts/train.py --config configs/default_config.yaml
```

### 2. Embedding

```bash
python scripts/embed.py \
  --input original_audio/ \
  --output watermarked_audio/ \
  --checkpoint checkpoints/best_model.pt \
  --watermark "1,0,1,1,0,1,0,0,1,1"
```

### 3. Extraction

```bash
python scripts/extract.py \
  --input watermarked_audio/ \
  --checkpoint checkpoints/best_model.pt \
  --original_watermark "1,0,1,1,0,1,0,0,1,1" \
  --output_json results.json
```

### 4. Evaluation

```bash
python scripts/evaluate.py \
  --input test_audio/ \
  --checkpoint checkpoints/best_model.pt \
  --output_json evaluation.json
```

## Performance Targets

Based on paper results:

- **SNR**: >20 dB (imperceptible distortion)
- **PESQ**: >3.5 (high perceptual quality)
- **SECS**: >0.95 (speaker similarity preserved)
- **Bit Accuracy**: >98% (robust extraction)
- **Robustness**: Survives 90% cropping, MP3 compression, voice cloning

## Architecture Details

### Model Sizes

- Carrier Encoder: 5 layers, 64→128 channels
- Watermark Encoder: 3 layers, 10→64 channels
- Embedder: 2 layers, 192→128 channels
- Extractor: 5 layers, 128→64 channels
- Decoder: 3 layers, 64→10 channels
- Discriminator: 5 layers, 1→64 channels

### STFT Configuration

- n_fft: 1024
- hop_length: 256
- win_length: 1024
- window: Hann
- Sample rate: 22,050 Hz

### Loss Weights (Default)

- λe (embedding): 1.0
- λw (extraction): 10.0
- λadv (adversarial): 0.1

## Python API Example

```python
import torch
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
watermarked = model.embed_watermark(torch.from_numpy(audio).unsqueeze(0), watermark)

# Extract watermark
extracted = model.extract_watermark(watermarked)
print(f"Extracted: {(extracted > 0.5).int()}")
```

## Testing

Each module includes standalone test code in `if __name__ == '__main__'` blocks:

- Test models: `python src/models/modules.py`
- Test distortion: `python src/models/distortion.py`
- Test full model: `python src/models/watermarking_model.py`
- Test utilities: `python src/utils/audio_utils.py`

## Next Steps

To use this implementation:

1. **Prepare Dataset**: Collect audio files, organize into train/test directories
2. **Configure**: Update `configs/default_config.yaml` with dataset paths
3. **Train**: Run training script for ~100 epochs
4. **Evaluate**: Test on held-out data, measure SNR/PESQ/SECS/accuracy
5. **Deploy**: Use embed/extract scripts for watermarking operations

## Dependencies

Key packages:

- torch>=2.0.0: Deep learning framework
- torchaudio>=2.0.0: Audio processing
- librosa: Audio feature extraction
- pesq: Perceptual quality metric
- resemblyzer: Speaker embedding (for SECS)
- omegaconf: Configuration management
- tensorboard: Training visualization

Install all: `pip install -r requirements.txt`

## File Count Summary

- **Source files**: 12 Python modules
- **Scripts**: 5 executable scripts
- **Examples**: 4 demonstration scripts
- **Config**: 1 YAML configuration
- **Setup**: requirements.txt, setup.py
- **Documentation**: README_USAGE.md, IMPLEMENTATION_SUMMARY.md

Total: ~25 implementation files + extensive paper documentation

---

**Implementation Status**: ✅ Complete and ready for training/deployment
