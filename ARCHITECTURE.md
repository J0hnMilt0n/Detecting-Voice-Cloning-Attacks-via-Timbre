# Architecture Diagrams

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                   Timbre Watermarking System                    │
└─────────────────────────────────────────────────────────────────┘

┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│   Original   │      │  Watermark   │      │  Watermarked │
│    Audio     │─────▶│  Embedding   │─────▶│    Audio     │
│              │      │              │      │              │
└──────────────┘      └──────────────┘      └──────────────┘
                             │
                             │ Voice Cloning Attack
                             ▼
                      ┌──────────────┐
                      │   Cloned     │
                      │    Audio     │
                      └──────────────┘
                             │
                             ▼
                      ┌──────────────┐      ┌──────────────┐
                      │  Watermark   │      │   Detected   │
                      │  Extraction  │─────▶│  Watermark   │
                      └──────────────┘      └──────────────┘
```

## Model Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                  TimbreWatermarkingModel                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌────────────────────────────────────────────────────────┐   │
│  │                  EMBEDDING PIPELINE                     │   │
│  │                                                          │   │
│  │  Audio (B, T)                                           │   │
│  │      │                                                   │   │
│  │      ├──▶ STFT ──▶ (B, F, T')                          │   │
│  │      │                                                   │   │
│  │      ├──▶ CarrierEncoder ──▶ (B, 128, F, T')           │   │
│  │      │         (5 layers)                               │   │
│  │      │                                                   │   │
│  │      │    Watermark (B, 10)                             │   │
│  │      │         │                                         │   │
│  │      │         └──▶ WatermarkEncoder ──▶ (B, 64, 1, 1) │   │
│  │      │                  (3 layers)                       │   │
│  │      │                      │                            │   │
│  │      │                      │ Repeat across freq        │   │
│  │      │                      │                            │   │
│  │      │                      ▼                            │   │
│  │      └──▶ WatermarkEmbedder ──▶ (B, F, T')             │   │
│  │                (Combines carrier + watermark)           │   │
│  │                                                          │   │
│  │               ISTFT                                      │   │
│  │                 │                                        │   │
│  │                 ▼                                        │   │
│  │         Watermarked Audio (B, T)                        │   │
│  └────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌────────────────────────────────────────────────────────┐   │
│  │             OPTIONAL: DISTORTION LAYER                  │   │
│  │                                                          │   │
│  │    Watermarked Audio                                    │   │
│  │         │                                                │   │
│  │         ├──▶ Normalize ──▶ Mel-Transform ──▶           │   │
│  │         │                                                │   │
│  │         └──▶ Inverse Mel ──▶ Griffin-Lim ──▶           │   │
│  │                                                          │   │
│  │    Distorted Audio (simulates voice cloning)           │   │
│  └────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌────────────────────────────────────────────────────────┐   │
│  │                  EXTRACTION PIPELINE                    │   │
│  │                                                          │   │
│  │  Audio (B, T)                                           │   │
│  │      │                                                   │   │
│  │      ├──▶ STFT ──▶ (B, F, T')                          │   │
│  │      │                                                   │   │
│  │      └──▶ WatermarkExtractor ──▶ (B, 64, F, T')        │   │
│  │               (5 layers)                                │   │
│  │                    │                                     │   │
│  │                    └──▶ Average over time ──▶           │   │
│  │                              │                           │   │
│  │                              ▼                           │   │
│  │                    WatermarkDecoder ──▶ (B, 10)        │   │
│  │                         (3 layers)                       │   │
│  │                              │                           │   │
│  │                              ▼                           │   │
│  │                    Extracted Watermark                   │   │
│  └────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Discriminator

```
┌─────────────────────────────────────────┐
│           Discriminator                 │
├─────────────────────────────────────────┤
│                                         │
│  Spectrogram (B, 1, T, F)              │
│         │                               │
│         ├──▶ Conv2d (64)  ──▶ LeakyReLU│
│         │                               │
│         ├──▶ Conv2d (128) ──▶ LeakyReLU│
│         │                               │
│         ├──▶ Conv2d (256) ──▶ LeakyReLU│
│         │                               │
│         ├──▶ Conv2d (512) ──▶ LeakyReLU│
│         │                               │
│         └──▶ Conv2d (1)   ──▶ Output   │
│                                         │
│  Output: Real (1) or Fake (0)          │
└─────────────────────────────────────────┘
```

## Training Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                      Training Loop                          │
└─────────────────────────────────────────────────────────────┘

For each batch:

1. Load Audio & Watermark
   ┌──────────────┐
   │ Audio (B, T) │
   │Watermark(B,W)│
   └──────────────┘
          │
          ▼
2. Embed Watermark
   ┌───────────────────┐
   │ Watermarked Audio │
   └───────────────────┘
          │
          ├──────────────────────────────┐
          │                              │
          ▼                              ▼
3a. Extract (Clean)            3b. Distortion + Extract
   ┌──────────────┐               ┌──────────────┐
   │  Extracted₁  │               │  Extracted₂  │
   └──────────────┘               └──────────────┘
          │                              │
          ▼                              ▼
4. Compute Losses

   Le  = MSE(Watermarked, Original)        # Embedding loss
   Lw1 = MSE(Extracted₁, Watermark)        # Extraction loss (clean)
   Lw2 = MSE(Extracted₂, Watermark)        # Extraction loss (distorted)
   Lw  = Lw1 + Lw2

   D_output = Discriminator(STFT(Watermarked))
   Ladv = BCE(D_output, 1)                  # Adversarial loss

   L_total = λe·Le + λw·Lw + λadv·Ladv
          │
          ▼
5. Update Model
   ┌─────────────────┐
   │ Backpropagate   │
   │ Update weights  │
   └─────────────────┘
          │
          ▼
6. Update Discriminator

   D_real = Discriminator(STFT(Original))
   D_fake = Discriminator(STFT(Watermarked.detach()))

   Ld = BCE(D_real, 1) + BCE(D_fake, 0)
          │
          ▼
   Backpropagate & Update D
```

## Data Flow

```
┌─────────────────────────────────────────────────────────────┐
│                        Data Flow                            │
└─────────────────────────────────────────────────────────────┘

Training:
  Raw Audio Files
       │
       ├──▶ AudioDataset ──▶ DataLoader ──▶ Training Loop
       │         │
       │         └──▶ Random Watermarks
       │
  Test Audio Files
       │
       └──▶ FixedWatermarkDataset ──▶ Validation Loop

Inference:
  Input Audio
       │
       ├──▶ Load & Normalize
       │
       ├──▶ Embed Watermark ──▶ Save Watermarked Audio
       │
  Watermarked Audio
       │
       └──▶ Extract Watermark ──▶ Compare with Original
```

## Loss Components

```
┌─────────────────────────────────────────────────────────────┐
│                      Loss Functions                         │
└─────────────────────────────────────────────────────────────┘

Total Loss = λe·Le + λw·Lw + λadv·Ladv

Where:
  Le   = Embedding Loss (audio reconstruction)
       = MSE(watermarked_audio, original_audio)

  Lw   = Watermark Loss (extraction accuracy)
       = MSE(extracted_clean, watermark) +
         MSE(extracted_distorted, watermark)

  Ladv = Adversarial Loss (imperceptibility)
       = BCE(Discriminator(watermarked), 1)

Default weights:
  λe   = 1.0    (audio quality)
  λw   = 10.0   (watermark accuracy)
  λadv = 0.1    (imperceptibility)
```

## Module Details

```
┌─────────────────────────────────────────────────────────────┐
│                    Module Specifications                    │
└─────────────────────────────────────────────────────────────┘

CarrierEncoder:
  Input:  (B, 1, F, T)
  Layer 1: Conv2d(1→64)  + InstanceNorm + LeakyReLU
  Layer 2: Conv2d(64→64) + InstanceNorm + LeakyReLU
  Layer 3: Conv2d(64→64) + InstanceNorm + LeakyReLU
  Layer 4: Conv2d(64→128)+ InstanceNorm + LeakyReLU
  Layer 5: Conv2d(128→128)+InstanceNorm + LeakyReLU
  Output: (B, 128, F, T)

WatermarkEncoder:
  Input:  (B, W)
  Layer 1: Linear(W→64)  + ReLU
  Layer 2: Linear(64→64) + ReLU
  Layer 3: Linear(64→64)
  Reshape: (B, 64, 1, 1)
  Output: (B, 64, 1, 1)

WatermarkEmbedder:
  Input: Carrier (B,128,F,T) + Watermark (B,64,1,1)
  Concat: (B, 192, F, T)
  Layer 1: Conv2d(192→128)+ InstanceNorm + LeakyReLU
  Layer 2: Conv2d(128→1)
  Output: (B, 1, F, T) → ISTFT → (B, T)

WatermarkExtractor:
  Input: (B, 1, F, T)
  5 Conv2d layers with InstanceNorm + LeakyReLU
  Output: (B, 64, F, T) → Average(dim=3) → (B, 64, F)

WatermarkDecoder:
  Input: (B, 64, F) → Average(dim=2) → (B, 64)
  Layer 1: Linear(64→64) + ReLU
  Layer 2: Linear(64→64) + ReLU
  Layer 3: Linear(64→W)  + Sigmoid
  Output: (B, W)
```

## File Organization

```
project/
├── src/
│   ├── models/
│   │   ├── modules.py          ◄─── All neural network modules
│   │   ├── distortion.py       ◄─── Distortion simulation
│   │   └── watermarking_model.py ◄─ Main model integration
│   └── utils/
│       ├── audio_utils.py      ◄─── Audio I/O & processing
│       ├── metrics.py          ◄─── Evaluation metrics
│       ├── dataset.py          ◄─── Data loaders
│       └── visualization.py    ◄─── Plotting functions
├── scripts/
│   ├── train.py               ◄──── Training pipeline
│   ├── embed.py               ◄──── Watermark embedding
│   ├── extract.py             ◄──── Watermark extraction
│   └── evaluate.py            ◄──── Model evaluation
├── examples/                  ◄──── Demo scripts
├── tests/                     ◄──── Unit tests
└── configs/                   ◄──── Configuration files
```

---

**Legend:**

- B = Batch size
- T = Audio length (samples)
- F = Frequency bins (STFT)
- T' = Time frames (STFT)
- W = Watermark length (bits)
