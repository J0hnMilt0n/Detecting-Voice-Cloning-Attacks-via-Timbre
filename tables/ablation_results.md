# Ablation Study Results

## Influence of Watermark Bits

Testing watermark lengths: 5, 10, 30, 60, 100, 200 bits  
Default attack model: VITS [30]

### Fidelity Impact

| Watermark Bits | SNR↑ (approx) | PESQ↑ (approx) | SECS↑ (approx) |
| -------------- | ------------- | -------------- | -------------- |
| 5 bits         | 30-32         | 4.40-4.45      | 0.98-1.00      |
| 10 bits        | 28-30         | 4.40-4.45      | 0.98-1.00      |
| 30 bits        | 25-28         | 4.35-4.42      | 0.96-0.99      |
| 60 bits        | 22-25         | 4.30-4.38      | 0.94-0.98      |
| 100 bits       | 20-23         | 4.25-4.35      | 0.92-0.96      |
| 200 bits       | 18-22         | 4.20-4.32      | 0.90-0.95      |

**Key Findings:**

- Embedding more bits leads to decreased fidelity
- Trend not significant, especially for timbre impact (SECS)
- Can flexibly choose embedding capacity for different scenarios

### Extraction Accuracy

| Watermark Bits | ACC↑   | SECS of Synthesis↑ |
| -------------- | ------ | ------------------ |
| 5 bits         | ~1.000 | ~0.95-1.00         |
| 10 bits        | ~1.000 | ~0.90-0.95         |
| 30 bits        | ~1.000 | ~0.90-0.95         |
| 60 bits        | ~1.000 | ~0.85-0.92         |
| 100 bits       | ~0.990 | ~0.82-0.90         |
| 200 bits       | ~0.950 | ~0.75-0.85         |

**Key Findings:**

- As embedded bits increase, ACC stays near 100%
- Exception: 200 bits (extremely large), ACC still > 95%
- Synthesis quality (SECS) remains high for reasonable bit counts

## Importance of Distortion Layer

Comparison between:

- **Full Model**: With distortion layer
- **DBWM (Distortion-Blind Watermarking Model)**: Without distortion layer

### Table VII: Robustness comparison between DBWM and Full Model

| Model          | Metric | Fastspeech2\* + Hifi-GAN | Fastspeech2\* + Griffin-Lim | Tacotron2\* + Hifi-GAN | Tacotron2\* + Griffin-Lim | VITS\* |
| -------------- | ------ | ------------------------ | --------------------------- | ---------------------- | ------------------------- | ------ |
| **DBWM**       | PESQ↑  | 1.0238                   | 1.0765                      | 1.2018                 | 1.3184                    | 1.0299 |
|                | SECS↑  | 0.8996                   | 0.7152                      | 0.8858                 | 0.7025                    | 0.9173 |
|                | ACC↑   | 0.6508                   | 0.6136                      | 0.6854                 | 0.6108                    | 1.0000 |
| **Full Model** | PESQ↑  | 1.0770                   | 1.1224                      | 1.1350                 | 1.2342                    | 1.0561 |
|                | SECS↑  | 0.8958                   | 0.7075                      | 0.8440                 | 0.7083                    | 0.9014 |
|                | ACC↑   | 0.9978                   | 1.0000                      | 0.9998                 | 1.0000                    | 1.0000 |

**Attack Type Classification:**

- Fastspeech2\* + Hifi-GAN: **Regular** attack
- Fastspeech2\* + Griffin-Lim: **Low-quality** attack
- Tacotron2\* + Hifi-GAN: **Regular** attack
- Tacotron2\* + Griffin-Lim: **Low-quality** attack
- VITS\*: **Professional** attack

### Fidelity Comparison

| Model      | SNR↑ (approx) | PESQ↑ (approx) | SECS↑ (approx) |
| ---------- | ------------- | -------------- | -------------- |
| DBWM       | 30-32         | 4.42-4.45      | 0.98-1.00      |
| Full Model | 28-30         | 4.40-4.45      | 0.96-0.99      |

**Key Findings:**

- DBWM exhibits better fidelity than Full Model
- Trade-off between fidelity and robustness

### Table IX: Impact of preprocessing on DBWM robustness

| Preprocessing           | Parameter  | SNR↑    | PESQ↑  | SECS↑  | ACC↑   |
| ----------------------- | ---------- | ------- | ------ | ------ | ------ |
| **Resampling**          | 16 kHz     | 34.6674 | 4.4990 | 1.0000 | 0.9989 |
|                         | 8 kHz      | 16.6762 | 4.4986 | 0.9010 | 0.9169 |
| **Amplitude Scaling**   | 20%        | 1.9382  | 4.4905 | 0.9590 | 1.0000 |
|                         | 40%        | 4.4368  | 4.4968 | 0.9609 | 1.0000 |
|                         | 60%        | 7.9589  | 4.4983 | 0.9778 | 1.0000 |
|                         | 80%        | 13.9790 | 4.4989 | 0.9944 | 1.0000 |
| **MP3 Compression**     | 8 kbps     | 8.8171  | 2.1475 | 0.7591 | 0.6696 |
|                         | 16 kbps    | 12.8881 | 3.3003 | 0.9566 | 0.9337 |
|                         | 24 kbps    | 15.0170 | 3.8745 | 0.9890 | 0.9629 |
|                         | 32 kbps    | 17.0359 | 4.0114 | 0.9960 | 0.9967 |
|                         | 40 kbps    | 18.5867 | 4.1404 | 0.9975 | 0.9999 |
|                         | 48 kbps    | 20.6921 | 4.2821 | 0.9986 | 1.0000 |
|                         | 56 kbps    | 22.6389 | 4.3578 | 0.9990 | 1.0000 |
|                         | 64 kbps    | 23.7704 | 4.3913 | 0.9992 | 1.0000 |
| **Recount**             | 8 bps      | 22.8747 | 3.1435 | 0.9749 | 0.9041 |
| **Median Filtering**    | 5 Samples  | 14.3953 | 3.6013 | 0.9439 | 0.9714 |
|                         | 15 Samples | 8.6434  | 2.5087 | 0.7834 | 0.8750 |
|                         | 25 Samples | 5.2720  | 2.0886 | 0.7311 | 0.8183 |
|                         | 35 Samples | 3.1933  | 1.8187 | 0.6862 | 0.7701 |
| **Low Pass Filtering**  | 2000 Hz    | 12.4479 | 3.8828 | 0.7252 | 0.7924 |
| **High Pass Filtering** | 500 Hz     | 3.7917  | 3.8119 | 0.6578 | 1.0000 |
| **Gaussian Noise**      | 20 dB      | 20.0001 | 3.0382 | 0.9090 | 0.7937 |
|                         | 25 dB      | 24.9994 | 3.4303 | 0.9667 | 0.8965 |
|                         | 30 dB      | 29.9977 | 3.7862 | 0.9920 | 0.9577 |
|                         | 35 dB      | 34.9934 | 4.0553 | 0.9981 | 0.9874 |
|                         | 40 dB      | 39.9871 | 4.2515 | 0.9993 | 0.9966 |

### Watermark Embedding Location (DBWM)

Testing with 10% frequency band masking at different positions:

| Position       | Spec-ACC↑     | Wave-ACC↑     | Impact on Quality |
| -------------- | ------------- | ------------- | ----------------- |
| 1 (lowest)     | 0.9992        | 0.9990        | Very high         |
| 2              | 0.9993        | 0.9991        | High              |
| 3              | 0.9994        | 0.9992        | High              |
| 4-7            | 0.9995-0.9998 | 0.9993-0.9996 | Medium            |
| 8-10 (highest) | 0.9998-1.0000 | 0.9997-0.9999 | Low               |

**Key Finding:** DBWM predominantly embeds information within higher frequencies

## Summary of Ablation Study Findings

### 1. Watermark Bits:

- Can flexibly choose from 5-200 bits
- Reasonable embedding (≤100 bits): Minimal impact on quality, near 100% ACC
- Extreme embedding (200 bits): Still > 95% ACC

### 2. Distortion Layer:

- **Critical for generalization** across different voice cloning attacks
- DBWM robustness significantly decreases in regular and low-quality attacks
- Trade-off: Full Model sacrifices slight fidelity for much better robustness
- Especially important for attacks with unwatermarked vocoders

### 3. Design Validation:

- Repeated embedding strategy: Enables time-independence
- Frequency domain embedding: Inherent robustness to time distortions
- Distortion layer: Models shared processes of voice cloning attacks
- Skip concatenation: Preserves carrier information
