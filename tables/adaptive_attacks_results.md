# Adaptive Attack Results

## Table IV: Robustness against voice cloning attacks with regular and harmful preprocessing

| Category    | Pre-processing             | PESQ↑  | SECS↑  | ACC↑   |
| ----------- | -------------------------- | ------ | ------ | ------ |
| **Regular** | Resampling 16K             | 1.0775 | 0.9122 | 1.0000 |
|             | Mp3 Compression 64kbps     | 1.0347 | 0.9077 | 1.0000 |
|             | Combined                   | 1.0776 | 0.9064 | 1.0000 |
| **Harmful** | Mp3 Compression 8kbps      | 0.8284 | 0.6675 | 0.8996 |
|             | Low Pass Filtering 2000 Hz | 1.0836 | 0.6481 | 0.9482 |
|             | Combined                   | 1.0324 | 0.6567 | 0.9144 |

### Key Findings:

- **Regular preprocessing**: 100% ACC, maintains SECS > 0.90
- **Harmful preprocessing**: Nearly 90% ACC despite significant quality degradation (SECS ~0.65)

## Table V: Robustness against watermark overwriting attacks

\# indicates that the attacker extracts the watermark by his own extractor.  
\* indicates that the attacker trains his own embedding and extraction models guided by the proposed method.

| Method         | PESQ↑  | SECS↑  | wm1-ACC↑   | wm2-ACC↓   | wm2-ACC#↓  |
| -------------- | ------ | ------ | ---------- | ---------- | ---------- |
| FSVC [23]      | 1.0334 | 0.9115 | 1.0000 (✓) | 0.4000 (×) | 0.5544 (×) |
| RFDLM [21]     | 1.0727 | 0.9102 | 1.0000 (✓) | 0.4000 (×) | 0.4986 (×) |
| The Proposed   | 0.9891 | 0.8968 | 0.4000 (×) | 1.0000 (✓) | 1.0000 (✓) |
| The Proposed\* | 0.9951 | 0.8789 | 0.9346 (✓) | 0.4646 (×) | 1.0000 (✓) |

### Key Findings:

- Original watermark (wm1) can be extracted even after overwriting with traditional methods
- Traditional audio watermarking (FSVC, RFDLM) fragile to voice cloning
- Insider attacker using proposed method can succeed
- Enhanced overwriting-resilient strategy achieves 100% ACC against all overwriting attacks

## Table X: Comparison between default and overwriting-resilient strategies

| Method                | PESQ↑  | SECS↑  | wm1-ACC↑   | wm2-ACC↓   |
| --------------------- | ------ | ------ | ---------- | ---------- |
| Default               | 0.9891 | 0.8968 | 0.4000 (×) | 1.0000 (✓) |
| Overwriting-resilient | 1.0269 | 0.9145 | 1.0000 (✓) | 0.4000 (×) |

### Key Findings:

- Overwriting-resilient strategy successfully defends against insider attacks
- No degradation in audio quality
- 100% ACC against watermark overwriting attacks

## VAE Reconstruction Attack Results

### MelVAE Reconstruction:

- Trained on 10,000 watermarked-unwatermarked data pairs
- Produces poor quality speech
- **ACC still reaches 74.90%**

### Pre-trained VAE Attack:

- VAE trained on AudioSet, AudioCaps, Freesound, BBC Sound Effect library
- Good audio generation quality
- **Minimal effect on watermark**: Average ACC 100% → 99.98%

## Watermark Location-based Removal Attack

### 10% Frequency Band Masking:

- Masking Position 2 (medium-low frequency): 100% ACC after voice cloning
- Masking Position 3 (medium-low frequency): 92.14% ACC after voice cloning

### Increasing Mask Ratio (10% → 90%):

- ACC degrades: 100% → ~70%
- Audio quality severely destroyed: SECS from 1.0 → 0.1
- Trade-off: Strong watermark removal requires significant quality sacrifice

## Domain-Adversarial Training Attack

### Attacker with Public Extractor:

- Trains binary classifier to distinguish watermarked/unwatermarked
- Uses domain adversarial loss in TTS training
- **Result**:
  - TTS performance degraded (SECS: 0.9014 → 0.8844)
  - Method still achieves **100% extraction accuracy**

## Combined Attack Strategies

### Example: Resampling 16 kHz + MP3 Compression 16 kbps

- ACC: 100% → 99.94% (slight degradation)
- Quality: SECS 1.000 → 0.8575 (large degradation)

### General Finding:

- More severe attack strategies destroy utility of voice cloning
- Proposed method remains effective across combinations
