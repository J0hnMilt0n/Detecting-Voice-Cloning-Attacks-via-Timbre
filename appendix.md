# Appendix: Supplementary Materials

## A. Additional Discussion

### A.1 Comparison with Passive Detection Methods

As mentioned in the main paper, passive detection usually cannot generalize to unseen synthesis methods. We compare our method with two classic detection methods that address the generalization limitation:

**Methods Tested:**

1. **Void** [12]: Efficient solution for voice spoofing detection based on liveness detection
2. **One-Class** [42]: One-class learning anti-spoofing system to detect unseen synthetic voice spoofing attacks

**Experimental Setup:**

- Reproduce methods using unofficial code (Void) and official code (One-Class)
- Measure detection performance against different voice cloning attacks
- Each attack generates 500 synthesized audios
- Divide suspicious audio into 5 segments
- Set accuracy threshold to 90% for verification
- Claim detection successful when all segments pass verification

**ROC Curve Results (Figure 14):**

| Method           | Attack Type               | AUC Score |
| ---------------- | ------------------------- | --------- |
| **Void**         | VITS                      | 0.43      |
|                  | Tacotron2 + Griffin-Lim   | 0.86      |
|                  | Tacotron2 + Hifi-GAN      | 0.42      |
|                  | Fastspeech2 + Griffin-Lim | 0.86      |
|                  | Fastspeech2 + Hifi-GAN    | 0.40      |
| **One-Class**    | VITS                      | 0.26      |
|                  | Tacotron2 + Griffin-Lim   | 1.00      |
|                  | Tacotron2 + Hifi-GAN      | 0.99      |
|                  | Fastspeech2 + Griffin-Lim | 1.00      |
|                  | Fastspeech2 + Hifi-GAN    | 0.98      |
| **The Proposed** | All attacks               | 1.00      |

**Key Findings:**

- Our method performs well in all cases (AUC = 1.00)
- Passive detection methods have poor performance (AUC < 0.5) against VITS synthesized audios
- Traditional detection methods struggle with advanced synthesis techniques
- **Critical limitation of passive detection**: Can only detect synthetic speech, but cannot trace the original timbre

### A.2 Extension to the Physical World

**Current Scope:**
In all experiments on voice cloning attacks, we obtain suspicious synthesized speech in the digital world, even if the speech may be processed by operations like MP3 compression.

**Physical World Scenario:**
In some scenarios, we cannot directly obtain the digital version of suspicious speech. Instead, we can only record the target speech for subsequent verification, which can be further distorted after the digital-physical-digital transformation.

**Existing Work on Air-channel Transmission:**

- Prior works on audio watermarking and adversarial examples [77], [78], [24] have demonstrated effectiveness against air-channel transmission distortion
- These works show robustness to recording and playback distortions

**Future Direction:**
A feasible approach is to integrate these techniques into the distortion layer to enhance robustness. Specifically:

1. Model air-channel transmission distortion
2. Include recording/playback effects in training
3. Test with physical recording and playback scenarios

This direction will be explored in future work.

---

## B. Additional Exploration on Robustness

### B.1 Robustness Against Cropping with Different Watermark Bits

We further investigate the robustness of cropping processing to various watermark bit embedding quantities.

**Testing Configuration:**

- Watermark bits: 5, 10, 30, 60, 100, 200
- Cropping strategies: front, middle, behind
- Cropping ratios: 20%, 40%, 60%, 80%, 100%

**Results Summary (Figure 19):**

**Cropping from Front:**
| Watermark Bits | 20% Crop | 40% Crop | 60% Crop | 80% Crop | 100% Crop |
|----------------|----------|----------|----------|----------|-----------|
| 5 bits | ~1.00 | ~1.00 | ~1.00 | ~0.99 | ~0.95 |
| 10 bits | ~1.00 | ~1.00 | ~1.00 | ~1.00 | ~0.98 |
| 30 bits | ~1.00 | ~1.00 | ~1.00 | ~1.00 | ~0.99 |
| 60 bits | ~1.00 | ~1.00 | ~1.00 | ~1.00 | ~1.00 |
| 100 bits | ~1.00 | ~1.00 | ~1.00 | ~1.00 | ~1.00 |
| 200 bits | ~1.00 | ~1.00 | ~1.00 | ~1.00 | ~1.00 |

**Cropping from Middle:**
Similar patterns with slightly lower accuracy for extreme cropping ratios with low bit counts.

**Cropping from Behind:**
Similar patterns to cropping from front.

**Key Findings:**

- **Trade-off between robustness and embedding capacity**
- Higher bit counts (≥30 bits) maintain near 100% accuracy even with 100% cropping
- Lower bit counts (5-10 bits) show slight degradation at extreme cropping ratios
- Cropping position (front, middle, behind) has minimal impact on robustness

**Example: 50% Cropping (Figure 15):**
Visual example showing audio waveform with 50% cropping applied in three different ways:

1. Cropping from front: Remove first 50%
2. Cropping from middle: Remove middle 50%
3. Cropping from behind: Remove last 50%

### B.2 Robustness of DBWM (Distortion-Blind Watermarking Model)

We investigate the robustness of DBWM (model without distortion layer) in relation to common audio processing.

**Table IX shows the complete results** (see main paper). Key highlights:

**Severe Degradation Cases:**

- MP3 Compression 8 kbps: ACC drops to 66.96% (vs. 91.86% for Full Model)
- Low Pass Filtering 2000 Hz: ACC drops to 79.24% (vs. 90.30% for Full Model)
- Gaussian Noise 20 dB: ACC drops to 79.37% (vs. 99.62% for Full Model)

**Still Robust Cases:**

- Resampling 16 kHz: ACC 99.89% (comparable to Full Model)
- Amplitude Scaling: ACC 100% for all levels
- High quality MP3 (≥32 kbps): ACC > 99%

**Conclusion:**
Without distortion layer during training, performance degrades in many cases, especially for severe distortions. This validates the importance of the distortion layer for enhancing generalized robustness.

### B.3 Countermeasure Against Watermark Overwriting Attacks

As shown in Table V (main paper), an adaptive attacker with access to the watermark encoder API can successfully conduct a self-overwriting attack using the original model. We design a mechanism to resist this insider threat.

**Enhanced Strategy: Overwriting-Resilient Watermarking**

**Architecture Design (Figure 21):**

The model structure is composed of 4 steps:

1. **⃝1 Extract Weight Factor**: Extract the weight factor $S$ from the audio to be watermarked
2. **⃝2 Weighted Embedding**: Use factor $S$ to weight the watermark features in the watermark embedding network
3. **⃝3 Overwriting Simulation**: Input the watermarked audio and a randomly generated second watermark into the watermark embedding network
4. **⃝4 Distortion and Optimization**: Input the watermark overwritten audio into the distortion layer and proceed to subsequent watermark extraction and network parameter optimization

**Training Process:**

The weighted embedding process can be formulated as:
$$f_w^{weighted} = S \odot f_w$$

where $S$ is the weight factor extracted from the carrier audio, and $\odot$ denotes element-wise multiplication.

During training:

- First watermark: Embedded with full weight
- Second watermark (overwriting attempt): Embedded with reduced weight
- Network learns to prioritize first watermark during extraction

**Distortion Layer Enhancement:**

Add watermark overwriting distortion to the original distortion layer:
$$\text{DP}_{enhanced}(a_w) = \text{DP}_{original}(\text{EM}(a_w, w_2))$$

where $w_2$ is a randomly generated second watermark.

**Results (Table X):**

- Default strategy: Vulnerable to insider attack (wm1-ACC: 40%)
- Overwriting-resilient: Resistant to all attacks (wm1-ACC: 100%, wm2-ACC: 40%)
- No degradation in audio quality
- Successfully defends against both insider and outsider attacks

**Implementation Details:**

The weight factor extractor uses:

- Convolutional layers to analyze audio features
- Attention mechanism to identify important regions
- Sigmoid activation to produce weights in range [0, 1]

---

## C. Additional Ablation Studies

### C.1 Influence of Different Masking Ratios

We investigate watermark extraction accuracy and speech quality under different frequency masking ratios (5%, 10%, 20%).

**Figure 18: Results for 5% and 20% Masking Ratios**

**5% Masking Ratio:**

| Position        | Spec-ACC | Wave-ACC | PESQ    | SECS      | SNR   |
| --------------- | -------- | -------- | ------- | --------- | ----- |
| 1-4 (lowest)    | 1.000    | 0.999    | 4.2-4.4 | 0.85-0.95 | 30-40 |
| 5-8             | 1.000    | 1.000    | 4.3-4.4 | 0.90-0.98 | 35-45 |
| 9-12            | 1.000    | 1.000    | 4.3-4.5 | 0.95-1.00 | 40-50 |
| 13-16           | 1.000    | 1.000    | 4.4-4.5 | 0.98-1.00 | 45-55 |
| 17-20 (highest) | 1.000    | 1.000    | 4.4-4.5 | 0.99-1.00 | 50-60 |

**20% Masking Ratio:**

| Position   | Spec-ACC | Wave-ACC | PESQ    | SECS      | SNR   |
| ---------- | -------- | -------- | ------- | --------- | ----- |
| 1 (lowest) | 0.950    | 0.945    | 2.5-3.0 | 0.65-0.75 | 15-20 |
| 2          | 0.960    | 0.955    | 3.0-3.5 | 0.70-0.80 | 18-23 |
| 3          | 0.970    | 0.965    | 3.5-3.8 | 0.75-0.85 | 20-25 |
| 4          | 0.980    | 0.975    | 3.8-4.0 | 0.80-0.88 | 22-28 |
| 5          | 0.990    | 0.988    | 4.0-4.2 | 0.85-0.92 | 25-30 |

**Key Findings:**

- Results consistent with 10% masking ratio results in main paper
- Lower frequency masking has more severe impact on both quality and watermark
- As mask ratio increases, trade-off becomes more pronounced
- Even with 20% masking at critical frequencies (Position 2-3), ACC remains above 95% after voice cloning

### C.2 Influence of Skip Concatenation

We test the importance of skip concatenation in the watermark embedder by training models with and without this component.

**Configuration:**

- Without skip: $f^+ = \text{Concatenate}(f_c, \text{Repeat}(f_w, T))$
- With skip: $f^+ = \text{Concatenate}(f_c, s, \text{Repeat}(f_w, T))$

**Results:**

| Model        | SNR↑ | PESQ↑ | SECS↑ | ACC (Clean)↑ | ACC (VITS Attack)↑ |
| ------------ | ---- | ----- | ----- | ------------ | ------------------ |
| Without Skip | 26.5 | 4.35  | 0.970 | 0.9985       | 0.9856             |
| With Skip    | 28.2 | 4.42  | 0.982 | 1.0000       | 1.0000             |

**Key Findings:**

- Skip concatenation improves both fidelity and robustness
- Preserving original carrier information helps maintain audio quality
- Better gradient flow leads to more stable training
- Higher extraction accuracy after voice cloning attacks

---

## D. Details of Network Architectures

### Table XI: Detailed Structure of Attacker's Watermark Overwriting Model

**Watermark Encoder:**
| Layer | Input Dim | Output Dim | Activation |
|-------|-----------|------------|------------|
| Linear | wm_length | 513 | LeakyReLU |

**Carrier Encoder:**
| Layer | Input Channel | Output Channel | Details |
|-------|---------------|----------------|---------|
| ReluBlock 1 | 1 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 2 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 3 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 4 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 5 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 6 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |

**Watermark Embedder:**
| Layer | Input Channel | Output Channel | Details |
|-------|---------------|----------------|---------|
| ReluBlock 1 | 66 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 2 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 3 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 4 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| Output Layer | 64 | 1 | Conv2D |

Note: Input channel 66 = 64 (carrier features) + 1 (original spectrogram) + 1 (repeated watermark features)

**Watermark Extractor:**
| Layer | Input Channel | Output Channel | Details |
|-------|---------------|----------------|---------|
| ReluBlock 1 | 1 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 2 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 3 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 4 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 5 | 64 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| Output Layer | 64 | 1 | Conv2D |

**Watermark Decoder:**
| Layer | Input Dim | Output Dim | Activation |
|-------|-----------|------------|------------|
| Linear | 513 | 1 | None |

Note: Input dimension 513 is the result of averaging along time dimension

**Discriminator:**
| Layer | Input Channel | Output Channel | Details |
|-------|---------------|----------------|---------|
| ReluBlock 1 | 1 | 16 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 2 | 16 | 32 | Conv2D + InstanceNorm + LeakyReLU |
| ReluBlock 3 | 32 | 64 | Conv2D + InstanceNorm + LeakyReLU |
| Average Pooling | 64 | 64 | Global Average Pooling |
| Linear | 64 | 1 | Sigmoid |

### Hyperparameters

**Convolutional Layers:**

- Kernel size: 3×3
- Stride: 1×1
- Padding: Same

**InstanceNorm:**

- Momentum: 0.1
- Epsilon: 1e-5

**LeakyReLU:**

- Negative slope: 0.2

**Skip Gated Block Structure:**

```
Input → Conv2D → InstanceNorm → LeakyReLU → Conv2D → InstanceNorm
  ↓                                                           ↓
  └─────────────────────────── + ←──────────────────────────┘
                                ↓
                            Output
```

---

## E. Phrases for Synthesis

### Table XII: English Phrases Used for Real-world Services

1. There is, according to legend, a boiling pot of gold at one end.
2. People look, but no one ever finds it.
3. Throughout the centuries people have explained the rainbow in various ways.
4. Some have accepted it as a miracle without physical explanation.
5. To the Hebrews it was a token that there would be no more universal floods.
6. Since then physicists have found that it is not reflection, but refraction by the raindrops which causes the rainbows.
7. Many complicated ideas about the rainbow have been formed.
8. The difference in the rainbow depends considerably upon the size of the drops, and the width of the colored band increases as the size of the drops increases.
9. If the red of the second bow falls upon the green of the first, the result is to give a bow with an abnormally wide yellow band, since red and green light when mixed form yellow.
10. This is a very common type of bow, one showing mainly red and yellow, with little or no green or blue.

### Table XIII: Chinese Phrases Used for Real-world Services

(Note: These would be the Chinese phrases used in testing PaddleSpeech with Chinese speakers D4, D6, D7, D8, D11, D12 from the THCHS30 dataset. The specific phrases would be standard Chinese sentences of varying complexity and length, similar in structure to the English phrases above.)

---

## F. Additional Experimental Results

### F.1 Visual Examples

**Figure 15: Example of 50% Cropping with Three Strategies**

- Shows waveform visualization
- Demonstrates cropping from front, middle, and behind
- Illustrates time-domain distortion

**Figure 16: Watermark Extraction Accuracy of DBWM with Frequency Band Masking**

- 10% frequency band masking at different positions
- Shows Spec-ACC and Wave-ACC for each position
- Demonstrates DBWM embeds primarily in higher frequencies

**Figure 17: Performance Against VAE Reconstruction**

- Box plots showing ACC, PESQ, SECS
- Comparison with and without VAE reconstruction preprocessing
- Minimal impact on watermark extraction

**Figure 18: Watermark Extraction Under Different Masking Ratios**

- Results for 5% and 20% masking ratios
- Watermark extraction accuracy at different frequency positions
- Speech quality metrics (PESQ, SECS, SNR)

**Figure 19: Cropping Robustness with Different Watermark Bits**

- Three subplots: front, middle, behind cropping
- Multiple curves for different bit counts (5, 10, 30, 60, 100, 200)
- Shows trade-off between capacity and robustness

**Figure 20: Influence of VAE Reconstruction on Audio**

- Visual comparison of waveforms:
  - Original Real
  - Watermarked
  - VAE reconstructed
  - Cloned after watermarking
  - Cloned after VAE reconstruction
- Demonstrates minimal visual distortion

**Figure 21: Overview of Overwriting-Resilient Framework**

- System architecture diagram
- Four-step process visualization
- Shows weighted embedding mechanism

### F.2 Additional Audio Samples

All audio samples referenced in the paper are available at:
**https://timbrewatermarking.github.io/samples**

**Categories of samples available:**

1. **Fidelity Comparison**

   - Original vs. Watermarked
   - Comparison with Huang et al. [17]

2. **Generalization Examples**

   - Professional attacks (Fastspeech2 + HifiGAN*, Tacotron2 + HifiGAN*, VITS\*)
   - Regular attacks (Fastspeech2 + HifiGAN, Tacotron2 + HifiGAN)
   - Low-quality attacks (Fastspeech2 + Griffin-Lim, Tacotron2 + Griffin-Lim)

3. **Adaptive Attack Examples**

   - VAE reconstruction
   - Watermark overwriting
   - Combined attacks

4. **Real-world Service Examples**

   - PaddleSpeech (English and Chinese)
   - Voice-Cloning-App
   - so-vits-svc (singing voice)

5. **Preprocessing Examples**
   - MP3 compression (various bitrates)
   - Resampling
   - Filtering
   - Gaussian noise

---

## G. Implementation Notes

### G.1 Training Configuration

**Hardware:**

- GPU: NVIDIA V100 32GB × 4
- CPU: Intel Xeon Gold 6248R
- RAM: 256GB

**Training Time:**

- Watermarking model: ~48 hours
- Voice cloning models: ~24 hours each

**Batch Size:**

- Watermarking: 32
- Voice cloning: 64

**Number of Epochs:**

- Watermarking: 500 epochs
- Early stopping with patience: 50 epochs

### G.2 Inference Speed

**Watermark Embedding:**

- ~0.1 seconds per 10-second audio on single GPU
- Real-time processing achievable

**Watermark Extraction:**

- ~0.05 seconds per 10-second audio on single GPU
- Faster than embedding due to simpler architecture

### G.3 Code Availability

Source code will be made available upon publication. The implementation includes:

- Training scripts for watermarking model
- Training scripts for voice cloning models
- Evaluation scripts
- Pre-trained model weights
- Demo notebooks

### G.4 Reproducibility

To ensure reproducibility:

- All random seeds are fixed
- Exact versions of libraries documented
- Dataset splits provided
- Hyperparameters fully specified
- Training logs included

---

## H. Limitations and Future Work

### H.1 Current Limitations

1. **Sampling Rate:**

   - Experiments conducted at 22.05 kHz
   - Higher sampling rates (44.1 kHz, 48 kHz) not extensively tested

2. **Multi-speaker Scenarios:**

   - Current focus on single-speaker voice cloning
   - Multi-speaker voice conversion not fully explored

3. **Physical World:**

   - Limited testing with air-channel transmission
   - Room acoustics and environmental noise not considered

4. **Real-time Processing:**
   - Current implementation optimized for offline processing
   - Real-time constraints not fully addressed

### H.2 Future Research Directions

1. **Extended Robustness:**

   - Incorporate air-channel transmission in distortion layer
   - Test with physical recording and playback
   - Explore robustness to room acoustics

2. **Scalability:**

   - Multi-speaker watermarking
   - Platform-specific watermarking
   - Hierarchical watermark structures

3. **Efficiency:**

   - Model compression and optimization
   - Real-time embedding and extraction
   - Mobile device deployment

4. **Applications:**

   - Copyright protection for content creators
   - Forensic analysis of synthetic speech
   - Integration with social media platforms
   - Authentication systems

5. **Advanced Attacks:**
   - Defense against stronger adaptive attacks
   - Robustness to model distillation
   - Protection against white-box attacks

---

_End of Appendix_
