# Comparison with Traditional Methods

## Table VIII: Comparison with traditional audio watermarking methods against voice cloning attacks

'syn' indicates metrics related to synthesized speech quality  
'wm' represents metrics related to watermark embedding and extraction

| Method           | syn PESQ↑  | syn SECS↑  | wm SNR↑     | wm ACC↑        |
| ---------------- | ---------- | ---------- | ----------- | -------------- |
| FSVC [23]        | 0.9949     | 0.9139     | 21.1282     | 0.5554 (×)     |
| RFDLM [21]       | 1.0303     | 0.9179     | 19.4668     | 0.5096 (×)     |
| **The Proposed** | **1.0342** | **0.9085** | **28.1650** | **1.0000 (✓)** |

### Key Findings:

- Existing audio watermarking schemes (FSVC, RFDLM) cannot resist TTS model learning process
- Traditional methods: Watermarks cannot be retained in synthesized speech (~50% random guessing)
- **Proposed scheme**: Successfully retains watermark information (100% ACC)
- Better SNR compared to traditional methods
- Comparable or better synthesis quality

### Why Traditional Methods Fail:

**FSVC (Frequency Singular Value Coefficient modification):**

- Relies on time scaling invariant features
- Cannot handle complex voice cloning transformations
- Fails resynchronization with synthesized speech

**RFDLM (Robust Feature with DNN-based Learning):**

- Uses synchronization codes for resynchronization
- Voice cloning destroys synchronization codes
- Cannot adapt to indeterminate length of synthesized speech

**The Proposed Method:**

- Time-independent through repeated embedding in frequency domain
- Models voice cloning distortions in training
- Inherently robust to desynchronization
