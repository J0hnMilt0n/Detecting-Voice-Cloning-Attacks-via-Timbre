# Real-world Service Evaluation

## Table VI: Performance against voice cloning attacks on commercial platforms

### PaddleSpeech [71] - English Speakers

| Speaker | PESQ↑  | SECS↑  | ACC↑   |
| ------- | ------ | ------ | ------ |
| P225    | 2.5958 | 0.8611 | 1.0000 |
| P226    | 2.7235 | 0.8701 | 1.0000 |
| P227    | 2.3573 | 0.8552 | 1.0000 |
| P228    | 2.3235 | 0.8537 | 1.0000 |
| P229    | 2.7419 | 0.8592 | 1.0000 |
| P230    | 1.7095 | 0.8519 | 1.0000 |

**Key Finding:** Exceptional 100% watermark extraction accuracy for all English speakers

### PaddleSpeech [71] - Chinese Speakers

| Speaker | PESQ↑  | SECS↑  | ACC↑   |
| ------- | ------ | ------ | ------ |
| D4      | 1.7642 | 0.7836 | 1.0000 |
| D6      | 1.9851 | 0.8034 | 1.0000 |
| D7      | 2.6490 | 0.7622 | 1.0000 |
| D8      | 2.0223 | 0.8219 | 1.0000 |
| D11     | 2.3808 | 0.7304 | 1.0000 |
| D12     | 1.2313 | 0.7103 | 1.0000 |

**Key Finding:** 100% accuracy maintained across Chinese speakers, demonstrating language-agnostic effectiveness

### Voice-Cloning-App [27] - English Speakers

| Speaker | PESQ↑  | SECS↑  | ACC↑   |
| ------- | ------ | ------ | ------ |
| P225    | 0.7809 | 0.7576 | 0.9000 |
| P226    | 1.5610 | 0.8564 | 0.9100 |
| P227    | 1.1913 | 0.7324 | 0.9000 |
| P228    | 1.1684 | 0.8781 | 0.9000 |
| P229    | 1.2601 | 0.8495 | 0.9500 |
| P230    | 1.2694 | 0.8799 | 0.9200 |

**Key Finding:** Satisfactory accuracy (≥90%) despite inferior synthesized voice quality

### so-vits-svc [28] - Voice Conversion Service

**Test Configuration:**

- 30 singing voices from Opencpop dataset (~5s per voice)
- Song: "Right Here Waiting" by Richard Marx
- 24 segments (10s per segment)
- Background music removed using Ultimate Vocal Remover

**Result:** **100% extraction accuracy** for each segment

## Summary of Real-world Service Testing

### Test Configuration Details:

**PaddleSpeech:**

- Platform: Baidu Paddle AI Studio
- Required data: 10 segments within 10 seconds
- Languages tested: English and Chinese
- Easy fine-tuning with just a few clicks

**Voice-Cloning-App:**

- Released executable software
- Required data: 10 segments within 10 seconds
- Language tested: English
- Follow documentation for voice cloning

**so-vits-svc:**

- Popular for singing song synthesis
- Voice conversion service
- Real-world singing voice cloning scenario

### Speakers Tested:

**English (VCTK dataset):**

- P225, P226, P227, P228, P229, P230

**Chinese (THCHS30 test set):**

- D4, D6, D7, D8, D11, D12

### Key Findings:

1. **PaddleSpeech**: Superior quality, 100% accuracy across both languages
2. **Voice-Cloning-App**: Lower quality, but still ≥90% accuracy
3. **so-vits-svc**: 100% accuracy in singing voice conversion
4. **Language-agnostic**: Works for both English and Chinese
5. **Service-agnostic**: Effective across different commercial platforms
6. **Practical applicability**: Requires only minimal training data (10 segments)
