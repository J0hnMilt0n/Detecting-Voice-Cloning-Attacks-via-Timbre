# Generalization Results

## Table I: Generalization across different voice cloning attacks

\* denotes using a watermarked dataset to train the acoustic model or fine-tune the vocoder, otherwise using a watermark-free dataset. Red, blue, and gray areas represent professional, regular, and low-quality attacks, respectively.

| Acoustic Model    | Vocoder          | PESQ↑  | SECS↑  | ACC↑   | Attack Type      |
| ----------------- | ---------------- | ------ | ------ | ------ | ---------------- |
| Fastspeech2\* [8] | Hifi-GAN\* [40]  | 1.0578 | 0.8957 | 1.0000 | **Professional** |
| Fastspeech2\* [8] | Hifi-GAN [40]    | 1.0712 | 0.8965 | 0.9933 | **Regular**      |
| Fastspeech2\* [8] | Griffin-Lim [38] | 1.1129 | 0.7034 | 1.0000 | **Low-quality**  |
| Tacotron2\* [36]  | Hifi-GAN\* [40]  | 1.1143 | 0.8598 | 1.0000 | **Professional** |
| Tacotron2\* [36]  | Hifi-GAN [40]    | 1.1136 | 0.8626 | 0.9988 | **Regular**      |
| Tacotron2\* [36]  | Griffin-Lim [38] | 1.1971 | 0.7125 | 1.0000 | **Low-quality**  |
| VITS\* [30]       | -                | 1.0342 | 0.9085 | 1.0000 | **Professional** |

### Key Findings:

- **Professional attacks**: 100% watermark extraction accuracy
- **Regular attacks**: Over 99% accuracy
- **Low-quality attacks**: 100% accuracy
- Quality of synthesized speech comparable across watermarked and non-watermarked training

## Table II: Extraction results with all models trained on watermark-free data

| Acoustic Model  | Vocoder          | PESQ↑  | SECS↑  | ACC↑   |
| --------------- | ---------------- | ------ | ------ | ------ |
| Fastspeech2 [8] | Hifi-GAN [40]    | 1.0416 | 0.9031 | 0.5270 |
| Fastspeech2 [8] | Griffin-Lim [38] | 1.0756 | 0.7158 | 0.5208 |
| Tacotron2 [36]  | Hifi-GAN [40]    | 1.1294 | 0.9028 | 0.5744 |
| Tacotron2 [36]  | Griffin-Lim [38] | 1.1916 | 0.7126 | 0.5559 |
| VITS [30]       | -                | 0.8788 | 0.9231 | 0.4773 |

### Key Findings:

- Without watermarks, extraction accuracy behaves like random guessing (~50%)
- Highlights effectiveness of the timbre watermarking solution
- Watermark-free training produces similar or better synthesis quality
