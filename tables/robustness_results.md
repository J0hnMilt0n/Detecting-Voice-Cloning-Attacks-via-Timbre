# Robustness Results

## Table III: Impact of different preprocessing operations on speech quality and robustness

| Preprocessing           | Parameter  | SNR↑    | PESQ↑  | SECS↑  | ACC↑   |
| ----------------------- | ---------- | ------- | ------ | ------ | ------ |
| **Resampling**          | 16 kHz     | 34.8115 | 4.4967 | 1.0000 | 1.0000 |
|                         | 8 kHz      | 17.1642 | 4.4961 | 0.9025 | 0.9940 |
| **Amplitude Scaling**   | 20%        | 1.9382  | 4.4918 | 0.9575 | 1.0000 |
|                         | 40%        | 4.4368  | 4.4973 | 0.9596 | 1.0000 |
|                         | 60%        | 7.9589  | 4.4986 | 0.9772 | 1.0000 |
|                         | 80%        | 13.9790 | 4.4991 | 0.9942 | 1.0000 |
| **MP3 Compression**     | 8 kbps     | 9.0414  | 2.2115 | 0.7565 | 0.9186 |
|                         | 16 kbps    | 13.1554 | 3.3484 | 0.9552 | 0.9992 |
|                         | 24 kbps    | 15.2631 | 3.9259 | 0.9888 | 0.9999 |
|                         | 32 kbps    | 17.2272 | 4.0695 | 0.9962 | 1.0000 |
|                         | 40 kbps    | 18.7795 | 4.1902 | 0.9975 | 1.0000 |
|                         | 48 kbps    | 20.8746 | 4.3122 | 0.9986 | 1.0000 |
|                         | 56 kbps    | 22.8885 | 4.3813 | 0.9991 | 1.0000 |
|                         | 64 kbps    | 23.9958 | 4.4136 | 0.9992 | 1.0000 |
| **Recount**             | 8 bps      | 22.9103 | 3.1708 | 0.9757 | 0.9995 |
| **Median Filtering**    | 5 Samples  | 14.8666 | 3.6664 | 0.9459 | 1.0000 |
|                         | 15 Samples | 8.9079  | 2.5726 | 0.7875 | 0.9933 |
|                         | 25 Samples | 5.3999  | 2.1427 | 0.7338 | 0.9806 |
|                         | 35 Samples | 3.2550  | 1.8721 | 0.6861 | 0.9402 |
| **Low Pass Filtering**  | 2000 Hz    | 12.8558 | 3.8824 | 0.7280 | 0.9030 |
| **High Pass Filtering** | 500 Hz     | 3.7635  | 3.7919 | 0.6551 | 1.0000 |
| **Gaussian Noise**      | 20 dB      | 20.0002 | 3.1287 | 0.9104 | 0.9962 |
|                         | 25 dB      | 24.9989 | 3.5182 | 0.9670 | 0.9995 |
|                         | 30 dB      | 29.9981 | 3.8662 | 0.9919 | 1.0000 |
|                         | 35 dB      | 34.9941 | 4.1277 | 0.9981 | 1.0000 |
|                         | 40 dB      | 39.9888 | 4.3038 | 0.9994 | 1.0000 |

### Key Findings:

- **Above 90% ACC** in all cases
- Robust against various preprocessing operations
- Even severe operations (e.g., MP3 8kbps) maintain reasonable accuracy (91.86%)
- Cropping robustness: 100% accuracy even with 90% of audio cropped

## Cropping Robustness Summary

Testing three cropping strategies:

1. **Cropping from front**
2. **Cropping from middle**
3. **Cropping from behind**

**Results:**

- 90% cropping ratio: 100% watermark extraction accuracy
- Demonstrates intrinsic robustness to time domain distortions
- Can resist desynchronization attacks
- Unlike prior works, directly crops audio to lose synchronization
