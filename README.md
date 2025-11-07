# Detecting Voice Cloning Attacks via Timbre Watermarking

## Overview

This repository contains the research paper and supplementary materials for "Detecting Voice Cloning Attacks via Timbre Watermarking", published at the Network and Distributed System Security (NDSS) Symposium 2024.

## Abstract

This work introduces a novel concept called "Timbre Watermarking" to protect released audio content from voice cloning attacks. The solution embeds watermark information into the frequency domain of speech, making it robust against common preprocessing operations while maintaining high fidelity. The framework demonstrates effectiveness against various voice cloning attacks and is validated on real-world services.

## Key Contributions

1. **Novel Defense Concept**: Introduction of "Timbre Watermarking" as a proactive defense against voice cloning attacks
2. **End-to-End Framework**: A robust watermarking system that embeds information in the frequency domain with repeated embedding strategy
3. **Generalization**: Integration of a distortion layer that models common voice cloning processes to achieve broad applicability
4. **Real-world Validation**: Demonstrated effectiveness on commercial services including PaddleSpeech, Voice-Cloning-App, and so-vits-svc

## Repository Structure

```
├── README.md                       # This file
├── paper.md                        # Full research paper
├── appendix.md                     # Supplementary materials and experiments
├── references.md                   # Bibliography
└── tables/                         # All experimental results tables
    ├── generalization_results.md
    ├── robustness_results.md
    ├── adaptive_attacks_results.md
    └── realworld_evaluation.md
```

## Key Results

- **100% watermark extraction accuracy** across different professional voice cloning attacks
- **Robust against cropping**: 100% accuracy even when 90% of audio is cropped
- **Real-world effectiveness**: Successfully detects voice cloning from commercial services
- **Superior fidelity**: Better audio quality compared to adversarial perturbation methods

## Citation

```bibtex
@inproceedings{timbrewatermarking2024,
  title={Detecting Voice Cloning Attacks via Timbre Watermarking},
  booktitle={Network and Distributed System Security (NDSS) Symposium 2024},
  year={2024},
  month={February},
  location={San Diego, CA, USA},
  doi={10.14722/ndss.2024.24200}
}
```

## Links

- **Audio Samples**: https://timbrewatermarking.github.io/samples
- **ArXiv**: arXiv:2312.03410v1 [cs.SD]
- **DOI**: https://dx.doi.org/10.14722/ndss.2024.24200

## Contact

For questions or collaborations, please refer to the paper for author contact information.

## License

This research is published under the Network and Distributed System Security (NDSS) Symposium 2024.
ISBN 1-891562-93-2
