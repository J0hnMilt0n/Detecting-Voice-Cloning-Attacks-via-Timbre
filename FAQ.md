# Frequently Asked Questions (FAQ)

## General Questions

### Q: What is timbre watermarking?

**A:** Timbre watermarking embeds imperceptible information into audio by modifying the frequency characteristics (timbre) of the sound. This watermark persists even after voice cloning attacks, allowing detection of unauthorized voice synthesis.

### Q: How does this differ from traditional audio watermarking?

**A:** Traditional methods often fail against voice cloning because the cloning process transforms the audio through normalization, mel-spectrogram conversion, and neural vocoding. Our method is specifically designed to survive these transformations through:

- Time-independent design (repeated embedding)
- Frequency-domain embedding
- Distortion-aware training

### Q: What are the performance targets?

**A:** Based on the paper:

- **SNR**: >20 dB (imperceptible to humans)
- **Bit Accuracy**: >98% (robust extraction)
- **PESQ**: >3.5 (high perceptual quality)
- **SECS**: >0.95 (speaker identity preserved)

## Installation & Setup

### Q: What are the system requirements?

**A:**

- Python 3.8 or higher
- 8GB+ RAM recommended
- GPU optional but recommended for training (CUDA-compatible)
- ~5GB disk space for dependencies

### Q: Installation fails with "pesq" error. What should I do?

**A:** PESQ requires specific system libraries. Solutions:

1. Skip PESQ during evaluation: `--no_pesq` flag
2. Use conda: `conda install -c conda-forge pesq`
3. Install system dependencies (Linux): `sudo apt-get install libsndfile1`

### Q: How do I verify installation?

**A:** Run the test suite:

```bash
python tests/test_watermarking.py
```

All 10 tests should pass.

## Training

### Q: How much training data do I need?

**A:** Minimum recommendations:

- **Training**: 10+ hours of diverse speech
- **Validation**: 1-2 hours
- More data = better generalization

### Q: How long does training take?

**A:**

- **With GPU**: ~6-12 hours for 100 epochs on 20 hours of audio
- **CPU only**: Not recommended (10-20x slower)

### Q: What if I don't have a GPU?

**A:** Options:

1. Use smaller batch size (e.g., 8 instead of 32)
2. Train for fewer epochs
3. Use cloud services (Google Colab, AWS)
4. Use pre-trained models if available

### Q: Training loss is not decreasing. What's wrong?

**A:** Common issues:

1. **Learning rate too high/low**: Try 1e-5 to 5e-5
2. **Batch size**: Try reducing if GPU memory is limited
3. **Data quality**: Check audio normalization
4. **Loss weights**: Adjust λe, λw, λadv in config

### Q: Model is overfitting. How do I fix it?

**A:** Solutions:

1. Add more training data
2. Increase data augmentation
3. Reduce model capacity
4. Add dropout (requires code modification)
5. Enable early stopping (default: enabled)

## Usage

### Q: What audio formats are supported?

**A:**

- **Input**: WAV, FLAC (any format librosa supports)
- **Output**: WAV (configurable sample rate)
- Automatically converts sample rates and mono/stereo

### Q: Can I use different watermark lengths?

**A:** Yes, but requires retraining:

1. Update `watermark_length` in config
2. Retrain model from scratch
3. Default is 10 bits (1024 unique watermarks)

### Q: How do I embed multiple different watermarks?

**A:**

- Each audio file can have a unique watermark
- Specify different watermarks for different files
- Use random watermarks: omit `--watermark` flag

### Q: The watermark extraction accuracy is low. Why?

**A:** Possible causes:

1. **Audio modified after embedding**: Check for heavy processing
2. **Different model for embed/extract**: Use same checkpoint
3. **Audio too short**: Minimum ~1 second recommended
4. **Model not trained enough**: Check validation metrics

## Performance & Optimization

### Q: Inference is too slow. How to speed up?

**A:** Options:

1. Export to TorchScript:
   ```bash
   python scripts/model_converter.py torchscript \
     --checkpoint model.pt --output model_jit.pt
   ```
2. Use quantization:
   ```bash
   python scripts/model_converter.py quantize \
     --checkpoint model.pt --output model_quant.pt
   ```
3. Use GPU if available
4. Process multiple files in parallel (batch_process.py)

### Q: Model file is too large. Can I reduce it?

**A:** Yes:

1. Save minimal checkpoint (model weights only):
   ```bash
   python scripts/model_converter.py convert \
     --checkpoint full_model.pt --output minimal.pt --format minimal
   ```
2. Use quantization (reduces size by ~75%)
3. Remove discriminator for inference-only deployment

### Q: Can I run this on mobile/embedded devices?

**A:** Possible with optimization:

1. Export to ONNX for mobile frameworks
2. Apply quantization
3. Consider model distillation (not included)
4. May need to simplify architecture

## Troubleshooting

### Q: Getting "CUDA out of memory" error

**A:** Solutions:

1. Reduce batch size in config
2. Reduce audio length
3. Use gradient accumulation
4. Use CPU (slower but works)

### Q: Audio quality is poor after watermarking

**A:** Checks:

1. Verify SNR is >20 dB
2. Check if model trained long enough
3. Increase λe (embedding loss weight)
4. Verify input audio quality

### Q: Watermark not surviving voice cloning

**A:** This could mean:

1. Model needs more training
2. Distortion layer not matching target voice cloning system
3. Voice cloning is too aggressive
4. Consider adaptive training on specific voice cloning system

### Q: Scripts crash with "module not found"

**A:** Ensure package installed:

```bash
pip install -e .
```

## Advanced Topics

### Q: How do I train on my own voice cloning system?

**A:** Modify distortion layer in `src/models/distortion.py`:

1. Replace with your voice cloning pipeline
2. Ensure differentiable (or use approximations)
3. Retrain model

### Q: Can I use this for music instead of speech?

**A:** Possible but not optimal:

1. Current model trained on speech
2. Would need retraining on music
3. May need architecture adjustments
4. Frequency ranges differ (speech: 80-8000Hz, music: wider)

### Q: How to detect if audio is watermarked?

**A:**

- Extract watermark and check confidence
- High bit accuracy (>95%) suggests watermarked
- Low accuracy suggests no watermark or heavily modified

### Q: Can adversaries remove the watermark?

**A:** The paper addresses this:

- Removing watermark degrades audio quality significantly
- Adversarial attacks tested (see paper Section VI-C)
- Robust against most practical attacks
- No perfect solution exists (security vs. quality trade-off)

### Q: How to handle different languages?

**A:**

- Model should generalize across languages (timbre-based)
- Test on your target language
- May need language-specific training for best results

## Research & Development

### Q: How do I modify the model architecture?

**A:**

1. Edit `src/models/modules.py` or `watermarking_model.py`
2. Update config if needed
3. Retrain from scratch
4. Compare results with baseline

### Q: Can I add additional losses?

**A:** Yes, in `scripts/train.py`:

1. Define new loss function
2. Add to `compute_losses()` method
3. Add weight to config
4. Update total loss calculation

### Q: How to implement real-time watermarking?

**A:** Considerations:

1. Export to TorchScript/ONNX
2. Use streaming STFT
3. Process in chunks with overlap
4. Trade-off latency vs. quality

### Q: Where can I find the pre-trained models?

**A:**

- Not included in this repository
- Train your own using provided code
- Contact authors if research purposes

## Support

### Q: I found a bug. What should I do?

**A:**

1. Check if already reported in Issues
2. Ensure you're using latest version
3. Create detailed bug report with:
   - Error message
   - Steps to reproduce
   - System information
   - Relevant code/config

### Q: How can I contribute?

**A:** See CONTRIBUTING.md:

1. Fork repository
2. Create feature branch
3. Make changes with tests
4. Submit pull request

### Q: Where can I get help?

**A:**

1. Check documentation first
2. Search existing issues
3. Open new issue with details
4. Provide minimal reproducible example

## Citation & License

### Q: How do I cite this work?

**A:** Use the BibTeX in README:

```bibtex
@inproceedings{liu2024detecting,
  title={Detecting Voice Cloning Attacks via Timbre Watermarking},
  author={Liu, Chang and Zhang, Jie and Xie, Yi and Chen, Yingying and Ji, Xiaoyu and Xu, Wenyuan},
  booktitle={NDSS},
  year={2024}
}
```

### Q: Can I use this commercially?

**A:**

- Check paper license (NDSS 2024)
- Implementation provided as-is
- Verify with original authors for commercial use

### Q: Is this production-ready?

**A:**

- Code is well-tested and documented
- Suitable for research and prototyping
- For production: thorough testing on your use case recommended
- Consider security implications and adversarial robustness

---

**Don't see your question?** Open an issue on GitHub or check the documentation in `docs/`.
