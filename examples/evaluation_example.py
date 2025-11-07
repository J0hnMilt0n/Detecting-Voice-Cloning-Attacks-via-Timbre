"""
Example: Comprehensive evaluation of watermarking model.

This script demonstrates how to evaluate a trained model on a test dataset.
"""

import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import load_audio, normalize_audio, MetricsCalculator
from omegaconf import OmegaConf


def main():
    # Configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    checkpoint_path = Path(__file__).parent.parent / 'checkpoints' / 'best_model.pt'
    test_audio_dir = Path('path/to/your/test/audio/directory')
    
    # Load configuration
    config = OmegaConf.load(config_path)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = create_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully\n")
    
    # Generate watermark
    watermark = np.random.randint(0, 2, size=config.model.watermark_length).astype(np.float32)
    print(f"Test watermark: {watermark}\n")
    watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Get test audio files
    audio_files = list(test_audio_dir.glob('*.wav')) + list(test_audio_dir.glob('*.flac'))
    print(f"Found {len(audio_files)} test files\n")
    
    # Initialize metrics calculator
    metrics_calc = MetricsCalculator(
        sample_rate=config.audio.sample_rate,
        include_pesq=True,
        include_secs=True,
    )
    
    # Process each audio file
    print("Processing audio files...")
    for i, audio_file in enumerate(audio_files[:10], 1):  # Process first 10 files for demo
        print(f"[{i}/10] Processing {audio_file.name}")
        
        # Load audio
        audio = load_audio(audio_file, sample_rate=config.audio.sample_rate)
        audio = normalize_audio(audio)
        audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
        
        # Embed and extract watermark
        with torch.no_grad():
            watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)
            extracted_watermark = model.extract_watermark(watermarked_audio)
        
        # Update metrics
        metrics_calc.update(
            audio_tensor.cpu(),
            watermarked_audio.cpu(),
            watermark_tensor.cpu(),
            extracted_watermark.cpu(),
        )
    
    # Get mean metrics
    metrics = metrics_calc.get_mean_metrics()
    
    # Print results
    print("\n" + "="*60)
    print("Evaluation Results:")
    print("="*60)
    print(f"Signal-to-Noise Ratio (SNR): {metrics['snr']:.2f} dB")
    print(f"Bit Accuracy: {metrics['acc']:.4f} ({metrics['acc']*100:.2f}%)")
    
    if 'pesq' in metrics:
        print(f"PESQ (Perceptual Quality): {metrics['pesq']:.3f}")
    
    if 'secs' in metrics:
        print(f"SECS (Speaker Similarity): {metrics['secs']:.4f}")
    
    print("="*60)
    
    # Interpretation
    print("\nInterpretation:")
    print(f"- SNR > 20 dB: High quality watermarking (imperceptible)")
    print(f"- PESQ > 3.0: Good perceptual quality")
    print(f"- SECS > 0.9: High speaker similarity preserved")
    print(f"- Bit Accuracy > 95%: Robust watermark extraction")


if __name__ == '__main__':
    main()
