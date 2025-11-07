"""
Example: Extracting watermarks from audio files.

This script demonstrates how to extract watermarks from watermarked audio files.
"""

import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import load_audio, normalize_audio
from omegaconf import OmegaConf


def main():
    # Configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    checkpoint_path = Path(__file__).parent.parent / 'checkpoints' / 'best_model.pt'
    input_audio = 'path/to/your/watermarked_audio.wav'
    
    # Original watermark for comparison (if known)
    original_watermark = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=int)
    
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
    print("Model loaded successfully")
    
    # Load audio
    audio = load_audio(input_audio, sample_rate=config.audio.sample_rate)
    audio = normalize_audio(audio)
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    print(f"Audio loaded: {audio.shape} samples")
    
    # Extract watermark
    with torch.no_grad():
        extracted_watermark = model.extract_watermark(audio_tensor)
    
    extracted_watermark = extracted_watermark.squeeze(0).cpu().numpy()
    extracted_binary = (extracted_watermark > 0.5).astype(int)
    
    print(f"\nExtracted watermark (continuous): {extracted_watermark}")
    print(f"Extracted watermark (binary): {extracted_binary}")
    
    # Compare with original if available
    if original_watermark is not None:
        bit_accuracy = np.mean(extracted_binary == original_watermark)
        correct_bits = np.sum(extracted_binary == original_watermark)
        total_bits = len(original_watermark)
        
        print(f"\nOriginal watermark: {original_watermark}")
        print(f"Bit accuracy: {bit_accuracy:.4f} ({correct_bits}/{total_bits} bits correct)")


if __name__ == '__main__':
    main()
