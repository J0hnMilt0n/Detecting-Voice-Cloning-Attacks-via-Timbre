"""
Example: Embedding watermarks into audio files.

This script demonstrates how to use the trained model to embed watermarks
into audio files.
"""

import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import load_audio, save_audio, normalize_audio
from omegaconf import OmegaConf


def main():
    # Configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    checkpoint_path = Path(__file__).parent.parent / 'checkpoints' / 'best_model.pt'
    input_audio = 'path/to/your/input.wav'
    output_audio = 'path/to/your/output.wav'
    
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
    
    # Generate watermark (10-bit binary)
    watermark = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.float32)
    print(f"Watermark: {watermark}")
    
    # Load audio
    audio = load_audio(input_audio, sample_rate=config.audio.sample_rate)
    audio = normalize_audio(audio)
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    print(f"Audio loaded: {audio.shape} samples")
    
    # Embed watermark
    watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)
    
    print("Watermark embedded successfully")
    
    # Save watermarked audio
    watermarked_audio = watermarked_audio.squeeze(0).cpu().numpy()
    save_audio(output_audio, watermarked_audio, sample_rate=config.audio.sample_rate)
    print(f"Watermarked audio saved to {output_audio}")
    
    # Verify by extracting watermark
    watermarked_audio_tensor = torch.from_numpy(watermarked_audio).unsqueeze(0).to(device)
    
    with torch.no_grad():
        extracted_watermark = model.extract_watermark(watermarked_audio_tensor)
    
    extracted_watermark = extracted_watermark.squeeze(0).cpu().numpy()
    extracted_binary = (extracted_watermark > 0.5).astype(int)
    
    print(f"Extracted watermark: {extracted_binary}")
    print(f"Original watermark:  {watermark.astype(int)}")
    print(f"Bit accuracy: {np.mean(extracted_binary == watermark.astype(int)):.4f}")


if __name__ == '__main__':
    main()
