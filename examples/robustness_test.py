"""
Example: Robustness testing against various audio distortions.

This script demonstrates testing the watermark robustness against different
types of audio distortions and attacks.
"""

import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import (
    load_audio, 
    normalize_audio, 
    augment_crop,
    augment_compress,
    augment_noise,
    augment_resample,
    calculate_bit_accuracy,
)
from omegaconf import OmegaConf


def test_robustness(model, audio_tensor, watermark_tensor, device):
    """Test watermark robustness against various distortions."""
    results = {}
    
    # Embed watermark
    with torch.no_grad():
        watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)
    
    # Test 1: No distortion (baseline)
    with torch.no_grad():
        extracted = model.extract_watermark(watermarked_audio)
    extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
    original_binary = watermark_tensor.cpu().numpy().astype(int)
    results['no_distortion'] = calculate_bit_accuracy(original_binary, extracted_binary)
    
    # Test 2: Cropping
    for crop_ratio in [0.8, 0.5, 0.3]:
        distorted = augment_crop(watermarked_audio, crop_ratio=crop_ratio)
        with torch.no_grad():
            extracted = model.extract_watermark(distorted)
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        results[f'crop_{int(crop_ratio*100)}%'] = calculate_bit_accuracy(original_binary, extracted_binary)
    
    # Test 3: MP3 compression
    for bitrate in [128, 64, 32]:
        distorted = augment_compress(watermarked_audio, bitrate=bitrate)
        with torch.no_grad():
            extracted = model.extract_watermark(distorted)
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        results[f'mp3_{bitrate}kbps'] = calculate_bit_accuracy(original_binary, extracted_binary)
    
    # Test 4: Additive noise
    for snr_db in [30, 20, 10]:
        distorted = augment_noise(watermarked_audio, snr_db=snr_db)
        with torch.no_grad():
            extracted = model.extract_watermark(distorted)
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        results[f'noise_{snr_db}dB'] = calculate_bit_accuracy(original_binary, extracted_binary)
    
    # Test 5: Resampling
    for target_sr in [16000, 8000]:
        distorted = augment_resample(watermarked_audio, original_sr=22050, target_sr=target_sr)
        with torch.no_grad():
            extracted = model.extract_watermark(distorted)
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        results[f'resample_{target_sr}Hz'] = calculate_bit_accuracy(original_binary, extracted_binary)
    
    return results


def main():
    # Configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    checkpoint_path = Path(__file__).parent.parent / 'checkpoints' / 'best_model.pt'
    test_audio = 'path/to/your/test_audio.wav'
    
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
    
    # Load audio
    audio = load_audio(test_audio, sample_rate=config.audio.sample_rate)
    audio = normalize_audio(audio)
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    print(f"Audio loaded: {audio.shape} samples\n")
    
    # Test robustness
    print("Testing watermark robustness...\n")
    results = test_robustness(model, audio_tensor, watermark_tensor, device)
    
    # Print results
    print("="*60)
    print("Robustness Test Results:")
    print("="*60)
    
    for test_name, accuracy in results.items():
        status = "✓" if accuracy > 0.9 else "✗"
        print(f"{status} {test_name:.<30} {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    print("="*60)
    print("\nNote:")
    print("- Accuracy > 90% indicates robust watermark")
    print("- Cropping and compression are common in practice")
    print("- Time-independent design helps resist cropping attacks")


if __name__ == '__main__':
    main()
