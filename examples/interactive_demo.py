"""
Jupyter notebook for interactive watermarking demonstration.

This notebook provides an interactive environment to:
1. Load and visualize audio files
2. Embed watermarks with real-time audio playback
3. Extract and verify watermarks
4. Test robustness against various distortions
5. Visualize spectrograms before/after watermarking
"""

# Cell 1: Setup and Imports
import torch
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path
import IPython.display as ipd
from omegaconf import OmegaConf
import sys

# Add src to path
sys.path.append('../src')

from models import create_model
from utils import (
    load_audio, save_audio, normalize_audio,
    calculate_snr, calculate_bit_accuracy,
    augment_crop, augment_compress, augment_noise
)

print("✓ Imports successful")

# Cell 2: Configuration
# Load model configuration
config_path = '../configs/default_config.yaml'
checkpoint_path = '../checkpoints/best_model.pt'

config = OmegaConf.load(config_path)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Device: {device}")
print(f"Sample rate: {config.audio.sample_rate} Hz")
print(f"Watermark length: {config.model.watermark_length} bits")

# Cell 3: Load Model
model = create_model(config).to(device)

try:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✓ Model loaded successfully")
except FileNotFoundError:
    print("⚠ Checkpoint not found. Please train the model first.")
    print("Run: python scripts/train.py --config configs/default_config.yaml")

# Cell 4: Helper Functions
def plot_waveform(audio, sr, title="Waveform"):
    """Plot audio waveform."""
    plt.figure(figsize=(14, 4))
    librosa.display.waveshow(audio, sr=sr)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

def plot_spectrogram(audio, sr, title="Spectrogram"):
    """Plot audio spectrogram."""
    plt.figure(figsize=(14, 5))
    D = librosa.stft(audio)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()

def compare_audio(original, watermarked, sr):
    """Compare original and watermarked audio."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    
    # Waveforms
    librosa.display.waveshow(original, sr=sr, ax=axes[0, 0])
    axes[0, 0].set_title("Original Waveform")
    axes[0, 0].set_xlabel("Time (s)")
    
    librosa.display.waveshow(watermarked, sr=sr, ax=axes[0, 1])
    axes[0, 1].set_title("Watermarked Waveform")
    axes[0, 1].set_xlabel("Time (s)")
    
    # Spectrograms
    D_orig = librosa.amplitude_to_db(np.abs(librosa.stft(original)), ref=np.max)
    librosa.display.specshow(D_orig, sr=sr, x_axis='time', y_axis='hz', ax=axes[1, 0])
    axes[1, 0].set_title("Original Spectrogram")
    
    D_water = librosa.amplitude_to_db(np.abs(librosa.stft(watermarked)), ref=np.max)
    librosa.display.specshow(D_water, sr=sr, x_axis='time', y_axis='hz', ax=axes[1, 1])
    axes[1, 1].set_title("Watermarked Spectrogram")
    
    plt.tight_layout()
    plt.show()

print("✓ Helper functions defined")

# Cell 5: Load Test Audio
# Change this to your test audio file
audio_path = 'path/to/your/test_audio.wav'

try:
    audio = load_audio(audio_path, sample_rate=config.audio.sample_rate)
    audio = normalize_audio(audio)
    print(f"✓ Loaded audio: {len(audio)} samples ({len(audio)/config.audio.sample_rate:.2f} seconds)")
    
    # Play original audio
    print("\n🔊 Original Audio:")
    ipd.display(ipd.Audio(audio, rate=config.audio.sample_rate))
    
    # Visualize
    plot_waveform(audio, config.audio.sample_rate, "Original Audio Waveform")
    plot_spectrogram(audio, config.audio.sample_rate, "Original Audio Spectrogram")
    
except FileNotFoundError:
    print("⚠ Audio file not found. Please update the audio_path variable.")
    audio = None

# Cell 6: Generate Watermark
# Create a custom watermark (10 bits)
watermark = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.float32)

print(f"Watermark: {watermark.astype(int)}")
print(f"Binary: {''.join(map(str, watermark.astype(int)))}")

# Cell 7: Embed Watermark
if audio is not None:
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        watermarked_audio_tensor = model.embed_watermark(audio_tensor, watermark_tensor)
    
    watermarked_audio = watermarked_audio_tensor.squeeze(0).cpu().numpy()
    
    # Calculate SNR
    snr = calculate_snr(audio_tensor.cpu(), watermarked_audio_tensor.cpu())
    print(f"✓ Watermark embedded")
    print(f"SNR: {snr:.2f} dB (higher is better, >20dB is imperceptible)")
    
    # Play watermarked audio
    print("\n🔊 Watermarked Audio:")
    ipd.display(ipd.Audio(watermarked_audio, rate=config.audio.sample_rate))
    
    # Compare visualizations
    compare_audio(audio, watermarked_audio, config.audio.sample_rate)

# Cell 8: Extract Watermark
if audio is not None:
    with torch.no_grad():
        extracted = model.extract_watermark(watermarked_audio_tensor)
    
    extracted_continuous = extracted.squeeze(0).cpu().numpy()
    extracted_binary = (extracted_continuous > 0.5).astype(int)
    
    accuracy = calculate_bit_accuracy(watermark.reshape(1, -1), extracted_continuous.reshape(1, -1))
    
    print("Extraction Results:")
    print(f"Original:  {watermark.astype(int)}")
    print(f"Extracted: {extracted_binary}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Correct bits: {np.sum(watermark.astype(int) == extracted_binary)}/{len(watermark)}")

# Cell 9: Robustness Testing - Cropping
if audio is not None:
    print("Testing robustness against cropping...")
    
    crop_ratios = [0.9, 0.7, 0.5, 0.3]
    results = []
    
    for ratio in crop_ratios:
        cropped = augment_crop(watermarked_audio_tensor, crop_ratio=ratio)
        
        with torch.no_grad():
            extracted = model.extract_watermark(cropped)
        
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        accuracy = np.mean(watermark.astype(int) == extracted_binary.flatten())
        results.append(accuracy)
        
        print(f"  Crop {int(ratio*100)}%: Accuracy = {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    # Plot results
    plt.figure(figsize=(10, 5))
    plt.plot([int(r*100) for r in crop_ratios], [r*100 for r in results], 'o-', linewidth=2, markersize=8)
    plt.axhline(y=100, color='g', linestyle='--', alpha=0.5, label='Perfect accuracy')
    plt.axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90% threshold')
    plt.xlabel('Percentage of Audio Retained (%)')
    plt.ylabel('Bit Accuracy (%)')
    plt.title('Watermark Robustness Against Cropping')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Cell 10: Robustness Testing - Noise
if audio is not None:
    print("Testing robustness against noise...")
    
    snr_levels = [30, 20, 10, 5]
    results = []
    
    for snr_db in snr_levels:
        noisy = augment_noise(watermarked_audio_tensor, snr_db=snr_db)
        
        with torch.no_grad():
            extracted = model.extract_watermark(noisy)
        
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        accuracy = np.mean(watermark.astype(int) == extracted_binary.flatten())
        results.append(accuracy)
        
        print(f"  SNR {snr_db}dB: Accuracy = {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    # Plot results
    plt.figure(figsize=(10, 5))
    plt.plot(snr_levels, [r*100 for r in results], 'o-', linewidth=2, markersize=8)
    plt.axhline(y=100, color='g', linestyle='--', alpha=0.5, label='Perfect accuracy')
    plt.axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90% threshold')
    plt.xlabel('Noise Level (SNR in dB)')
    plt.ylabel('Bit Accuracy (%)')
    plt.title('Watermark Robustness Against Additive Noise')
    plt.gca().invert_xaxis()  # Higher SNR = less noise
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Cell 11: Robustness Testing - MP3 Compression
if audio is not None:
    print("Testing robustness against MP3 compression...")
    
    bitrates = [128, 64, 32, 16]
    results = []
    
    for bitrate in bitrates:
        compressed = augment_compress(watermarked_audio_tensor, bitrate=bitrate)
        
        with torch.no_grad():
            extracted = model.extract_watermark(compressed)
        
        extracted_binary = (extracted.cpu().numpy() > 0.5).astype(int)
        accuracy = np.mean(watermark.astype(int) == extracted_binary.flatten())
        results.append(accuracy)
        
        print(f"  {bitrate} kbps: Accuracy = {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    # Plot results
    plt.figure(figsize=(10, 5))
    plt.plot(bitrates, [r*100 for r in results], 'o-', linewidth=2, markersize=8)
    plt.axhline(y=100, color='g', linestyle='--', alpha=0.5, label='Perfect accuracy')
    plt.axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90% threshold')
    plt.xlabel('MP3 Bitrate (kbps)')
    plt.ylabel('Bit Accuracy (%)')
    plt.title('Watermark Robustness Against MP3 Compression')
    plt.gca().invert_xaxis()  # Higher bitrate = better quality
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Cell 12: Save Results
if audio is not None:
    output_dir = Path('../outputs')
    output_dir.mkdir(exist_ok=True)
    
    # Save watermarked audio
    save_audio(output_dir / 'watermarked_demo.wav', watermarked_audio, config.audio.sample_rate)
    print(f"✓ Saved: {output_dir / 'watermarked_demo.wav'}")
    
    # Save metadata
    metadata = {
        'watermark': watermark.tolist(),
        'snr': float(snr),
        'bit_accuracy': float(accuracy),
    }
    
    import json
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Saved: {output_dir / 'metadata.json'}")

print("\n✓ Demo complete!")
