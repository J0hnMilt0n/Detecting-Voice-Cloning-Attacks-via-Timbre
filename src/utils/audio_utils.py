"""
Audio processing utilities for loading, preprocessing, and saving audio files.
"""

import torch
import torchaudio
import numpy as np
from pathlib import Path


def load_audio(audio_path, sample_rate=22050, mono=True):
    """
    Load audio file and resample if necessary.
    
    Args:
        audio_path: Path to audio file
        sample_rate: Target sample rate
        mono: Convert to mono if True
    Returns:
        audio: (channels, samples) or (samples,) if mono
        sr: Sample rate
    """
    audio, sr = torchaudio.load(audio_path)
    
    # Resample if necessary
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        audio = resampler(audio)
        sr = sample_rate
    
    # Convert to mono if necessary
    if mono and audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    
    return audio.squeeze(0) if mono else audio, sr


def save_audio(audio, save_path, sample_rate=22050):
    """
    Save audio to file.
    
    Args:
        audio: Audio tensor (samples,) or (channels, samples)
        save_path: Path to save audio
        sample_rate: Sample rate
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    
    torchaudio.save(save_path, audio.cpu(), sample_rate)


def normalize_audio(audio, target_level=-25):
    """
    Normalize audio to target dB level.
    
    Args:
        audio: Audio tensor
        target_level: Target dB level
    Returns:
        Normalized audio
    """
    # Calculate RMS
    rms = torch.sqrt(torch.mean(audio ** 2))
    
    # Convert target level from dB to linear
    target_rms = 10 ** (target_level / 20)
    
    # Scale audio
    if rms > 0:
        audio = audio * (target_rms / rms)
    
    return audio


def pad_or_trim_audio(audio, target_length):
    """
    Pad or trim audio to target length.
    
    Args:
        audio: Audio tensor (samples,)
        target_length: Target length in samples
    Returns:
        Audio of target length
    """
    current_length = audio.size(-1)
    
    if current_length < target_length:
        # Pad with zeros
        padding = target_length - current_length
        audio = torch.nn.functional.pad(audio, (0, padding), mode='constant', value=0)
    elif current_length > target_length:
        # Trim
        audio = audio[:target_length]
    
    return audio


def split_audio(audio, segment_length, hop_length=None):
    """
    Split audio into segments.
    
    Args:
        audio: Audio tensor (samples,)
        segment_length: Length of each segment in samples
        hop_length: Hop length between segments (default: segment_length)
    Returns:
        List of audio segments
    """
    if hop_length is None:
        hop_length = segment_length
    
    segments = []
    total_length = audio.size(-1)
    
    for start in range(0, total_length - segment_length + 1, hop_length):
        end = start + segment_length
        segments.append(audio[start:end])
    
    return segments


def apply_random_crop(audio, crop_ratio_range=(0.1, 0.9)):
    """
    Randomly crop audio (for augmentation).
    
    Args:
        audio: Audio tensor
        crop_ratio_range: (min, max) ratio to keep
    Returns:
        Cropped audio
    """
    crop_ratio = np.random.uniform(*crop_ratio_range)
    target_length = int(audio.size(-1) * crop_ratio)
    
    if target_length <= 0:
        return audio
    
    max_start = audio.size(-1) - target_length
    start = np.random.randint(0, max_start + 1) if max_start > 0 else 0
    
    return audio[start:start + target_length]


def apply_compression(audio, sample_rate=22050, bitrate='64k'):
    """
    Apply MP3 compression to audio (requires ffmpeg).
    
    Args:
        audio: Audio tensor
        sample_rate: Sample rate
        bitrate: MP3 bitrate (e.g., '64k', '128k')
    Returns:
        Compressed audio
    """
    import io
    import subprocess
    import tempfile
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_in:
        save_audio(audio, tmp_in.name, sample_rate)
        tmp_in_path = tmp_in.name
    
    with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp_mp3:
        tmp_mp3_path = tmp_mp3.name
    
    # Compress with ffmpeg
    try:
        subprocess.run([
            'ffmpeg', '-y', '-i', tmp_in_path,
            '-b:a', bitrate, tmp_mp3_path
        ], check=True, capture_output=True)
        
        # Load compressed audio
        compressed_audio, _ = load_audio(tmp_mp3_path, sample_rate)
        
        # Clean up
        Path(tmp_in_path).unlink()
        Path(tmp_mp3_path).unlink()
        
        return compressed_audio
    except Exception as e:
        print(f"Warning: Compression failed: {e}")
        return audio


def apply_gaussian_noise(audio, snr_db=30):
    """
    Add Gaussian noise to audio.
    
    Args:
        audio: Audio tensor
        snr_db: Signal-to-noise ratio in dB
    Returns:
        Noisy audio
    """
    # Calculate signal power
    signal_power = torch.mean(audio ** 2)
    
    # Calculate noise power
    noise_power = signal_power / (10 ** (snr_db / 10))
    
    # Generate and add noise
    noise = torch.randn_like(audio) * torch.sqrt(noise_power)
    
    return audio + noise


def apply_resampling(audio, original_sr=22050, target_sr=16000):
    """
    Resample audio (simulates resampling attack).
    
    Args:
        audio: Audio tensor
        original_sr: Original sample rate
        target_sr: Target sample rate for resampling
    Returns:
        Resampled audio (back to original_sr)
    """
    # Downsample
    resampler_down = torchaudio.transforms.Resample(original_sr, target_sr)
    audio_down = resampler_down(audio)
    
    # Upsample back
    resampler_up = torchaudio.transforms.Resample(target_sr, original_sr)
    audio_up = resampler_up(audio_down)
    
    return audio_up


if __name__ == "__main__":
    # Test audio processing utilities
    print("Testing audio processing utilities...")
    
    # Create dummy audio
    sample_rate = 22050
    duration = 2  # seconds
    audio = torch.randn(sample_rate * duration)
    
    print(f"Original audio shape: {audio.shape}")
    
    # Test normalization
    normalized = normalize_audio(audio)
    print(f"Normalized audio RMS: {torch.sqrt(torch.mean(normalized ** 2)):.4f}")
    
    # Test padding/trimming
    padded = pad_or_trim_audio(audio, sample_rate * 3)
    print(f"Padded audio shape: {padded.shape}")
    
    trimmed = pad_or_trim_audio(audio, sample_rate * 1)
    print(f"Trimmed audio shape: {trimmed.shape}")
    
    # Test splitting
    segments = split_audio(audio, sample_rate // 2, hop_length=sample_rate // 4)
    print(f"Number of segments: {len(segments)}")
    
    # Test cropping
    cropped = apply_random_crop(audio, (0.5, 0.8))
    print(f"Cropped audio shape: {cropped.shape}")
    
    # Test noise
    noisy = apply_gaussian_noise(audio, snr_db=20)
    print(f"Noisy audio shape: {noisy.shape}")
    
    # Test resampling
    resampled = apply_resampling(audio, 22050, 16000)
    print(f"Resampled audio shape: {resampled.shape}")
