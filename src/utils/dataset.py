"""
Dataset classes for loading and processing audio data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from pathlib import Path
import random
import numpy as np

from .audio_utils import load_audio, pad_or_trim_audio, normalize_audio


class AudioDataset(Dataset):
    """
    Dataset for loading audio files from a directory.
    Supports LibriSpeech and similar datasets.
    """
    def __init__(
        self,
        data_path,
        sample_rate=22050,
        audio_length=10.0,
        watermark_length=10,
        normalize=True,
    ):
        """
        Args:
            data_path: Path to dataset directory
            sample_rate: Target sample rate
            audio_length: Target audio length in seconds
            watermark_length: Length of watermark in bits
            normalize: Whether to normalize audio
        """
        self.data_path = Path(data_path)
        self.sample_rate = sample_rate
        self.audio_length = audio_length
        self.target_samples = int(sample_rate * audio_length)
        self.watermark_length = watermark_length
        self.normalize = normalize
        
        # Find all audio files
        self.audio_files = self._find_audio_files()
        print(f"Found {len(self.audio_files)} audio files in {data_path}")
    
    def _find_audio_files(self):
        """Find all audio files in the dataset directory."""
        audio_extensions = ['.wav', '.flac', '.mp3', '.ogg']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(list(self.data_path.rglob(f'*{ext}')))
        
        return sorted(audio_files)
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        """
        Load audio and generate random watermark.
        
        Returns:
            audio: (target_samples,) audio tensor
            watermark: (watermark_length,) binary watermark
        """
        # Load audio
        audio_path = self.audio_files[idx]
        audio, sr = load_audio(audio_path, self.sample_rate)
        
        # Pad or trim to target length
        audio = pad_or_trim_audio(audio, self.target_samples)
        
        # Normalize
        if self.normalize:
            audio = normalize_audio(audio)
        
        # Generate random watermark
        watermark = torch.randint(0, 2, (self.watermark_length,)).float()
        
        return audio, watermark


class FixedWatermarkDataset(Dataset):
    """
    Dataset with fixed watermark for testing.
    """
    def __init__(
        self,
        data_path,
        watermark,
        sample_rate=22050,
        audio_length=10.0,
        normalize=True,
    ):
        """
        Args:
            data_path: Path to dataset directory
            watermark: Fixed watermark tensor (watermark_length,)
            sample_rate: Target sample rate
            audio_length: Target audio length in seconds
            normalize: Whether to normalize audio
        """
        self.data_path = Path(data_path)
        self.watermark = watermark
        self.sample_rate = sample_rate
        self.audio_length = audio_length
        self.target_samples = int(sample_rate * audio_length)
        self.normalize = normalize
        
        # Find all audio files
        self.audio_files = self._find_audio_files()
        print(f"Found {len(self.audio_files)} audio files in {data_path}")
    
    def _find_audio_files(self):
        """Find all audio files in the dataset directory."""
        audio_extensions = ['.wav', '.flac', '.mp3', '.ogg']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(list(self.data_path.rglob(f'*{ext}')))
        
        return sorted(audio_files)
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        """
        Load audio with fixed watermark.
        
        Returns:
            audio: (target_samples,) audio tensor
            watermark: (watermark_length,) fixed watermark
        """
        # Load audio
        audio_path = self.audio_files[idx]
        audio, sr = load_audio(audio_path, self.sample_rate)
        
        # Pad or trim to target length
        audio = pad_or_trim_audio(audio, self.target_samples)
        
        # Normalize
        if self.normalize:
            audio = normalize_audio(audio)
        
        return audio, self.watermark


class InferenceDataset(Dataset):
    """
    Dataset for inference on a list of audio files.
    """
    def __init__(
        self,
        audio_files,
        sample_rate=22050,
        normalize=True,
    ):
        """
        Args:
            audio_files: List of paths to audio files
            sample_rate: Target sample rate
            normalize: Whether to normalize audio
        """
        self.audio_files = [Path(f) for f in audio_files]
        self.sample_rate = sample_rate
        self.normalize = normalize
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        """
        Load audio for inference.
        
        Returns:
            audio: (samples,) audio tensor
            filename: Original filename
        """
        # Load audio
        audio_path = self.audio_files[idx]
        audio, sr = load_audio(audio_path, self.sample_rate)
        
        # Normalize
        if self.normalize:
            audio = normalize_audio(audio)
        
        return audio, audio_path.name


def collate_fn_variable_length(batch):
    """
    Collate function for variable length audio.
    Pads to the maximum length in the batch.
    """
    audios, watermarks = zip(*batch)
    
    # Find maximum length
    max_length = max(audio.size(0) for audio in audios)
    
    # Pad audios
    padded_audios = []
    for audio in audios:
        if audio.size(0) < max_length:
            padding = max_length - audio.size(0)
            audio = torch.nn.functional.pad(audio, (0, padding))
        padded_audios.append(audio)
    
    audios = torch.stack(padded_audios)
    watermarks = torch.stack(watermarks)
    
    return audios, watermarks


def create_dataloader(
    data_path,
    batch_size=32,
    sample_rate=22050,
    audio_length=10.0,
    watermark_length=10,
    num_workers=4,
    shuffle=True,
    fixed_watermark=None,
):
    """
    Factory function to create a dataloader.
    
    Args:
        data_path: Path to dataset directory
        batch_size: Batch size
        sample_rate: Target sample rate
        audio_length: Target audio length in seconds
        watermark_length: Length of watermark in bits
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data
        fixed_watermark: Use fixed watermark if provided
    Returns:
        DataLoader
    """
    if fixed_watermark is not None:
        dataset = FixedWatermarkDataset(
            data_path=data_path,
            watermark=fixed_watermark,
            sample_rate=sample_rate,
            audio_length=audio_length,
        )
    else:
        dataset = AudioDataset(
            data_path=data_path,
            sample_rate=sample_rate,
            audio_length=audio_length,
            watermark_length=watermark_length,
        )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return dataloader


if __name__ == "__main__":
    # Test dataset
    print("Testing AudioDataset...")
    
    # You would need to provide a valid data path
    # data_path = "path/to/LibriSpeech/train-clean-100"
    # dataset = AudioDataset(data_path)
    # audio, watermark = dataset[0]
    # print(f"Audio shape: {audio.shape}")
    # print(f"Watermark shape: {watermark.shape}")
    
    print("Dataset classes defined successfully!")
