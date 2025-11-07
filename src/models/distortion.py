"""
Distortion layer that models the voice cloning process.
Includes normalization, mel-transform, and Griffin-Lim reconstruction.
"""

import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T


class DistortionLayer(nn.Module):
    """
    Distortion layer that simulates the voice cloning process.
    This layer is only used during training to make the watermark robust.
    
    Pipeline:
    1. Normalization: Normalize amplitude
    2. Mel-transform: Convert to mel-spectrogram
    3. Griffin-Lim: Reconstruct waveform (lossy, discards phase)
    """
    def __init__(
        self,
        sample_rate=22050,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        fmin=0,
        fmax=8000,
        n_iter=32,
        enabled=True,
    ):
        super(DistortionLayer, self).__init__()
        
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.n_iter = n_iter
        self.enabled = enabled
        
        # Mel-spectrogram transform
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            f_min=fmin,
            f_max=fmax,
            power=1.0,  # Use magnitude spectrogram
        )
        
        # Griffin-Lim for reconstruction
        self.griffin_lim = T.GriffinLim(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_iter=n_iter,
            power=1.0,
        )
        
        # Inverse mel-scale (approximation using pseudo-inverse)
        self.inverse_mel = T.InverseMelScale(
            n_stft=n_fft // 2 + 1,
            n_mels=n_mels,
            sample_rate=sample_rate,
            f_min=fmin,
            f_max=fmax,
        )
    
    def normalize_audio(self, audio):
        """
        Normalize audio by dividing by maximum absolute value.
        
        Args:
            audio: (B, L) - Audio waveform
        Returns:
            (B, L) - Normalized audio
        """
        max_val = torch.max(torch.abs(audio), dim=-1, keepdim=True)[0]
        max_val = torch.clamp(max_val, min=1e-8)  # Avoid division by zero
        return audio / max_val
    
    def forward(self, audio):
        """
        Apply distortion layer to audio.
        
        Args:
            audio: (B, L) - Input audio waveform
        Returns:
            (B, L') - Distorted audio waveform (length may differ slightly)
        """
        if not self.enabled:
            return audio
        
        # 1. Normalization distortion
        audio_normalized = self.normalize_audio(audio)
        
        # 2. Mel-transform distortion
        mel_spec = self.mel_transform(audio_normalized)  # (B, n_mels, T)
        
        # 3. Inverse mel-transform (approximate)
        linear_spec = self.inverse_mel(mel_spec)  # (B, n_fft//2+1, T)
        
        # 4. Griffin-Lim reconstruction (phase is lost)
        audio_reconstructed = self.griffin_lim(linear_spec)  # (B, L')
        
        # Match length if needed
        original_length = audio.size(-1)
        reconstructed_length = audio_reconstructed.size(-1)
        
        if reconstructed_length > original_length:
            audio_reconstructed = audio_reconstructed[..., :original_length]
        elif reconstructed_length < original_length:
            padding = original_length - reconstructed_length
            audio_reconstructed = torch.nn.functional.pad(
                audio_reconstructed, (0, padding), mode='constant', value=0
            )
        
        return audio_reconstructed


class SimpleDistortionLayer(nn.Module):
    """
    Simplified distortion layer for faster training.
    Only applies normalization and adds small noise.
    """
    def __init__(self, enabled=True, noise_level=0.01):
        super(SimpleDistortionLayer, self).__init__()
        self.enabled = enabled
        self.noise_level = noise_level
    
    def normalize_audio(self, audio):
        """Normalize audio by maximum absolute value."""
        max_val = torch.max(torch.abs(audio), dim=-1, keepdim=True)[0]
        max_val = torch.clamp(max_val, min=1e-8)
        return audio / max_val
    
    def forward(self, audio):
        """
        Apply simple distortion.
        
        Args:
            audio: (B, L) - Input audio waveform
        Returns:
            (B, L) - Distorted audio waveform
        """
        if not self.enabled:
            return audio
        
        # Normalize
        audio = self.normalize_audio(audio)
        
        # Add small noise
        if self.training and self.noise_level > 0:
            noise = torch.randn_like(audio) * self.noise_level
            audio = audio + noise
        
        return audio


if __name__ == "__main__":
    # Test DistortionLayer
    batch_size = 4
    audio_length = 22050 * 2  # 2 seconds
    
    print("Testing DistortionLayer...")
    distortion = DistortionLayer(enabled=True)
    audio = torch.randn(batch_size, audio_length)
    
    distorted_audio = distortion(audio)
    print(f"Input shape: {audio.shape}")
    print(f"Output shape: {distorted_audio.shape}")
    print(f"Input range: [{audio.min():.3f}, {audio.max():.3f}]")
    print(f"Output range: [{distorted_audio.min():.3f}, {distorted_audio.max():.3f}]")
    
    print("\nTesting SimpleDistortionLayer...")
    simple_distortion = SimpleDistortionLayer(enabled=True)
    simple_distorted = simple_distortion(audio)
    print(f"Simple distorted shape: {simple_distorted.shape}")
    print(f"Simple distorted range: [{simple_distorted.min():.3f}, {simple_distorted.max():.3f}]")
