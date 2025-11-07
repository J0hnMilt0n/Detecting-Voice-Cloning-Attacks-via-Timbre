"""
Complete Timbre Watermarking Model.
Integrates all components: encoders, embedders, extractors, decoders, and distortion layer.
"""

import torch
import torch.nn as nn
import torchaudio.transforms as T

from .modules import (
    CarrierEncoder,
    WatermarkEncoder,
    WatermarkEmbedder,
    WatermarkExtractor,
    WatermarkDecoder,
    Discriminator,
)
from .distortion import DistortionLayer


class TimbreWatermarkingModel(nn.Module):
    """
    End-to-end Timbre Watermarking Model.
    
    This model embeds watermarks into speech audio in the frequency domain
    and can extract them even after voice cloning attacks.
    """
    def __init__(self, config):
        super(TimbreWatermarkingModel, self).__init__()
        
        self.config = config
        self.watermark_length = config.model.watermark_length
        
        # STFT parameters
        self.n_fft = config.model.stft.filter_length
        self.hop_length = config.model.stft.hop_length
        self.win_length = config.model.stft.win_length
        
        # STFT transforms
        self.stft = T.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            power=None,  # Return complex spectrogram
            return_complex=True,
        )
        
        self.istft = T.InverseSpectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
        )
        
        # Encoder and Embedder modules
        self.carrier_encoder = CarrierEncoder(
            in_channels=config.model.carrier_encoder.in_channels,
            hidden_channels=config.model.carrier_encoder.hidden_channels,
            num_layers=config.model.carrier_encoder.num_layers,
        )
        
        self.watermark_encoder = WatermarkEncoder(
            watermark_length=config.model.watermark_encoder.input_dim,
            hidden_dim=config.model.watermark_encoder.hidden_dim,
        )
        
        self.watermark_embedder = WatermarkEmbedder(
            in_channels=config.model.watermark_embedder.in_channels,
            hidden_channels=config.model.watermark_embedder.hidden_channels,
            num_layers=config.model.watermark_embedder.num_layers,
        )
        
        # Extractor and Decoder modules
        self.watermark_extractor = WatermarkExtractor(
            in_channels=config.model.watermark_extractor.in_channels,
            hidden_channels=config.model.watermark_extractor.hidden_channels,
            num_layers=config.model.watermark_extractor.num_layers,
        )
        
        freq_bins = self.n_fft // 2 + 1
        self.watermark_decoder = WatermarkDecoder(
            input_dim=freq_bins,
            output_dim=self.watermark_length,
        )
        
        # Distortion layer (only used during training)
        self.distortion_layer = DistortionLayer(
            sample_rate=config.audio.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=config.distortion.n_mels,
            fmin=config.distortion.fmin,
            fmax=config.distortion.fmax,
            n_iter=config.distortion.griffin_lim_iters,
            enabled=config.distortion.enabled,
        )
    
    def embed_watermark(self, audio, watermark):
        """
        Embed watermark into audio.
        
        Args:
            audio: (B, L) - Input audio waveform
            watermark: (B, watermark_length) - Binary watermark
        Returns:
            watermarked_audio: (B, L) - Watermarked audio waveform
            components: dict - Intermediate components for loss calculation
        """
        # 1. STFT
        spec_complex = self.stft(audio)  # (B, freq, time)
        magnitude = torch.abs(spec_complex)  # (B, freq, time)
        phase = torch.angle(spec_complex)  # (B, freq, time)
        
        # Add channel dimension
        magnitude = magnitude.unsqueeze(1)  # (B, 1, freq, time)
        
        # Transpose to (B, 1, time, freq) for easier processing
        magnitude = magnitude.transpose(2, 3)  # (B, 1, time, freq)
        
        # 2. Encode carrier
        carrier_features = self.carrier_encoder(magnitude)  # (B, C, time, freq)
        
        # 3. Encode watermark
        watermark_features = self.watermark_encoder(watermark)  # (B, hidden_dim)
        
        # 4. Repeat watermark along time axis
        time_steps = magnitude.size(2)
        watermark_features = watermark_features.unsqueeze(2).unsqueeze(3)  # (B, hidden_dim, 1, 1)
        watermark_features_repeated = watermark_features.repeat(1, 1, time_steps, magnitude.size(3))
        
        # Take only first channel for concatenation
        watermark_features_repeated = watermark_features_repeated[:, :1, :, :]  # (B, 1, time, freq)
        
        # 5. Concatenate (carrier features + original magnitude + repeated watermark)
        combined = torch.cat([carrier_features, magnitude, watermark_features_repeated], dim=1)
        
        # 6. Embed watermark
        watermarked_magnitude = self.watermark_embedder(combined)  # (B, 1, time, freq)
        
        # 7. Transpose back and remove channel dimension
        watermarked_magnitude = watermarked_magnitude.transpose(2, 3)  # (B, 1, freq, time)
        watermarked_magnitude = watermarked_magnitude.squeeze(1)  # (B, freq, time)
        
        # 8. Reconstruct with original phase (ISTFT distortion)
        watermarked_spec_complex = watermarked_magnitude * torch.exp(1j * phase)
        watermarked_audio = self.istft(watermarked_spec_complex, length=audio.size(-1))
        
        components = {
            'original_magnitude': magnitude,
            'watermarked_magnitude': watermarked_magnitude,
            'carrier_features': carrier_features,
            'watermark_features': watermark_features,
        }
        
        return watermarked_audio, components
    
    def extract_watermark(self, audio):
        """
        Extract watermark from audio.
        
        Args:
            audio: (B, L) - Input audio waveform
        Returns:
            watermark: (B, watermark_length) - Extracted watermark
        """
        # 1. STFT
        spec_complex = self.stft(audio)
        magnitude = torch.abs(spec_complex)
        
        # Add channel dimension and transpose
        magnitude = magnitude.unsqueeze(1)  # (B, 1, freq, time)
        magnitude = magnitude.transpose(2, 3)  # (B, 1, time, freq)
        
        # 2. Extract watermark features
        watermark_features = self.watermark_extractor(magnitude)  # (B, 1, time, freq)
        
        # 3. Decode watermark (averaged over time)
        watermark = self.watermark_decoder(watermark_features)  # (B, watermark_length)
        
        return watermark
    
    def forward(self, audio, watermark, use_distortion=True):
        """
        Forward pass for training.
        
        Args:
            audio: (B, L) - Input audio waveform
            watermark: (B, watermark_length) - Binary watermark
            use_distortion: bool - Whether to apply distortion layer
        Returns:
            outputs: dict containing watermarked audio and extracted watermarks
        """
        # Embed watermark
        watermarked_audio, components = self.embed_watermark(audio, watermark)
        
        # Extract from clean watermarked audio (without distortion)
        watermark_extracted_clean = self.extract_watermark(watermarked_audio)
        
        # Apply distortion layer if enabled
        if use_distortion and self.training:
            distorted_audio = self.distortion_layer(watermarked_audio)
            watermark_extracted_distorted = self.extract_watermark(distorted_audio)
        else:
            distorted_audio = watermarked_audio
            watermark_extracted_distorted = watermark_extracted_clean
        
        outputs = {
            'watermarked_audio': watermarked_audio,
            'distorted_audio': distorted_audio,
            'watermark_extracted_clean': watermark_extracted_clean,
            'watermark_extracted_distorted': watermark_extracted_distorted,
            'components': components,
        }
        
        return outputs


def create_model(config):
    """Factory function to create the watermarking model."""
    return TimbreWatermarkingModel(config)


def create_discriminator(config):
    """Factory function to create the discriminator."""
    return Discriminator(
        in_channels=config.model.discriminator.in_channels,
        hidden_channels=config.model.discriminator.hidden_channels,
        output_dim=config.model.discriminator.output_dim,
    )


if __name__ == "__main__":
    from omegaconf import OmegaConf
    
    # Load config
    config = OmegaConf.load("configs/default_config.yaml")
    
    # Create model
    model = create_model(config)
    discriminator = create_discriminator(config)
    
    # Test forward pass
    batch_size = 2
    audio_length = 22050 * 2  # 2 seconds
    watermark_length = config.model.watermark_length
    
    audio = torch.randn(batch_size, audio_length)
    watermark = torch.randint(0, 2, (batch_size, watermark_length)).float()
    
    print("Testing TimbreWatermarkingModel...")
    outputs = model(audio, watermark, use_distortion=True)
    
    print(f"Watermarked audio shape: {outputs['watermarked_audio'].shape}")
    print(f"Distorted audio shape: {outputs['distorted_audio'].shape}")
    print(f"Extracted watermark (clean) shape: {outputs['watermark_extracted_clean'].shape}")
    print(f"Extracted watermark (distorted) shape: {outputs['watermark_extracted_distorted'].shape}")
    
    print("\nTesting Discriminator...")
    # Convert audio to spectrogram for discriminator
    stft = model.stft
    spec = torch.abs(stft(audio)).unsqueeze(1).transpose(2, 3)
    disc_out = discriminator(spec)
    print(f"Discriminator output shape: {disc_out.shape}")
