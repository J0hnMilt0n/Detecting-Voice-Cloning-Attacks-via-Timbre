"""
Core neural network building blocks for the watermarking framework.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGatedBlock(nn.Module):
    """
    Skip Gated Block: Combines Gated CNN with skip connection.
    Used as the fundamental unit in encoders, embedders, and extractors.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(SkipGatedBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm1 = nn.InstanceNorm2d(out_channels)
        self.activation1 = nn.LeakyReLU(0.2, inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)
        self.norm2 = nn.InstanceNorm2d(out_channels)
        
        # Skip connection
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation1(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        # Gated mechanism
        out = out * torch.sigmoid(out)
        
        # Add skip connection
        out = out + identity
        
        return out


class ReluBlock(nn.Module):
    """
    Basic building block with Conv2D + InstanceNorm + LeakyReLU.
    Used in discriminator and some auxiliary networks.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ReluBlock, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = nn.InstanceNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.activation(out)
        return out


class CarrierEncoder(nn.Module):
    """
    Encodes the carrier spectrogram into feature representations.
    Uses multiple SkipGatedBlocks to maintain dimensions while extracting features.
    """
    def __init__(self, in_channels=1, hidden_channels=64, num_layers=6):
        super(CarrierEncoder, self).__init__()
        
        layers = []
        current_channels = in_channels
        
        for i in range(num_layers):
            out_channels = hidden_channels if i > 0 else hidden_channels
            layers.append(SkipGatedBlock(current_channels, out_channels))
            current_channels = out_channels
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, T, H) - Input spectrogram
        Returns:
            (B, hidden_channels, T, H) - Encoded features
        """
        return self.encoder(x)


class WatermarkEncoder(nn.Module):
    """
    Encodes the watermark bits into a feature vector.
    Uses fully connected layer with LeakyReLU activation.
    """
    def __init__(self, watermark_length=10, hidden_dim=513):
        super(WatermarkEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(watermark_length, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def forward(self, watermark):
        """
        Args:
            watermark: (B, watermark_length) - Binary watermark
        Returns:
            (B, hidden_dim) - Encoded watermark features
        """
        return self.encoder(watermark)


class WatermarkEmbedder(nn.Module):
    """
    Embeds the watermark into the carrier spectrogram.
    Takes concatenated carrier features, original spectrogram, and repeated watermark.
    """
    def __init__(self, in_channels=66, hidden_channels=64, num_layers=4):
        super(WatermarkEmbedder, self).__init__()
        
        layers = []
        current_channels = in_channels
        
        for i in range(num_layers):
            out_channels = hidden_channels if i < num_layers - 1 else 1
            if i < num_layers - 1:
                layers.append(SkipGatedBlock(current_channels, out_channels))
            else:
                # Last layer: output single channel
                layers.append(nn.Conv2d(current_channels, out_channels, 3, 1, 1))
            current_channels = out_channels
        
        self.embedder = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (B, in_channels, T, H) - Concatenated features
        Returns:
            (B, 1, T, H) - Watermarked spectrogram
        """
        return self.embedder(x)


class WatermarkExtractor(nn.Module):
    """
    Extracts watermark features from a spectrogram.
    Uses multiple SkipGatedBlocks to extract watermark information.
    """
    def __init__(self, in_channels=1, hidden_channels=64, num_layers=6):
        super(WatermarkExtractor, self).__init__()
        
        layers = []
        current_channels = in_channels
        
        for i in range(num_layers):
            out_channels = hidden_channels if i < num_layers - 1 else 1
            if i < num_layers - 1:
                layers.append(SkipGatedBlock(current_channels, out_channels))
            else:
                # Last layer: output single channel for watermark
                layers.append(nn.Conv2d(current_channels, out_channels, 3, 1, 1))
            current_channels = out_channels
        
        self.extractor = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, T, H) - Input spectrogram (potentially watermarked)
        Returns:
            (B, 1, T, H) - Extracted watermark features
        """
        return self.extractor(x)


class WatermarkDecoder(nn.Module):
    """
    Decodes the extracted watermark features into watermark bits.
    Uses a simple linear layer after averaging over time dimension.
    """
    def __init__(self, input_dim=513, output_dim=1):
        super(WatermarkDecoder, self).__init__()
        
        self.decoder = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, T, H) - Extracted watermark features
        Returns:
            (B, watermark_length) - Decoded watermark bits
        """
        # Average over time dimension
        x = x.mean(dim=2)  # (B, 1, H)
        x = x.squeeze(1)   # (B, H)
        
        # Decode to watermark bits
        out = self.decoder(x)  # (B, output_dim)
        
        return out


class Discriminator(nn.Module):
    """
    Discriminator to distinguish between watermarked and clean audio.
    Used for adversarial training to improve fidelity.
    """
    def __init__(self, in_channels=1, hidden_channels=[16, 32, 64], output_dim=1):
        super(Discriminator, self).__init__()
        
        layers = []
        current_channels = in_channels
        
        for hidden_ch in hidden_channels:
            layers.append(ReluBlock(current_channels, hidden_ch))
            current_channels = hidden_ch
        
        self.features = nn.Sequential(*layers)
        
        # Global average pooling + linear layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(current_channels, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, 1, T, H) - Input spectrogram
        Returns:
            (B, 1) - Discrimination score
        """
        features = self.features(x)  # (B, C, T, H)
        pooled = self.avgpool(features)  # (B, C, 1, 1)
        pooled = pooled.view(pooled.size(0), -1)  # (B, C)
        out = self.fc(pooled)  # (B, 1)
        
        return out


if __name__ == "__main__":
    # Test the modules
    batch_size = 4
    time_steps = 128
    freq_bins = 513
    watermark_length = 10
    
    # Test CarrierEncoder
    carrier_encoder = CarrierEncoder()
    x = torch.randn(batch_size, 1, time_steps, freq_bins)
    carrier_features = carrier_encoder(x)
    print(f"Carrier features shape: {carrier_features.shape}")
    
    # Test WatermarkEncoder
    watermark_encoder = WatermarkEncoder(watermark_length)
    watermark = torch.randint(0, 2, (batch_size, watermark_length)).float()
    watermark_features = watermark_encoder(watermark)
    print(f"Watermark features shape: {watermark_features.shape}")
    
    # Test WatermarkEmbedder
    embedder = WatermarkEmbedder()
    # Concatenate features (carrier + original + repeated watermark)
    watermark_features_repeated = watermark_features.unsqueeze(2).unsqueeze(3).repeat(1, 1, time_steps, freq_bins)
    combined = torch.cat([carrier_features, x, watermark_features_repeated[:, :1, :, :]], dim=1)
    print(f"Combined shape: {combined.shape}")
    watermarked = embedder(combined)
    print(f"Watermarked spectrogram shape: {watermarked.shape}")
    
    # Test WatermarkExtractor
    extractor = WatermarkExtractor()
    extracted_features = extractor(watermarked)
    print(f"Extracted features shape: {extracted_features.shape}")
    
    # Test WatermarkDecoder
    decoder = WatermarkDecoder(freq_bins, watermark_length)
    decoded_watermark = decoder(extracted_features)
    print(f"Decoded watermark shape: {decoded_watermark.shape}")
    
    # Test Discriminator
    discriminator = Discriminator()
    disc_out = discriminator(x)
    print(f"Discriminator output shape: {disc_out.shape}")
