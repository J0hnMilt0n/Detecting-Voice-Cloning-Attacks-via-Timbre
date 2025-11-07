"""
Timbre Watermarking Package Initialization
"""

from .models import (
    TimbreWatermarkingModel,
    Discriminator,
    create_model,
    create_discriminator,
)

from .utils import (
    load_audio,
    save_audio,
    normalize_audio,
    pad_or_trim_audio,
    split_audio,
    AudioDataset,
    FixedWatermarkDataset,
    InferenceDataset,
    create_dataloader,
    MetricsCalculator,
    calculate_snr,
    calculate_pesq,
    calculate_secs,
    calculate_bit_accuracy,
)

__version__ = '0.1.0'

__all__ = [
    # Models
    'TimbreWatermarkingModel',
    'Discriminator',
    'create_model',
    'create_discriminator',
    
    # Audio utilities
    'load_audio',
    'save_audio',
    'normalize_audio',
    'pad_or_trim_audio',
    'split_audio',
    
    # Dataset utilities
    'AudioDataset',
    'FixedWatermarkDataset',
    'InferenceDataset',
    'create_dataloader',
    
    # Metrics
    'MetricsCalculator',
    'calculate_snr',
    'calculate_pesq',
    'calculate_secs',
    'calculate_bit_accuracy',
]
