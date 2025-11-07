"""Utils package initialization."""

from .audio_utils import (
    load_audio,
    save_audio,
    normalize_audio,
    pad_or_trim_audio,
    split_audio,
    apply_random_crop,
    apply_compression,
    apply_gaussian_noise,
    apply_resampling,
)

from .metrics import (
    calculate_snr,
    calculate_pesq,
    calculate_secs,
    calculate_bit_accuracy,
    calculate_ber,
    MetricsCalculator,
)

from .dataset import (
    AudioDataset,
    FixedWatermarkDataset,
    InferenceDataset,
    collate_fn_variable_length,
    create_dataloader,
)

__all__ = [
    # Audio utils
    'load_audio',
    'save_audio',
    'normalize_audio',
    'pad_or_trim_audio',
    'split_audio',
    'apply_random_crop',
    'apply_compression',
    'apply_gaussian_noise',
    'apply_resampling',
    # Metrics
    'calculate_snr',
    'calculate_pesq',
    'calculate_secs',
    'calculate_bit_accuracy',
    'calculate_ber',
    'MetricsCalculator',
    # Dataset
    'AudioDataset',
    'FixedWatermarkDataset',
    'InferenceDataset',
    'collate_fn_variable_length',
    'create_dataloader',
]
