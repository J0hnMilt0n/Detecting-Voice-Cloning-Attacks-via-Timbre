"""Model package initialization."""

from .modules import (
    CarrierEncoder,
    WatermarkEncoder,
    WatermarkEmbedder,
    WatermarkExtractor,
    WatermarkDecoder,
    Discriminator,
    SkipGatedBlock,
    ReluBlock,
)

from .distortion import DistortionLayer, SimpleDistortionLayer

from .watermarking_model import (
    TimbreWatermarkingModel,
    create_model,
    create_discriminator,
)

__all__ = [
    'CarrierEncoder',
    'WatermarkEncoder',
    'WatermarkEmbedder',
    'WatermarkExtractor',
    'WatermarkDecoder',
    'Discriminator',
    'SkipGatedBlock',
    'ReluBlock',
    'DistortionLayer',
    'SimpleDistortionLayer',
    'TimbreWatermarkingModel',
    'create_model',
    'create_discriminator',
]
