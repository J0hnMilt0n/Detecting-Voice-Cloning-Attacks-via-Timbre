"""
Model conversion and export utilities.

Provides functions to:
- Export model to ONNX format
- Export to TorchScript
- Quantize models for deployment
- Convert checkpoints between formats
"""

import torch
import torch.onnx
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from models import create_model
from omegaconf import OmegaConf


def export_to_onnx(checkpoint_path, config_path, output_path, opset_version=11):
    """
    Export model to ONNX format for deployment.
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        config_path: Path to config file
        output_path: Path to save ONNX model
        opset_version: ONNX opset version
    """
    print(f"Loading model from {checkpoint_path}...")
    
    # Load config and model
    config = OmegaConf.load(config_path)
    model = create_model(config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Prepare dummy inputs
    dummy_audio = torch.randn(1, config.audio.audio_length)
    dummy_watermark = torch.randn(1, config.model.watermark_length)
    
    print(f"Exporting to ONNX (opset {opset_version})...")
    
    # Export
    torch.onnx.export(
        model,
        (dummy_audio, dummy_watermark),
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['audio', 'watermark'],
        output_names=['watermarked_audio', 'watermark_extracted_clean'],
        dynamic_axes={
            'audio': {0: 'batch_size', 1: 'audio_length'},
            'watermark': {0: 'batch_size'},
            'watermarked_audio': {0: 'batch_size', 1: 'audio_length'},
            'watermark_extracted_clean': {0: 'batch_size'},
        }
    )
    
    print(f"✓ ONNX model saved to {output_path}")
    
    # Verify
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model verified")


def export_to_torchscript(checkpoint_path, config_path, output_path, optimize=True):
    """
    Export model to TorchScript for production deployment.
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        config_path: Path to config file
        output_path: Path to save TorchScript model
        optimize: Whether to optimize for inference
    """
    print(f"Loading model from {checkpoint_path}...")
    
    # Load config and model
    config = OmegaConf.load(config_path)
    model = create_model(config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Converting to TorchScript...")
    
    # Convert to TorchScript via tracing
    dummy_audio = torch.randn(1, config.audio.audio_length)
    dummy_watermark = torch.randn(1, config.model.watermark_length)
    
    with torch.no_grad():
        scripted_model = torch.jit.trace(model, (dummy_audio, dummy_watermark))
    
    if optimize:
        print("Optimizing for inference...")
        scripted_model = torch.jit.optimize_for_inference(scripted_model)
    
    # Save
    torch.jit.save(scripted_model, output_path)
    print(f"✓ TorchScript model saved to {output_path}")
    
    # Verify
    loaded = torch.jit.load(output_path)
    with torch.no_grad():
        output = loaded(dummy_audio, dummy_watermark)
    print("✓ TorchScript model verified")


def quantize_model(checkpoint_path, config_path, output_path, quantization_type='dynamic'):
    """
    Quantize model for faster inference and smaller size.
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        config_path: Path to config file
        output_path: Path to save quantized model
        quantization_type: 'dynamic' or 'static'
    """
    print(f"Loading model from {checkpoint_path}...")
    
    # Load config and model
    config = OmegaConf.load(config_path)
    model = create_model(config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Applying {quantization_type} quantization...")
    
    if quantization_type == 'dynamic':
        quantized_model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear, torch.nn.Conv1d}, dtype=torch.qint8
        )
    else:
        raise NotImplementedError(f"Quantization type '{quantization_type}' not implemented")
    
    # Save
    torch.save({
        'model_state_dict': quantized_model.state_dict(),
        'config': config,
        'quantization_type': quantization_type,
    }, output_path)
    
    print(f"✓ Quantized model saved to {output_path}")
    
    # Compare sizes
    import os
    original_size = os.path.getsize(checkpoint_path) / (1024 * 1024)
    quantized_size = os.path.getsize(output_path) / (1024 * 1024)
    reduction = (1 - quantized_size / original_size) * 100
    
    print(f"Original size: {original_size:.2f} MB")
    print(f"Quantized size: {quantized_size:.2f} MB")
    print(f"Size reduction: {reduction:.1f}%")


def convert_checkpoint_format(input_path, output_path, format_type='minimal'):
    """
    Convert checkpoint to different formats.
    
    Args:
        input_path: Input checkpoint path
        output_path: Output checkpoint path
        format_type: 'minimal' (model only) or 'full' (with optimizer, etc.)
    """
    print(f"Loading checkpoint from {input_path}...")
    checkpoint = torch.load(input_path, map_location='cpu')
    
    if format_type == 'minimal':
        # Save only model weights
        output = {
            'model_state_dict': checkpoint['model_state_dict'],
            'config': checkpoint.get('config', None),
        }
        print("Saving minimal checkpoint (model weights only)...")
    elif format_type == 'full':
        output = checkpoint
        print("Saving full checkpoint...")
    else:
        raise ValueError(f"Unknown format type: {format_type}")
    
    torch.save(output, output_path)
    
    # Compare sizes
    import os
    input_size = os.path.getsize(input_path) / (1024 * 1024)
    output_size = os.path.getsize(output_path) / (1024 * 1024)
    
    print(f"✓ Converted checkpoint saved to {output_path}")
    print(f"Input size: {input_size:.2f} MB")
    print(f"Output size: {output_size:.2f} MB")


def extract_embedding_model(checkpoint_path, config_path, output_path):
    """
    Extract just the embedding part of the model (for watermark embedding only).
    
    Args:
        checkpoint_path: Path to full model checkpoint
        config_path: Path to config file
        output_path: Path to save embedding-only model
    """
    print(f"Loading full model from {checkpoint_path}...")
    
    config = OmegaConf.load(config_path)
    model = create_model(config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Extract embedding components
    embedding_components = {
        'carrier_encoder': model.carrier_encoder.state_dict(),
        'watermark_encoder': model.watermark_encoder.state_dict(),
        'watermark_embedder': model.watermark_embedder.state_dict(),
        'stft_params': {
            'n_fft': model.n_fft,
            'hop_length': model.hop_length,
            'win_length': model.win_length,
        }
    }
    
    torch.save({
        'embedding_components': embedding_components,
        'config': config,
        'model_type': 'embedding_only',
    }, output_path)
    
    print(f"✓ Embedding-only model saved to {output_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Model conversion utilities')
    parser.add_argument('command', choices=['onnx', 'torchscript', 'quantize', 'convert', 'extract'],
                       help='Conversion command')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Input checkpoint path')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                       help='Config file path')
    parser.add_argument('--output', type=str, required=True,
                       help='Output file path')
    parser.add_argument('--format', type=str, default='minimal',
                       help='Format type for convert command')
    
    args = parser.parse_args()
    
    if args.command == 'onnx':
        export_to_onnx(args.checkpoint, args.config, args.output)
    elif args.command == 'torchscript':
        export_to_torchscript(args.checkpoint, args.config, args.output)
    elif args.command == 'quantize':
        quantize_model(args.checkpoint, args.config, args.output)
    elif args.command == 'convert':
        convert_checkpoint_format(args.checkpoint, args.output, args.format)
    elif args.command == 'extract':
        extract_embedding_model(args.checkpoint, args.config, args.output)


if __name__ == '__main__':
    main()
