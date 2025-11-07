"""
Script for comprehensive evaluation of watermarking model.
"""

import torch
import argparse
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np
from tqdm import tqdm
import json
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import load_audio, normalize_audio, MetricsCalculator


def evaluate_model(
    model,
    audio_paths,
    watermark,
    device,
    sample_rate=22050,
    include_pesq=True,
    include_secs=True,
):
    """Evaluate model on a set of audio files."""
    metrics_calc = MetricsCalculator(sample_rate, include_pesq=include_pesq, include_secs=include_secs)
    
    watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(device)
    
    for audio_path in tqdm(audio_paths, desc='Evaluating'):
        try:
            # Load audio
            audio = load_audio(audio_path, sample_rate=sample_rate)
            audio = normalize_audio(audio)
            audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
            
            # Embed and extract watermark
            with torch.no_grad():
                watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)
                extracted_watermark = model.extract_watermark(watermarked_audio)
            
            # Update metrics
            metrics_calc.update(
                audio_tensor.cpu(),
                watermarked_audio.cpu(),
                watermark_tensor.cpu(),
                extracted_watermark.cpu(),
            )
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
    
    # Get mean metrics
    metrics = metrics_calc.get_mean_metrics()
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate watermarking model')
    parser.add_argument('--input', type=str, required=True,
                        help='Input audio directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to config file')
    parser.add_argument('--watermark', type=str, default=None,
                        help='Watermark as comma-separated binary string. If not provided, random watermark is generated.')
    parser.add_argument('--output_json', type=str, default='evaluation_results.json',
                        help='Path to save results as JSON')
    parser.add_argument('--sample_rate', type=int, default=22050,
                        help='Audio sample rate')
    parser.add_argument('--no_pesq', action='store_true',
                        help='Skip PESQ calculation (faster but less complete)')
    parser.add_argument('--no_secs', action='store_true',
                        help='Skip SECS calculation (faster but less complete)')
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = create_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded from {args.checkpoint}")
    
    # Generate or parse watermark
    if args.watermark:
        watermark = np.array([float(x) for x in args.watermark.split(',')], dtype=np.float32)
    else:
        watermark = np.random.randint(0, 2, size=config.model.watermark_length).astype(np.float32)
    print(f"Using watermark: {watermark}")
    
    # Get audio files
    input_path = Path(args.input)
    audio_files = list(input_path.glob('**/*.wav')) + list(input_path.glob('**/*.flac'))
    print(f"Found {len(audio_files)} audio files")
    
    # Evaluate model
    metrics = evaluate_model(
        model,
        audio_files,
        watermark,
        device,
        args.sample_rate,
        include_pesq=not args.no_pesq,
        include_secs=not args.no_secs,
    )
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    print(f"SNR: {metrics['snr']:.2f} dB")
    print(f"Bit Accuracy: {metrics['acc']:.4f} ({metrics['acc']*100:.2f}%)")
    
    if 'pesq' in metrics:
        print(f"PESQ: {metrics['pesq']:.3f}")
    
    if 'secs' in metrics:
        print(f"SECS: {metrics['secs']:.4f}")
    
    print("="*50)
    
    # Save results
    results = {
        'checkpoint': str(args.checkpoint),
        'num_files': len(audio_files),
        'watermark': watermark.tolist(),
        'metrics': {k: float(v) for k, v in metrics.items()},
    }
    
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    print("Done!")


if __name__ == '__main__':
    main()
