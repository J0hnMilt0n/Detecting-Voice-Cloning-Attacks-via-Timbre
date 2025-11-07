"""
Example: Comprehensive evaluation with detailed metrics.

This script demonstrates how to perform a complete evaluation of the
watermarking model, including all quality and robustness metrics.
"""

import torch
import numpy as np
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import (
    load_audio, 
    normalize_audio, 
    MetricsCalculator,
    calculate_snr,
    calculate_pesq,
    calculate_secs,
    calculate_bit_accuracy,
)
from omegaconf import OmegaConf


def evaluate_single_file(model, audio_path, watermark, device, sample_rate=22050):
    """Evaluate model on a single audio file with detailed metrics."""
    # Load audio
    audio = load_audio(audio_path, sample_rate=sample_rate)
    audio = normalize_audio(audio)
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    
    watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Embed watermark
    with torch.no_grad():
        watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)
        extracted_watermark = model.extract_watermark(watermarked_audio)
    
    # Calculate metrics
    metrics = {
        'snr': calculate_snr(audio_tensor.cpu(), watermarked_audio.cpu()),
        'bit_accuracy': calculate_bit_accuracy(
            watermark_tensor.cpu().numpy(),
            extracted_watermark.cpu().numpy()
        ),
    }
    
    # Try to calculate PESQ (may fail on some systems)
    try:
        metrics['pesq'] = calculate_pesq(
            audio_tensor.cpu().numpy(),
            watermarked_audio.cpu().numpy(),
            sample_rate
        )
    except Exception as e:
        print(f"Warning: Could not calculate PESQ: {e}")
        metrics['pesq'] = None
    
    # Try to calculate SECS (may fail without resemblyzer)
    try:
        metrics['secs'] = calculate_secs(
            audio_tensor.cpu().numpy(),
            watermarked_audio.cpu().numpy(),
            sample_rate
        )
    except Exception as e:
        print(f"Warning: Could not calculate SECS: {e}")
        metrics['secs'] = None
    
    return metrics


def main():
    # Configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    checkpoint_path = Path(__file__).parent.parent / 'checkpoints' / 'best_model.pt'
    test_audio_dir = Path('path/to/your/test_audio_directory')
    
    # Load configuration
    config = OmegaConf.load(config_path)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load model
    model = create_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully\n")
    
    # Generate watermark
    watermark = np.random.randint(0, 2, size=config.model.watermark_length).astype(np.float32)
    print(f"Using watermark: {watermark}\n")
    
    # Get test audio files
    audio_files = list(test_audio_dir.glob('**/*.wav'))
    print(f"Found {len(audio_files)} test audio files\n")
    
    # Evaluate each file
    all_results = {}
    all_metrics = []
    
    print("="*70)
    print("Evaluating individual files...")
    print("="*70)
    
    for i, audio_file in enumerate(audio_files[:10], 1):  # Limit to first 10 for demo
        print(f"\n[{i}] {audio_file.name}")
        
        try:
            metrics = evaluate_single_file(
                model, audio_file, watermark, device, config.audio.sample_rate
            )
            
            # Print metrics
            print(f"  SNR: {metrics['snr']:.2f} dB")
            print(f"  Bit Accuracy: {metrics['bit_accuracy']:.4f} ({metrics['bit_accuracy']*100:.2f}%)")
            
            if metrics['pesq'] is not None:
                print(f"  PESQ: {metrics['pesq']:.3f}")
            
            if metrics['secs'] is not None:
                print(f"  SECS: {metrics['secs']:.4f}")
            
            all_results[str(audio_file)] = metrics
            all_metrics.append(metrics)
            
        except Exception as e:
            print(f"  Error: {e}")
            all_results[str(audio_file)] = {'error': str(e)}
    
    # Calculate aggregate metrics
    if all_metrics:
        print("\n" + "="*70)
        print("Aggregate Statistics:")
        print("="*70)
        
        avg_snr = np.mean([m['snr'] for m in all_metrics])
        avg_acc = np.mean([m['bit_accuracy'] for m in all_metrics])
        
        print(f"Average SNR: {avg_snr:.2f} dB")
        print(f"Average Bit Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
        
        pesq_values = [m['pesq'] for m in all_metrics if m['pesq'] is not None]
        if pesq_values:
            print(f"Average PESQ: {np.mean(pesq_values):.3f}")
        
        secs_values = [m['secs'] for m in all_metrics if m['secs'] is not None]
        if secs_values:
            print(f"Average SECS: {np.mean(secs_values):.4f}")
        
        print("="*70)
        
        # Save results
        output_file = Path('evaluation_detailed_results.json')
        with open(output_file, 'w') as f:
            json.dump({
                'individual_results': {k: {kk: float(vv) if isinstance(vv, (int, float)) else vv 
                                          for kk, vv in v.items()} 
                                      for k, v in all_results.items()},
                'aggregate': {
                    'avg_snr': float(avg_snr),
                    'avg_bit_accuracy': float(avg_acc),
                    'avg_pesq': float(np.mean(pesq_values)) if pesq_values else None,
                    'avg_secs': float(np.mean(secs_values)) if secs_values else None,
                    'num_files': len(all_metrics),
                },
                'watermark': watermark.tolist(),
            }, f, indent=2)
        
        print(f"\nDetailed results saved to {output_file}")


if __name__ == '__main__':
    main()
