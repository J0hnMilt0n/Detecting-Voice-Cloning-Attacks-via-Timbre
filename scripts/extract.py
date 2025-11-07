"""
Script for extracting watermarks from audio files.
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
from utils import load_audio, normalize_audio


def extract_watermark(model, audio_path, device, sample_rate=22050):
    """Extract watermark from a single audio file."""
    # Load audio
    audio = load_audio(audio_path, sample_rate=sample_rate)
    audio = normalize_audio(audio)
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    
    # Extract watermark
    with torch.no_grad():
        watermark = model.extract_watermark(audio_tensor)
    
    # Convert to binary
    watermark = watermark.squeeze(0).cpu().numpy()
    watermark_binary = (watermark > 0.5).astype(int)
    
    return watermark, watermark_binary


def compute_bit_accuracy(extracted, original):
    """Compute bit accuracy between extracted and original watermark."""
    return np.mean(extracted == original)


def main():
    parser = argparse.ArgumentParser(description='Extract watermarks from audio files')
    parser.add_argument('--input', type=str, required=True,
                        help='Input audio file or directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to config file')
    parser.add_argument('--original_watermark', type=str, default=None,
                        help='Original watermark as comma-separated binary string to compute accuracy')
    parser.add_argument('--output_json', type=str, default=None,
                        help='Path to save results as JSON')
    parser.add_argument('--sample_rate', type=int, default=22050,
                        help='Audio sample rate')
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
    
    # Parse original watermark if provided
    original_watermark = None
    if args.original_watermark:
        original_watermark = np.array([int(x) for x in args.original_watermark.split(',')], dtype=int)
        print(f"Original watermark: {original_watermark}")
    
    # Process input
    input_path = Path(args.input)
    results = {}
    
    if input_path.is_file():
        # Single file
        print(f"Extracting watermark from {input_path}")
        watermark, watermark_binary = extract_watermark(model, input_path, device, args.sample_rate)
        
        print(f"Extracted watermark (continuous): {watermark}")
        print(f"Extracted watermark (binary): {watermark_binary}")
        
        if original_watermark is not None:
            accuracy = compute_bit_accuracy(watermark_binary, original_watermark)
            print(f"Bit accuracy: {accuracy:.4f} ({int(accuracy * len(watermark_binary))}/{len(watermark_binary)})")
            
            results[str(input_path)] = {
                'watermark': watermark_binary.tolist(),
                'accuracy': float(accuracy),
            }
        else:
            results[str(input_path)] = {
                'watermark': watermark_binary.tolist(),
            }
    
    elif input_path.is_dir():
        # Directory
        audio_files = list(input_path.glob('**/*.wav')) + list(input_path.glob('**/*.flac'))
        
        print(f"Found {len(audio_files)} audio files")
        
        accuracies = []
        
        for audio_file in tqdm(audio_files, desc='Extracting watermarks'):
            try:
                watermark, watermark_binary = extract_watermark(model, audio_file, device, args.sample_rate)
                
                result = {
                    'watermark': watermark_binary.tolist(),
                }
                
                if original_watermark is not None:
                    accuracy = compute_bit_accuracy(watermark_binary, original_watermark)
                    result['accuracy'] = float(accuracy)
                    accuracies.append(accuracy)
                
                results[str(audio_file)] = result
                
            except Exception as e:
                print(f"Error processing {audio_file}: {e}")
                results[str(audio_file)] = {'error': str(e)}
        
        if accuracies:
            mean_accuracy = np.mean(accuracies)
            print(f"\nMean bit accuracy: {mean_accuracy:.4f}")
            results['summary'] = {
                'mean_accuracy': float(mean_accuracy),
                'num_files': len(accuracies),
            }
    
    else:
        raise ValueError(f"Input path {input_path} does not exist")
    
    # Save results to JSON
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")
    
    print("Done!")


if __name__ == '__main__':
    main()
