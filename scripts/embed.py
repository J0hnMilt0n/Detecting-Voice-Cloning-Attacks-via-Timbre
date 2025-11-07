"""
Script for embedding watermarks into audio files.
"""

import torch
import argparse
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import load_audio, save_audio, normalize_audio


def embed_watermark(
    model,
    audio_path,
    output_path,
    watermark,
    device,
    sample_rate=22050,
):
    """Embed watermark into a single audio file."""
    # Load audio
    audio = load_audio(audio_path, sample_rate=sample_rate)
    audio = normalize_audio(audio)
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
    
    # Convert watermark to tensor
    watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Embed watermark
    with torch.no_grad():
        watermarked_audio = model.embed_watermark(audio_tensor, watermark_tensor)
    
    # Save watermarked audio
    watermarked_audio = watermarked_audio.squeeze(0).cpu().numpy()
    save_audio(output_path, watermarked_audio, sample_rate=sample_rate)
    
    return watermarked_audio


def generate_random_watermark(length, seed=None):
    """Generate a random binary watermark."""
    if seed is not None:
        np.random.seed(seed)
    return np.random.randint(0, 2, size=length).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Embed watermarks into audio files')
    parser.add_argument('--input', type=str, required=True,
                        help='Input audio file or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output audio file or directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to config file')
    parser.add_argument('--watermark', type=str, default=None,
                        help='Watermark as comma-separated binary string (e.g., "1,0,1,1,0"). If not provided, random watermark is generated.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for watermark generation')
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
    
    # Generate or parse watermark
    if args.watermark:
        watermark = np.array([float(x) for x in args.watermark.split(',')], dtype=np.float32)
        print(f"Using provided watermark: {watermark}")
    else:
        watermark = generate_random_watermark(config.model.watermark_length, args.seed)
        print(f"Generated random watermark: {watermark}")
    
    # Process input
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if input_path.is_file():
        # Single file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Embedding watermark into {input_path}")
        embed_watermark(model, input_path, output_path, watermark, device, args.sample_rate)
        print(f"Watermarked audio saved to {output_path}")
        
    elif input_path.is_dir():
        # Directory
        output_path.mkdir(parents=True, exist_ok=True)
        audio_files = list(input_path.glob('**/*.wav')) + list(input_path.glob('**/*.flac'))
        
        print(f"Found {len(audio_files)} audio files")
        
        for audio_file in tqdm(audio_files, desc='Embedding watermarks'):
            relative_path = audio_file.relative_to(input_path)
            output_file = output_path / relative_path
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            try:
                embed_watermark(model, audio_file, output_file, watermark, device, args.sample_rate)
            except Exception as e:
                print(f"Error processing {audio_file}: {e}")
    
    else:
        raise ValueError(f"Input path {input_path} does not exist")
    
    print("Done!")


if __name__ == '__main__':
    main()
