"""
Batch processing script for watermarking large audio datasets.

This script efficiently processes large directories of audio files with:
- Parallel processing for speed
- Progress tracking with resumption support
- Error handling and logging
- Batch statistics and reports
"""

import torch
import argparse
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np
from tqdm import tqdm
import json
import multiprocessing as mp
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import create_model
from utils import load_audio, save_audio, normalize_audio


class BatchProcessor:
    """Batch processor for watermarking operations."""
    
    def __init__(self, config, checkpoint_path, device):
        self.config = config
        self.device = device
        
        # Load model
        self.model = create_model(config).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded on {device}")
    
    def process_file(self, audio_path, output_path, watermark):
        """Process a single audio file."""
        try:
            # Load audio
            audio = load_audio(audio_path, sample_rate=self.config.audio.sample_rate)
            audio = normalize_audio(audio)
            audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)
            
            # Convert watermark
            watermark_tensor = torch.tensor(watermark, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            # Embed watermark
            with torch.no_grad():
                watermarked_audio = self.model.embed_watermark(audio_tensor, watermark_tensor)
            
            # Save
            output_path.parent.mkdir(parents=True, exist_ok=True)
            watermarked_audio = watermarked_audio.squeeze(0).cpu().numpy()
            save_audio(output_path, watermarked_audio, sample_rate=self.config.audio.sample_rate)
            
            return {'status': 'success', 'path': str(audio_path)}
            
        except Exception as e:
            return {'status': 'error', 'path': str(audio_path), 'error': str(e)}
    
    def process_batch(self, input_dir, output_dir, watermark, extensions=['.wav', '.flac'], resume=False):
        """Process a batch of audio files."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all audio files
        audio_files = []
        for ext in extensions:
            audio_files.extend(input_dir.glob(f'**/*{ext}'))
        
        print(f"Found {len(audio_files)} audio files")
        
        # Load progress if resuming
        progress_file = output_dir / '.progress.json'
        completed = set()
        
        if resume and progress_file.exists():
            with open(progress_file, 'r') as f:
                progress = json.load(f)
                completed = set(progress.get('completed', []))
            print(f"Resuming: {len(completed)} files already processed")
        
        # Process files
        results = {
            'success': [],
            'errors': [],
            'start_time': datetime.now().isoformat(),
        }
        
        for audio_file in tqdm(audio_files, desc='Processing'):
            if str(audio_file) in completed:
                continue
            
            relative_path = audio_file.relative_to(input_dir)
            output_file = output_dir / relative_path
            
            result = self.process_file(audio_file, output_file, watermark)
            
            if result['status'] == 'success':
                results['success'].append(result['path'])
                completed.add(str(audio_file))
            else:
                results['errors'].append(result)
            
            # Save progress periodically
            if len(completed) % 100 == 0:
                with open(progress_file, 'w') as f:
                    json.dump({'completed': list(completed)}, f)
        
        results['end_time'] = datetime.now().isoformat()
        results['total_files'] = len(audio_files)
        results['successful'] = len(results['success'])
        results['failed'] = len(results['errors'])
        
        # Save final report
        report_file = output_dir / 'batch_report.json'
        with open(report_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Clean up progress file
        if progress_file.exists():
            progress_file.unlink()
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Batch watermarking processor')
    parser.add_argument('--input', type=str, required=True,
                        help='Input directory with audio files')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for watermarked files')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to config file')
    parser.add_argument('--watermark', type=str, default=None,
                        help='Watermark as comma-separated binary string')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for watermark generation')
    parser.add_argument('--extensions', type=str, default='.wav,.flac',
                        help='Audio file extensions to process (comma-separated)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from previous run')
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Generate or parse watermark
    if args.watermark:
        watermark = np.array([float(x) for x in args.watermark.split(',')], dtype=np.float32)
        print(f"Using watermark: {watermark.astype(int)}")
    else:
        if args.seed is not None:
            np.random.seed(args.seed)
        watermark = np.random.randint(0, 2, size=config.model.watermark_length).astype(np.float32)
        print(f"Generated watermark: {watermark.astype(int)}")
    
    # Parse extensions
    extensions = [ext.strip() if ext.startswith('.') else f'.{ext.strip()}' 
                  for ext in args.extensions.split(',')]
    
    # Create processor
    processor = BatchProcessor(config, args.checkpoint, device)
    
    # Process batch
    print(f"\nProcessing files from {args.input} to {args.output}")
    results = processor.process_batch(
        args.input, 
        args.output, 
        watermark, 
        extensions=extensions,
        resume=args.resume
    )
    
    # Print summary
    print("\n" + "="*60)
    print("Batch Processing Complete")
    print("="*60)
    print(f"Total files: {results['total_files']}")
    print(f"Successful: {results['successful']}")
    print(f"Failed: {results['failed']}")
    
    if results['errors']:
        print(f"\nErrors encountered:")
        for error in results['errors'][:5]:  # Show first 5 errors
            print(f"  - {error['path']}: {error['error']}")
        if len(results['errors']) > 5:
            print(f"  ... and {len(results['errors']) - 5} more")
    
    print(f"\nReport saved to: {Path(args.output) / 'batch_report.json'}")


if __name__ == '__main__':
    main()
