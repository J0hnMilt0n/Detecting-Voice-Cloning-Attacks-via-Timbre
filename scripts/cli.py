"""
Simple CLI tool for timbre watermarking operations.
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / 'src'))


def main():
    parser = argparse.ArgumentParser(
        description='Timbre Watermarking CLI Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python cli.py train --config configs/default_config.yaml
  
  # Embed watermark
  python cli.py embed input.wav output.wav --checkpoint model.pt --watermark "1,0,1,1,0"
  
  # Extract watermark
  python cli.py extract watermarked.wav --checkpoint model.pt
  
  # Evaluate model
  python cli.py evaluate test_dir/ --checkpoint model.pt
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the watermarking model')
    train_parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                             help='Path to config file')
    train_parser.add_argument('--resume', type=str, default=None,
                             help='Path to checkpoint to resume from')
    
    # Embed command
    embed_parser = subparsers.add_parser('embed', help='Embed watermark into audio')
    embed_parser.add_argument('input', type=str, help='Input audio file or directory')
    embed_parser.add_argument('output', type=str, help='Output audio file or directory')
    embed_parser.add_argument('--checkpoint', type=str, required=True,
                             help='Path to model checkpoint')
    embed_parser.add_argument('--watermark', type=str, default=None,
                             help='Watermark as comma-separated binary string')
    embed_parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                             help='Path to config file')
    
    # Extract command
    extract_parser = subparsers.add_parser('extract', help='Extract watermark from audio')
    extract_parser.add_argument('input', type=str, help='Input audio file or directory')
    extract_parser.add_argument('--checkpoint', type=str, required=True,
                               help='Path to model checkpoint')
    extract_parser.add_argument('--original_watermark', type=str, default=None,
                               help='Original watermark to compute accuracy')
    extract_parser.add_argument('--output_json', type=str, default=None,
                               help='Path to save results as JSON')
    extract_parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                               help='Path to config file')
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser('evaluate', help='Evaluate model performance')
    evaluate_parser.add_argument('input', type=str, help='Input audio directory')
    evaluate_parser.add_argument('--checkpoint', type=str, required=True,
                                help='Path to model checkpoint')
    evaluate_parser.add_argument('--watermark', type=str, default=None,
                                help='Watermark as comma-separated binary string')
    evaluate_parser.add_argument('--output_json', type=str, default='evaluation_results.json',
                                help='Path to save results as JSON')
    evaluate_parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                                help='Path to config file')
    evaluate_parser.add_argument('--no_pesq', action='store_true',
                                help='Skip PESQ calculation')
    evaluate_parser.add_argument('--no_secs', action='store_true',
                                help='Skip SECS calculation')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Execute appropriate command
    if args.command == 'train':
        from scripts.train import main as train_main
        sys.argv = ['train.py', '--config', args.config]
        if args.resume:
            sys.argv.extend(['--resume', args.resume])
        train_main()
        
    elif args.command == 'embed':
        from scripts.embed import main as embed_main
        sys.argv = [
            'embed.py',
            '--input', args.input,
            '--output', args.output,
            '--checkpoint', args.checkpoint,
            '--config', args.config,
        ]
        if args.watermark:
            sys.argv.extend(['--watermark', args.watermark])
        embed_main()
        
    elif args.command == 'extract':
        from scripts.extract import main as extract_main
        sys.argv = [
            'extract.py',
            '--input', args.input,
            '--checkpoint', args.checkpoint,
            '--config', args.config,
        ]
        if args.original_watermark:
            sys.argv.extend(['--original_watermark', args.original_watermark])
        if args.output_json:
            sys.argv.extend(['--output_json', args.output_json])
        extract_main()
        
    elif args.command == 'evaluate':
        from scripts.evaluate import main as evaluate_main
        sys.argv = [
            'evaluate.py',
            '--input', args.input,
            '--checkpoint', args.checkpoint,
            '--config', args.config,
            '--output_json', args.output_json,
        ]
        if args.watermark:
            sys.argv.extend(['--watermark', args.watermark])
        if args.no_pesq:
            sys.argv.append('--no_pesq')
        if args.no_secs:
            sys.argv.append('--no_secs')
        evaluate_main()


if __name__ == '__main__':
    main()
