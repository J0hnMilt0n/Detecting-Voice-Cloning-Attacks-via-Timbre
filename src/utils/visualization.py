"""
Visualization utilities for watermarking analysis.

Provides functions to visualize:
- Audio waveforms and spectrograms
- Watermark embedding effects
- Training curves
- Robustness test results
"""

import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
from pathlib import Path
import json


def plot_audio_comparison(original, watermarked, sr=22050, save_path=None):
    """
    Plot side-by-side comparison of original and watermarked audio.
    
    Args:
        original: Original audio array
        watermarked: Watermarked audio array
        sr: Sample rate
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # Waveforms
    librosa.display.waveshow(original, sr=sr, ax=axes[0, 0], color='blue')
    axes[0, 0].set_title('Original Waveform', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    librosa.display.waveshow(watermarked, sr=sr, ax=axes[0, 1], color='red')
    axes[0, 1].set_title('Watermarked Waveform', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Spectrograms
    D_orig = librosa.stft(original)
    S_orig_db = librosa.amplitude_to_db(np.abs(D_orig), ref=np.max)
    img1 = librosa.display.specshow(S_orig_db, sr=sr, x_axis='time', y_axis='hz', ax=axes[1, 0])
    axes[1, 0].set_title('Original Spectrogram', fontsize=14, fontweight='bold')
    fig.colorbar(img1, ax=axes[1, 0], format='%+2.0f dB')
    
    D_water = librosa.stft(watermarked)
    S_water_db = librosa.amplitude_to_db(np.abs(D_water), ref=np.max)
    img2 = librosa.display.specshow(S_water_db, sr=sr, x_axis='time', y_axis='hz', ax=axes[1, 1])
    axes[1, 1].set_title('Watermarked Spectrogram', fontsize=14, fontweight='bold')
    fig.colorbar(img2, ax=axes[1, 1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_difference_spectrogram(original, watermarked, sr=22050, save_path=None):
    """
    Plot the difference between original and watermarked spectrograms.
    
    Args:
        original: Original audio array
        watermarked: Watermarked audio array
        sr: Sample rate
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Original
    D_orig = librosa.stft(original)
    S_orig_db = librosa.amplitude_to_db(np.abs(D_orig), ref=np.max)
    img1 = librosa.display.specshow(S_orig_db, sr=sr, x_axis='time', y_axis='hz', ax=axes[0])
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    fig.colorbar(img1, ax=axes[0], format='%+2.0f dB')
    
    # Watermarked
    D_water = librosa.stft(watermarked)
    S_water_db = librosa.amplitude_to_db(np.abs(D_water), ref=np.max)
    img2 = librosa.display.specshow(S_water_db, sr=sr, x_axis='time', y_axis='hz', ax=axes[1])
    axes[1].set_title('Watermarked', fontsize=12, fontweight='bold')
    fig.colorbar(img2, ax=axes[1], format='%+2.0f dB')
    
    # Difference
    diff = S_water_db - S_orig_db
    img3 = librosa.display.specshow(diff, sr=sr, x_axis='time', y_axis='hz', ax=axes[2], cmap='RdBu_r')
    axes[2].set_title('Difference (Watermark)', fontsize=12, fontweight='bold')
    fig.colorbar(img3, ax=axes[2], format='%+2.0f dB')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_robustness_results(results_dict, save_path=None):
    """
    Plot robustness test results across different distortions.
    
    Args:
        results_dict: Dictionary with distortion names as keys and accuracies as values
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = list(results_dict.keys())
    accuracies = [results_dict[name] * 100 for name in names]
    
    colors = ['green' if acc >= 90 else 'orange' if acc >= 70 else 'red' for acc in accuracies]
    
    bars = ax.bar(range(len(names)), accuracies, color=colors, alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Bit Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Watermark Robustness Against Distortions', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.axhline(y=90, color='green', linestyle='--', alpha=0.5, label='90% threshold')
    ax.axhline(y=100, color='darkgreen', linestyle='--', alpha=0.3, label='Perfect accuracy')
    ax.set_ylim([0, 105])
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(log_dir, save_path=None):
    """
    Plot training curves from tensorboard logs.
    
    Args:
        log_dir: Directory containing tensorboard logs
        save_path: Optional path to save figure
    """
    from tensorboard.backend.event_processing import event_accumulator
    
    log_dir = Path(log_dir)
    event_files = list(log_dir.glob('events.out.tfevents.*'))
    
    if not event_files:
        print(f"No tensorboard logs found in {log_dir}")
        return
    
    ea = event_accumulator.EventAccumulator(str(event_files[0]))
    ea.Reload()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Training loss
    if 'train/loss_total' in ea.Tags()['scalars']:
        train_loss = ea.Scalars('train/loss_total')
        steps = [x.step for x in train_loss]
        values = [x.value for x in train_loss]
        axes[0, 0].plot(steps, values, linewidth=2)
        axes[0, 0].set_title('Training Loss', fontweight='bold')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Validation metrics
    if 'val/loss' in ea.Tags()['scalars']:
        val_loss = ea.Scalars('val/loss')
        epochs = [x.step for x in val_loss]
        values = [x.value for x in val_loss]
        axes[0, 1].plot(epochs, values, linewidth=2, color='orange')
        axes[0, 1].set_title('Validation Loss', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
    
    # SNR
    if 'val/snr' in ea.Tags()['scalars']:
        val_snr = ea.Scalars('val/snr')
        epochs = [x.step for x in val_snr]
        values = [x.value for x in val_snr]
        axes[1, 0].plot(epochs, values, linewidth=2, color='green')
        axes[1, 0].set_title('Validation SNR', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('SNR (dB)')
        axes[1, 0].axhline(y=20, color='red', linestyle='--', alpha=0.5, label='20dB target')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Accuracy
    if 'val/acc' in ea.Tags()['scalars']:
        val_acc = ea.Scalars('val/acc')
        epochs = [x.step for x in val_acc]
        values = [x.value * 100 for x in val_acc]
        axes[1, 1].plot(epochs, values, linewidth=2, color='purple')
        axes[1, 1].set_title('Validation Bit Accuracy', fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].axhline(y=98, color='red', linestyle='--', alpha=0.5, label='98% target')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_evaluation_summary(results_json, save_path=None):
    """
    Plot summary of evaluation results from JSON file.
    
    Args:
        results_json: Path to evaluation results JSON file
        save_path: Optional path to save figure
    """
    with open(results_json, 'r') as f:
        results = json.load(f)
    
    metrics = results['metrics']
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # SNR
    axes[0].bar(['SNR'], [metrics['snr']], color='green', alpha=0.7, edgecolor='black')
    axes[0].axhline(y=20, color='red', linestyle='--', alpha=0.5)
    axes[0].set_ylabel('dB')
    axes[0].set_title('Signal-to-Noise Ratio', fontweight='bold')
    axes[0].text(0, metrics['snr'], f"{metrics['snr']:.2f}", ha='center', va='bottom', fontweight='bold')
    
    # Accuracy
    axes[1].bar(['Accuracy'], [metrics['acc'] * 100], color='blue', alpha=0.7, edgecolor='black')
    axes[1].axhline(y=98, color='red', linestyle='--', alpha=0.5)
    axes[1].set_ylabel('%')
    axes[1].set_title('Bit Accuracy', fontweight='bold')
    axes[1].set_ylim([0, 105])
    axes[1].text(0, metrics['acc'] * 100, f"{metrics['acc']*100:.2f}%", ha='center', va='bottom', fontweight='bold')
    
    # PESQ
    if 'pesq' in metrics:
        axes[2].bar(['PESQ'], [metrics['pesq']], color='orange', alpha=0.7, edgecolor='black')
        axes[2].axhline(y=3.5, color='red', linestyle='--', alpha=0.5)
        axes[2].set_ylabel('Score')
        axes[2].set_title('Perceptual Quality', fontweight='bold')
        axes[2].set_ylim([0, 5])
        axes[2].text(0, metrics['pesq'], f"{metrics['pesq']:.2f}", ha='center', va='bottom', fontweight='bold')
    
    # SECS
    if 'secs' in metrics:
        axes[3].bar(['SECS'], [metrics['secs']], color='purple', alpha=0.7, edgecolor='black')
        axes[3].axhline(y=0.95, color='red', linestyle='--', alpha=0.5)
        axes[3].set_ylabel('Similarity')
        axes[3].set_title('Speaker Similarity', fontweight='bold')
        axes[3].set_ylim([0, 1.05])
        axes[3].text(0, metrics['secs'], f"{metrics['secs']:.3f}", ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle(f"Evaluation Results ({results['num_files']} files)", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == '__main__':
    print("Visualization utilities for watermarking analysis")
    print("\nAvailable functions:")
    print("  - plot_audio_comparison()")
    print("  - plot_difference_spectrogram()")
    print("  - plot_robustness_results()")
    print("  - plot_training_curves()")
    print("  - plot_evaluation_summary()")
