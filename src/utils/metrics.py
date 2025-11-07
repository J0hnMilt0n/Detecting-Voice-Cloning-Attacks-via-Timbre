"""
Evaluation metrics for watermarking quality and robustness.
"""

import torch
import numpy as np
from pesq import pesq
from resemblyzer import VoiceEncoder, preprocess_wav


def calculate_snr(original, processed):
    """
    Calculate Signal-to-Noise Ratio in dB.
    
    Args:
        original: Original audio tensor
        processed: Processed audio tensor
    Returns:
        SNR in dB
    """
    signal_power = torch.mean(original ** 2)
    noise_power = torch.mean((original - processed) ** 2)
    
    if noise_power < 1e-10:
        return 100.0  # Very high SNR
    
    snr = 10 * torch.log10(signal_power / noise_power)
    return snr.item()


def calculate_pesq(original, processed, sample_rate=16000):
    """
    Calculate PESQ (Perceptual Evaluation of Speech Quality).
    
    Args:
        original: Original audio (numpy array or tensor)
        processed: Processed audio (numpy array or tensor)
        sample_rate: Sample rate (PESQ requires 8kHz or 16kHz)
    Returns:
        PESQ score
    """
    if torch.is_tensor(original):
        original = original.cpu().numpy()
    if torch.is_tensor(processed):
        processed = processed.cpu().numpy()
    
    # Ensure same length
    min_len = min(len(original), len(processed))
    original = original[:min_len]
    processed = processed[:min_len]
    
    try:
        # PESQ requires 16kHz or 8kHz
        if sample_rate not in [8000, 16000]:
            import torchaudio
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            original = resampler(torch.from_numpy(original)).numpy()
            processed = resampler(torch.from_numpy(processed)).numpy()
            sample_rate = 16000
        
        score = pesq(sample_rate, original, processed, 'wb')
        return score
    except Exception as e:
        print(f"PESQ calculation failed: {e}")
        return 0.0


def calculate_secs(original, processed, sample_rate=22050):
    """
    Calculate Speaker Encoder Cosine Similarity (SECS).
    
    Args:
        original: Original audio (numpy array or tensor)
        processed: Processed audio (numpy array or tensor)
        sample_rate: Sample rate
    Returns:
        SECS score (0 to 1, higher is better)
    """
    if torch.is_tensor(original):
        original = original.cpu().numpy()
    if torch.is_tensor(processed):
        processed = processed.cpu().numpy()
    
    try:
        # Initialize speaker encoder
        encoder = VoiceEncoder()
        
        # Preprocess audio (resemblyzer expects 16kHz)
        if sample_rate != 16000:
            import torchaudio
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            original = resampler(torch.from_numpy(original)).numpy()
            processed = resampler(torch.from_numpy(processed)).numpy()
        
        # Ensure minimum length (resemblyzer requires at least 0.4s)
        min_samples = int(0.4 * 16000)
        if len(original) < min_samples:
            original = np.pad(original, (0, min_samples - len(original)))
        if len(processed) < min_samples:
            processed = np.pad(processed, (0, min_samples - len(processed)))
        
        # Preprocess
        original = preprocess_wav(original, source_sr=16000)
        processed = preprocess_wav(processed, source_sr=16000)
        
        # Extract embeddings
        embedding_original = encoder.embed_utterance(original)
        embedding_processed = encoder.embed_utterance(processed)
        
        # Calculate cosine similarity
        similarity = np.dot(embedding_original, embedding_processed)
        similarity = similarity / (np.linalg.norm(embedding_original) * np.linalg.norm(embedding_processed))
        
        return float(similarity)
    except Exception as e:
        print(f"SECS calculation failed: {e}")
        return 0.0


def calculate_bit_accuracy(original_watermark, extracted_watermark, threshold=0.5):
    """
    Calculate bit recovery accuracy for watermark.
    
    Args:
        original_watermark: Original watermark (B, N) binary values
        extracted_watermark: Extracted watermark (B, N) continuous values
        threshold: Threshold for binarization
    Returns:
        Accuracy (0 to 1)
    """
    if torch.is_tensor(original_watermark):
        original_watermark = original_watermark.cpu()
    if torch.is_tensor(extracted_watermark):
        extracted_watermark = extracted_watermark.cpu()
    
    # Binarize extracted watermark
    extracted_binary = (torch.sigmoid(extracted_watermark) > threshold).float()
    
    # Calculate accuracy
    correct = (extracted_binary == original_watermark).float()
    accuracy = torch.mean(correct).item()
    
    return accuracy


def calculate_ber(original_watermark, extracted_watermark, threshold=0.5):
    """
    Calculate Bit Error Rate (BER) for watermark.
    
    Args:
        original_watermark: Original watermark
        extracted_watermark: Extracted watermark
        threshold: Threshold for binarization
    Returns:
        BER (0 to 1, lower is better)
    """
    accuracy = calculate_bit_accuracy(original_watermark, extracted_watermark, threshold)
    return 1.0 - accuracy


class MetricsCalculator:
    """Helper class to calculate and accumulate metrics."""
    
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.metrics = {
            'snr': [],
            'pesq': [],
            'secs': [],
            'acc': [],
        }
    
    def update(self, original_audio, processed_audio, original_watermark=None, extracted_watermark=None):
        """
        Update metrics with new batch.
        
        Args:
            original_audio: Original audio batch
            processed_audio: Processed audio batch
            original_watermark: Original watermark batch (optional)
            extracted_watermark: Extracted watermark batch (optional)
        """
        batch_size = original_audio.size(0) if torch.is_tensor(original_audio) else len(original_audio)
        
        for i in range(batch_size):
            orig = original_audio[i] if torch.is_tensor(original_audio) else original_audio[i]
            proc = processed_audio[i] if torch.is_tensor(processed_audio) else processed_audio[i]
            
            # Calculate audio quality metrics
            snr = calculate_snr(orig, proc)
            self.metrics['snr'].append(snr)
            
            # PESQ (can be slow, calculate selectively)
            try:
                pesq_score = calculate_pesq(orig, proc, self.sample_rate)
                self.metrics['pesq'].append(pesq_score)
            except:
                pass
            
            # SECS (can be slow, calculate selectively)
            try:
                secs = calculate_secs(orig, proc, self.sample_rate)
                self.metrics['secs'].append(secs)
            except:
                pass
        
        # Calculate watermark accuracy if provided
        if original_watermark is not None and extracted_watermark is not None:
            acc = calculate_bit_accuracy(original_watermark, extracted_watermark)
            self.metrics['acc'].append(acc)
    
    def get_mean_metrics(self):
        """
        Get mean of all accumulated metrics.
        
        Returns:
            Dictionary of mean metrics
        """
        mean_metrics = {}
        for key, values in self.metrics.items():
            if len(values) > 0:
                mean_metrics[key] = np.mean(values)
            else:
                mean_metrics[key] = 0.0
        
        return mean_metrics
    
    def print_metrics(self):
        """Print mean metrics."""
        mean_metrics = self.get_mean_metrics()
        print("\n" + "="*50)
        print("Evaluation Metrics:")
        print("="*50)
        for key, value in mean_metrics.items():
            print(f"{key.upper():10s}: {value:.4f}")
        print("="*50 + "\n")


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create dummy audio
    sample_rate = 22050
    duration = 2
    original = torch.randn(sample_rate * duration)
    
    # Create slightly modified version
    noise = torch.randn_like(original) * 0.1
    processed = original + noise
    
    # Test SNR
    snr = calculate_snr(original, processed)
    print(f"SNR: {snr:.2f} dB")
    
    # Test watermark accuracy
    watermark_length = 10
    original_wm = torch.randint(0, 2, (1, watermark_length)).float()
    extracted_wm = original_wm + torch.randn(1, watermark_length) * 0.1
    
    acc = calculate_bit_accuracy(original_wm, extracted_wm)
    print(f"Watermark Accuracy: {acc:.4f}")
    
    # Test MetricsCalculator
    calculator = MetricsCalculator(sample_rate)
    calculator.update(
        original.unsqueeze(0),
        processed.unsqueeze(0),
        original_wm,
        extracted_wm
    )
    calculator.print_metrics()
