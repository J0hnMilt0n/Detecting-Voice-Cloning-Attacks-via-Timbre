"""
Testing utilities for the watermarking framework.
"""

import torch
import numpy as np
import unittest
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import TimbreWatermarkingModel, Discriminator
from utils import calculate_snr, calculate_bit_accuracy, normalize_audio


class TestWatermarkingModel(unittest.TestCase):
    """Test cases for the watermarking model."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.device = torch.device('cpu')
        cls.batch_size = 2
        cls.audio_length = 22050  # 1 second
        cls.watermark_length = 10
        cls.sample_rate = 22050
        
        # Create model
        cls.model = TimbreWatermarkingModel(
            watermark_length=cls.watermark_length,
            sample_rate=cls.sample_rate,
        ).to(cls.device)
        cls.model.eval()
        
        print("\n" + "="*60)
        print("Running Watermarking Framework Tests")
        print("="*60)
    
    def test_model_forward(self):
        """Test model forward pass."""
        print("\n[Test 1] Model forward pass...")
        
        audio = torch.randn(self.batch_size, self.audio_length)
        watermark = torch.randint(0, 2, (self.batch_size, self.watermark_length)).float()
        
        with torch.no_grad():
            outputs = self.model(audio, watermark, use_distortion=False)
        
        self.assertIn('watermarked_audio', outputs)
        self.assertIn('watermark_extracted_clean', outputs)
        self.assertEqual(outputs['watermarked_audio'].shape, audio.shape)
        self.assertEqual(outputs['watermark_extracted_clean'].shape, watermark.shape)
        
        print("  ✓ Forward pass successful")
        print(f"    Input shape: {audio.shape}")
        print(f"    Output shape: {outputs['watermarked_audio'].shape}")
    
    def test_embedding_extraction(self):
        """Test watermark embedding and extraction."""
        print("\n[Test 2] Watermark embedding and extraction...")
        
        audio = torch.randn(self.batch_size, self.audio_length)
        watermark = torch.randint(0, 2, (self.batch_size, self.watermark_length)).float()
        
        with torch.no_grad():
            # Embed
            watermarked = self.model.embed_watermark(audio, watermark)
            
            # Extract
            extracted = self.model.extract_watermark(watermarked)
        
        # Calculate accuracy
        accuracy = calculate_bit_accuracy(watermark.numpy(), extracted.numpy())
        
        self.assertEqual(watermarked.shape, audio.shape)
        self.assertEqual(extracted.shape, watermark.shape)
        
        print("  ✓ Embedding/extraction successful")
        print(f"    Bit accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    def test_audio_quality(self):
        """Test audio quality after watermarking."""
        print("\n[Test 3] Audio quality metrics...")
        
        audio = torch.randn(self.batch_size, self.audio_length)
        watermark = torch.randint(0, 2, (self.batch_size, self.watermark_length)).float()
        
        with torch.no_grad():
            watermarked = self.model.embed_watermark(audio, watermark)
        
        # Calculate SNR
        snr = calculate_snr(audio, watermarked)
        
        print("  ✓ Quality metrics calculated")
        print(f"    SNR: {snr:.2f} dB")
        
        # SNR should be reasonable (typically >10dB)
        self.assertGreater(snr, 5.0, "SNR too low")
    
    def test_batch_consistency(self):
        """Test consistency across batch sizes."""
        print("\n[Test 4] Batch consistency...")
        
        audio = torch.randn(1, self.audio_length)
        watermark = torch.randint(0, 2, (1, self.watermark_length)).float()
        
        # Process single
        with torch.no_grad():
            watermarked_single = self.model.embed_watermark(audio, watermark)
            extracted_single = self.model.extract_watermark(watermarked_single)
        
        # Process in batch
        audio_batch = audio.repeat(4, 1)
        watermark_batch = watermark.repeat(4, 1)
        
        with torch.no_grad():
            watermarked_batch = self.model.embed_watermark(audio_batch, watermark_batch)
            extracted_batch = self.model.extract_watermark(watermarked_batch)
        
        # Check consistency
        diff = torch.abs(watermarked_batch[0] - watermarked_single[0]).mean()
        
        print("  ✓ Batch consistency verified")
        print(f"    Single vs batch difference: {diff:.6f}")
        
        self.assertLess(diff, 1e-5, "Batch processing inconsistent")
    
    def test_different_audio_lengths(self):
        """Test with different audio lengths."""
        print("\n[Test 5] Different audio lengths...")
        
        lengths = [22050, 44100, 11025]  # 1s, 2s, 0.5s
        watermark = torch.randint(0, 2, (1, self.watermark_length)).float()
        
        for length in lengths:
            audio = torch.randn(1, length)
            
            with torch.no_grad():
                watermarked = self.model.embed_watermark(audio, watermark)
                extracted = self.model.extract_watermark(watermarked)
            
            self.assertEqual(watermarked.shape[1], length)
            self.assertEqual(extracted.shape, watermark.shape)
            
            print(f"  ✓ Length {length} samples ({length/self.sample_rate:.2f}s): OK")
    
    def test_distortion_layer(self):
        """Test with distortion layer."""
        print("\n[Test 6] Distortion layer...")
        
        audio = torch.randn(self.batch_size, self.audio_length)
        watermark = torch.randint(0, 2, (self.batch_size, self.watermark_length)).float()
        
        with torch.no_grad():
            outputs = self.model(audio, watermark, use_distortion=True)
        
        self.assertIn('watermark_extracted_distorted', outputs)
        self.assertEqual(outputs['watermark_extracted_distorted'].shape, watermark.shape)
        
        print("  ✓ Distortion layer working")


class TestDiscriminator(unittest.TestCase):
    """Test cases for the discriminator."""
    
    def test_discriminator_forward(self):
        """Test discriminator forward pass."""
        print("\n[Test 7] Discriminator forward pass...")
        
        discriminator = Discriminator()
        
        # Create mock spectrogram input (B, 1, T, F)
        spec = torch.randn(2, 1, 100, 513)
        
        with torch.no_grad():
            output = discriminator(spec)
        
        self.assertEqual(output.shape[0], 2)
        self.assertEqual(len(output.shape), 2)
        
        print("  ✓ Discriminator forward pass successful")
        print(f"    Input shape: {spec.shape}")
        print(f"    Output shape: {output.shape}")


class TestUtilities(unittest.TestCase):
    """Test cases for utility functions."""
    
    def test_snr_calculation(self):
        """Test SNR calculation."""
        print("\n[Test 8] SNR calculation...")
        
        # Create signals with known SNR
        signal = torch.randn(1, 1000)
        noise = torch.randn(1, 1000) * 0.1
        noisy_signal = signal + noise
        
        snr = calculate_snr(signal, noisy_signal)
        
        print(f"  ✓ SNR calculated: {snr:.2f} dB")
        
        # SNR should be positive for low noise
        self.assertGreater(snr, 0.0)
    
    def test_bit_accuracy(self):
        """Test bit accuracy calculation."""
        print("\n[Test 9] Bit accuracy calculation...")
        
        original = np.array([[1, 0, 1, 1, 0]])
        
        # Perfect match
        perfect = np.array([[1, 0, 1, 1, 0]])
        acc_perfect = calculate_bit_accuracy(original, perfect)
        self.assertEqual(acc_perfect, 1.0)
        
        # Partial match
        partial = np.array([[1, 0, 0, 1, 0]])
        acc_partial = calculate_bit_accuracy(original, partial)
        self.assertEqual(acc_partial, 0.8)
        
        print(f"  ✓ Perfect match: {acc_perfect:.2f}")
        print(f"  ✓ Partial match: {acc_partial:.2f}")
    
    def test_normalize_audio(self):
        """Test audio normalization."""
        print("\n[Test 10] Audio normalization...")
        
        audio = np.random.randn(1000) * 10
        normalized = normalize_audio(audio)
        
        max_val = np.abs(normalized).max()
        
        print(f"  ✓ Max value after normalization: {max_val:.4f}")
        
        # Should be normalized to [-1, 1]
        self.assertLessEqual(max_val, 1.0)


def run_all_tests():
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestWatermarkingModel))
    suite.addTests(loader.loadTestsFromTestCase(TestDiscriminator))
    suite.addTests(loader.loadTestsFromTestCase(TestUtilities))
    
    # Run tests
    runner = unittest.TextRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*60)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
