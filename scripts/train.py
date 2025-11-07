"""
Main training script for Timbre Watermarking model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf
from pathlib import Path
import argparse
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))

from models import create_model, create_discriminator
from utils import create_dataloader, MetricsCalculator


class Trainer:
    """Trainer class for the watermarking model."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model and discriminator
        self.model = create_model(config).to(self.device)
        self.discriminator = create_discriminator(config).to(self.device)
        
        # Create optimizers
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.training.learning_rate,
            betas=config.optimizer.betas,
            eps=config.optimizer.eps,
        )
        
        self.optimizer_d = optim.Adam(
            self.discriminator.parameters(),
            lr=config.training.learning_rate,
            betas=config.optimizer.betas,
            eps=config.optimizer.eps,
        )
        
        # Create loss functions
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        
        # Loss weights
        self.lambda_e = config.training.lambda_e
        self.lambda_adv = config.training.lambda_adv
        self.lambda_w = config.training.lambda_w
        
        # Create dataloaders
        self.train_loader = create_dataloader(
            data_path=config.dataset.train_path,
            batch_size=config.training.batch_size,
            sample_rate=config.audio.sample_rate,
            audio_length=config.audio.audio_length,
            watermark_length=config.model.watermark_length,
            num_workers=config.training.num_workers,
            shuffle=True,
        )
        
        self.val_loader = create_dataloader(
            data_path=config.dataset.test_path,
            batch_size=config.evaluation.batch_size,
            sample_rate=config.audio.sample_rate,
            audio_length=config.audio.audio_length,
            watermark_length=config.model.watermark_length,
            num_workers=config.training.num_workers,
            shuffle=False,
        )
        
        # Setup logging
        self.log_dir = Path(config.logging.tensorboard_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        
        # Setup checkpointing
        self.checkpoint_dir = Path(config.logging.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def compute_losses(self, outputs, original_audio, watermark):
        """Compute all losses."""
        watermarked_audio = outputs['watermarked_audio']
        watermark_extracted_clean = outputs['watermark_extracted_clean']
        watermark_extracted_distorted = outputs['watermark_extracted_distorted']
        
        # 1. Embedding loss (audio reconstruction)
        loss_e = self.mse_loss(watermarked_audio, original_audio)
        
        # 2. Watermark extraction loss (both clean and distorted)
        loss_w_clean = self.mse_loss(watermark_extracted_clean, watermark)
        loss_w_distorted = self.mse_loss(watermark_extracted_distorted, watermark)
        loss_w = loss_w_clean + loss_w_distorted
        
        # 3. Adversarial loss
        # Convert audio to spectrogram for discriminator
        spec_watermarked = torch.abs(self.model.stft(watermarked_audio))
        spec_watermarked = spec_watermarked.unsqueeze(1).transpose(2, 3)
        
        disc_watermarked = self.discriminator(spec_watermarked)
        loss_adv = self.bce_loss(disc_watermarked, torch.ones_like(disc_watermarked))
        
        # Total loss
        total_loss = (
            self.lambda_e * loss_e +
            self.lambda_w * loss_w +
            self.lambda_adv * loss_adv
        )
        
        losses = {
            'total': total_loss,
            'embedding': loss_e,
            'watermark': loss_w,
            'watermark_clean': loss_w_clean,
            'watermark_distorted': loss_w_distorted,
            'adversarial': loss_adv,
        }
        
        return losses
    
    def compute_discriminator_loss(self, original_audio, watermarked_audio):
        """Compute discriminator loss."""
        # Convert to spectrograms
        spec_original = torch.abs(self.model.stft(original_audio))
        spec_original = spec_original.unsqueeze(1).transpose(2, 3)
        
        spec_watermarked = torch.abs(self.model.stft(watermarked_audio.detach()))
        spec_watermarked = spec_watermarked.unsqueeze(1).transpose(2, 3)
        
        # Discriminator predictions
        disc_original = self.discriminator(spec_original)
        disc_watermarked = self.discriminator(spec_watermarked)
        
        # Discriminator loss
        loss_d_real = self.bce_loss(disc_original, torch.ones_like(disc_original))
        loss_d_fake = self.bce_loss(disc_watermarked, torch.zeros_like(disc_watermarked))
        loss_d = loss_d_real + loss_d_fake
        
        return loss_d, disc_original, disc_watermarked
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        self.discriminator.train()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        
        for batch_idx, (audio, watermark) in enumerate(pbar):
            audio = audio.to(self.device)
            watermark = watermark.to(self.device)
            
            # Forward pass
            outputs = self.model(audio, watermark, use_distortion=True)
            
            # Update watermarking model
            self.optimizer.zero_grad()
            losses = self.compute_losses(outputs, audio, watermark)
            losses['total'].backward()
            
            if self.config.training.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip_val
                )
            
            self.optimizer.step()
            
            # Update discriminator
            self.optimizer_d.zero_grad()
            loss_d, disc_real, disc_fake = self.compute_discriminator_loss(
                audio, outputs['watermarked_audio']
            )
            loss_d.backward()
            
            if self.config.training.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.discriminator.parameters(),
                    self.config.training.gradient_clip_val
                )
            
            self.optimizer_d.step()
            
            # Logging
            if self.global_step % self.config.logging.log_every == 0:
                self.writer.add_scalar('train/loss_total', losses['total'].item(), self.global_step)
                self.writer.add_scalar('train/loss_embedding', losses['embedding'].item(), self.global_step)
                self.writer.add_scalar('train/loss_watermark', losses['watermark'].item(), self.global_step)
                self.writer.add_scalar('train/loss_discriminator', loss_d.item(), self.global_step)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'loss_w': f"{losses['watermark'].item():.4f}",
            })
            
            self.global_step += 1
        
        return losses['total'].item()
    
    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        self.model.eval()
        
        val_losses = []
        metrics_calc = MetricsCalculator(self.config.audio.sample_rate)
        
        for audio, watermark in tqdm(self.val_loader, desc='Validation'):
            audio = audio.to(self.device)
            watermark = watermark.to(self.device)
            
            # Forward pass
            outputs = self.model(audio, watermark, use_distortion=True)
            
            # Compute losses
            losses = self.compute_losses(outputs, audio, watermark)
            val_losses.append(losses['total'].item())
            
            # Update metrics
            metrics_calc.update(
                audio.cpu(),
                outputs['watermarked_audio'].cpu(),
                watermark.cpu(),
                outputs['watermark_extracted_distorted'].cpu(),
            )
        
        avg_loss = sum(val_losses) / len(val_losses)
        metrics = metrics_calc.get_mean_metrics()
        
        # Log to tensorboard
        self.writer.add_scalar('val/loss', avg_loss, self.current_epoch)
        self.writer.add_scalar('val/snr', metrics['snr'], self.current_epoch)
        self.writer.add_scalar('val/acc', metrics['acc'], self.current_epoch)
        
        print(f"\nValidation - Loss: {avg_loss:.4f}, SNR: {metrics['snr']:.2f}, ACC: {metrics['acc']:.4f}")
        
        return avg_loss, metrics
    
    def save_checkpoint(self, filename='checkpoint.pt'):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'config': self.config,
        }
        
        save_path = self.checkpoint_dir / filename
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f"Checkpoint loaded from {checkpoint_path}")
    
    def train(self):
        """Main training loop."""
        print(f"Training on {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(self.current_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate()
            
            # Save checkpoint
            if (epoch + 1) % self.config.logging.save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pt')
                self.patience_counter = 0
                print(f"New best model saved with validation loss: {val_loss:.4f}")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config.training.early_stopping_patience:
                print(f"Early stopping triggered after {epoch} epochs")
                break
        
        print("Training completed!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train Timbre Watermarking Model')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
