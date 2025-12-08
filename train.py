"""
Training script for VAE on MNIST dataset.

This script demonstrates the complete training workflow for a VAE,
including data loading, model training, and visualization.

Usage:
    python train.py --epochs 50 --batch_size 128 --latent_dim 20
"""

import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from vae.models.vae_model import VAE, vae_loss
from vae.utils.visualization import (
    save_checkpoint,
    visualize_reconstruction,
    visualize_generated_samples,
    visualize_latent_space,
    plot_training_curves
)


def train_epoch(model, train_loader, optimizer, device, epoch):
    """
    Train the model for one epoch.
    
    Args:
        model: VAE model
        train_loader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        
    Returns:
        dict: Average losses for the epoch
    """
    model.train()
    train_loss = 0
    recon_loss = 0
    kl_loss = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (data, _) in enumerate(pbar):
        data = data.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        recon_batch, mu, logvar = model(data)
        
        # Calculate loss
        loss, bce, kld = vae_loss(recon_batch, data, mu, logvar)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Accumulate losses
        train_loss += loss.item()
        recon_loss += bce.item()
        kl_loss += kld.item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': loss.item() / len(data),
            'bce': bce.item() / len(data),
            'kld': kld.item() / len(data)
        })
    
    # Calculate average losses
    num_samples = len(train_loader.dataset)
    avg_losses = {
        'total': train_loss / num_samples,
        'recon': recon_loss / num_samples,
        'kl': kl_loss / num_samples
    }
    
    return avg_losses


def test_epoch(model, test_loader, device):
    """
    Test the model on test dataset.
    
    Args:
        model: VAE model
        test_loader: Test data loader
        device: Device to test on
        
    Returns:
        dict: Average losses on test set
    """
    model.eval()
    test_loss = 0
    recon_loss = 0
    kl_loss = 0
    
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            recon_batch, mu, logvar = model(data)
            loss, bce, kld = vae_loss(recon_batch, data, mu, logvar)
            
            test_loss += loss.item()
            recon_loss += bce.item()
            kl_loss += kld.item()
    
    num_samples = len(test_loader.dataset)
    avg_losses = {
        'total': test_loss / num_samples,
        'recon': recon_loss / num_samples,
        'kl': kl_loss / num_samples
    }
    
    return avg_losses


def main(args):
    """Main training function."""
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create output directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Data loading
    print("Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    train_dataset = datasets.MNIST(
        args.data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        args.data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Initialize model
    print(f"\nInitializing VAE model with latent_dim={args.latent_dim}")
    model = VAE(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training history
    history = {
        'train_total': [],
        'train_recon': [],
        'train_kl': [],
        'test_total': [],
        'test_recon': [],
        'test_kl': []
    }
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    best_test_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_losses = train_epoch(model, train_loader, optimizer, device, epoch)
        
        # Test
        test_losses = test_epoch(model, test_loader, device)
        
        # Record history
        history['train_total'].append(train_losses['total'])
        history['train_recon'].append(train_losses['recon'])
        history['train_kl'].append(train_losses['kl'])
        history['test_total'].append(test_losses['total'])
        history['test_recon'].append(test_losses['recon'])
        history['test_kl'].append(test_losses['kl'])
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train Loss: {train_losses['total']:.4f} "
              f"(BCE: {train_losses['recon']:.4f}, KLD: {train_losses['kl']:.4f})")
        print(f"Test Loss:  {test_losses['total']:.4f} "
              f"(BCE: {test_losses['recon']:.4f}, KLD: {test_losses['kl']:.4f})")
        
        # Save best model
        if test_losses['total'] < best_test_loss:
            best_test_loss = test_losses['total']
            checkpoint_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, test_losses['total'], checkpoint_path)
        
        # Save checkpoint periodically
        if epoch % args.save_interval == 0:
            checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, test_losses['total'], checkpoint_path)
            
            # Generate visualizations
            print("Generating visualizations...")
            visualize_reconstruction(
                model, test_loader, device,
                save_path=os.path.join(args.output_dir, f'reconstruction_epoch_{epoch}.png')
            )
            visualize_generated_samples(
                model, device,
                save_path=os.path.join(args.output_dir, f'generated_epoch_{epoch}.png')
            )
            
            if args.latent_dim == 2:
                visualize_latent_space(
                    model, test_loader, device,
                    save_path=os.path.join(args.output_dir, f'latent_space_epoch_{epoch}.png')
                )
    
    # Final visualizations and save
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    
    # Save final model
    final_checkpoint_path = os.path.join(args.checkpoint_dir, 'final_model.pth')
    save_checkpoint(model, optimizer, args.epochs, test_losses['total'], final_checkpoint_path)
    
    # Plot training curves
    train_loss_history = {
        'total': history['train_total'],
        'recon': history['train_recon'],
        'kl': history['train_kl']
    }
    plot_training_curves(
        train_loss_history,
        save_path=os.path.join(args.output_dir, 'training_curves.png')
    )
    
    # Final visualizations
    print("\nGenerating final visualizations...")
    visualize_reconstruction(
        model, test_loader, device,
        save_path=os.path.join(args.output_dir, 'final_reconstruction.png')
    )
    visualize_generated_samples(
        model, device,
        save_path=os.path.join(args.output_dir, 'final_generated.png')
    )
    
    if args.latent_dim == 2:
        visualize_latent_space(
            model, test_loader, device,
            save_path=os.path.join(args.output_dir, 'final_latent_space.png')
        )
    
    print(f"\nAll outputs saved to: {args.output_dir}")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train VAE on MNIST')
    
    # Model parameters
    parser.add_argument('--latent_dim', type=int, default=20,
                        help='Dimension of latent space (default: 20)')
    parser.add_argument('--hidden_dim', type=int, default=400,
                        help='Dimension of hidden layers (default: 400)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training (default: 128)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Directory to store MNIST data (default: ./data)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    
    # Output parameters
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints (default: ./checkpoints)')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Directory to save outputs (default: ./outputs)')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Save checkpoint every N epochs (default: 10)')
    
    args = parser.parse_args()
    
    main(args)
