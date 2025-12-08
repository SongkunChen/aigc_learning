"""
Generation and inference script for trained VAE.

This script loads a trained VAE model and generates new samples
or reconstructs existing images.

Usage:
    # Generate new samples
    python generate.py --mode generate --num_samples 100 --checkpoint checkpoints/best_model.pth
    
    # Reconstruct test images
    python generate.py --mode reconstruct --checkpoint checkpoints/best_model.pth
    
    # Interpolate between two latent vectors
    python generate.py --mode interpolate --checkpoint checkpoints/best_model.pth
"""

import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from vae.models.vae_model import VAE
from vae.utils.visualization import load_checkpoint


def generate_samples(model, device, num_samples=100, save_path='generated_samples.png'):
    """
    Generate new samples from random latent vectors.
    
    Args:
        model: Trained VAE model
        device: Device to run on
        num_samples: Number of samples to generate
        save_path: Path to save generated images
    """
    print(f"Generating {num_samples} samples from latent space...")
    model.eval()
    
    with torch.no_grad():
        # Sample from standard normal distribution
        z = torch.randn(num_samples, model.latent_dim).to(device)
        samples = model.decode(z).cpu()
        
        # Create grid visualization
        grid_size = int(np.ceil(np.sqrt(num_samples)))
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
        
        # Ensure axes is always 2D array for consistent indexing
        if grid_size == 1:
            axes = np.array([[axes]])
        elif axes.ndim == 1:
            axes = axes.reshape(grid_size, 1)
        
        for i in range(grid_size):
            for j in range(grid_size):
                idx = i * grid_size + j
                ax = axes[i, j]
                
                if idx < num_samples:
                    ax.imshow(samples[idx].view(28, 28), cmap='gray')
                ax.axis('off')
        
        plt.suptitle('Generated Samples from VAE', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Generated samples saved to {save_path}")
        plt.close()


def reconstruct_images(model, device, data_loader, num_images=10, save_path='reconstructions.png'):
    """
    Reconstruct images from test set.
    
    Args:
        model: Trained VAE model
        device: Device to run on
        data_loader: Test data loader
        num_images: Number of images to reconstruct
        save_path: Path to save reconstruction comparison
    """
    print(f"Reconstructing {num_images} images...")
    model.eval()
    
    with torch.no_grad():
        data, _ = next(iter(data_loader))
        data = data[:num_images].to(device)
        
        # Encode and decode
        recon_batch, mu, logvar = model(data)
        
        # Move to CPU
        data = data.cpu()
        recon_batch = recon_batch.cpu()
        
        # Create comparison plot
        fig, axes = plt.subplots(2, num_images, figsize=(num_images * 2, 4))
        
        for i in range(num_images):
            # Original
            axes[0, i].imshow(data[i].squeeze(), cmap='gray')
            axes[0, i].axis('off')
            if i == 0:
                axes[0, i].set_title('Original', fontsize=12, pad=10)
            
            # Reconstruction
            axes[1, i].imshow(recon_batch[i].view(28, 28), cmap='gray')
            axes[1, i].axis('off')
            if i == 0:
                axes[1, i].set_title('Reconstructed', fontsize=12, pad=10)
        
        plt.suptitle('Image Reconstruction', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Reconstructions saved to {save_path}")
        plt.close()


def interpolate_latent(model, device, data_loader, num_steps=10, save_path='interpolation.png'):
    """
    Interpolate between two random samples in latent space.
    
    Args:
        model: Trained VAE model
        device: Device to run on
        data_loader: Data loader to get sample images
        num_steps: Number of interpolation steps
        save_path: Path to save interpolation visualization
    """
    print(f"Interpolating between two latent vectors with {num_steps} steps...")
    model.eval()
    
    with torch.no_grad():
        # Get two random images
        data, _ = next(iter(data_loader))
        img1 = data[0:1].to(device)
        img2 = data[1:2].to(device)
        
        # Encode to latent space
        mu1, _ = model.encode(img1.view(-1, 784))
        mu2, _ = model.encode(img2.view(-1, 784))
        
        # Interpolate
        alphas = np.linspace(0, 1, num_steps)
        interpolated = []
        
        for alpha in alphas:
            z = (1 - alpha) * mu1 + alpha * mu2
            decoded = model.decode(z)
            interpolated.append(decoded.cpu())
        
        # Visualize
        fig, axes = plt.subplots(1, num_steps + 2, figsize=((num_steps + 2) * 1.5, 2))
        
        # First image
        axes[0].imshow(img1.cpu().squeeze(), cmap='gray')
        axes[0].axis('off')
        axes[0].set_title('Start', fontsize=10)
        
        # Interpolated images
        for i, img in enumerate(interpolated):
            axes[i + 1].imshow(img.view(28, 28), cmap='gray')
            axes[i + 1].axis('off')
        
        # Last image
        axes[-1].imshow(img2.cpu().squeeze(), cmap='gray')
        axes[-1].axis('off')
        axes[-1].set_title('End', fontsize=10)
        
        plt.suptitle('Latent Space Interpolation', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Interpolation saved to {save_path}")
        plt.close()


def explore_latent_manifold(model, device, save_path='latent_manifold.png'):
    """
    Explore the latent manifold by decoding a grid of latent values.
    Only works for 2D latent space.
    
    Args:
        model: Trained VAE model
        device: Device to run on
        save_path: Path to save the manifold visualization
    """
    if model.latent_dim != 2:
        print("Latent manifold visualization only available for 2D latent space")
        return
    
    print("Exploring 2D latent manifold...")
    model.eval()
    
    n = 20  # Grid size
    digit_size = 28
    figure = np.zeros((digit_size * n, digit_size * n))
    
    # Create grid of latent values
    grid_x = np.linspace(-3, 3, n)
    grid_y = np.linspace(-3, 3, n)[::-1]
    
    with torch.no_grad():
        for i, yi in enumerate(grid_y):
            for j, xi in enumerate(grid_x):
                z_sample = torch.tensor([[xi, yi]], dtype=torch.float32).to(device)
                x_decoded = model.decode(z_sample)
                digit = x_decoded.cpu().view(digit_size, digit_size).numpy()
                figure[i * digit_size: (i + 1) * digit_size,
                       j * digit_size: (j + 1) * digit_size] = digit
    
    plt.figure(figsize=(12, 12))
    plt.imshow(figure, cmap='gray')
    plt.axis('off')
    plt.title('Latent Space Manifold (2D)', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Latent manifold saved to {save_path}")
    plt.close()


def main(args):
    """Main generation function."""
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = VAE(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters())
    load_checkpoint(model, optimizer, args.checkpoint, device)
    
    # Prepare data loader if needed
    if args.mode in ['reconstruct', 'interpolate']:
        print("Loading MNIST test data...")
        transform = transforms.Compose([transforms.ToTensor()])
        test_dataset = datasets.MNIST(
            args.data_dir,
            train=False,
            download=True,
            transform=transform
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=True
        )
    
    # Execute requested operation
    if args.mode == 'generate':
        save_path = os.path.join(args.output_dir, 'generated_samples.png')
        generate_samples(model, device, args.num_samples, save_path)
        
    elif args.mode == 'reconstruct':
        save_path = os.path.join(args.output_dir, 'reconstructions.png')
        reconstruct_images(model, device, test_loader, args.num_images, save_path)
        
    elif args.mode == 'interpolate':
        save_path = os.path.join(args.output_dir, 'interpolation.png')
        interpolate_latent(model, device, test_loader, args.num_steps, save_path)
        
    elif args.mode == 'manifold':
        save_path = os.path.join(args.output_dir, 'latent_manifold.png')
        explore_latent_manifold(model, device, save_path)
        
    else:
        print(f"Unknown mode: {args.mode}")
        return
    
    print("\nGeneration completed successfully!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate samples from trained VAE')
    
    # Mode selection
    parser.add_argument('--mode', type=str, required=True,
                        choices=['generate', 'reconstruct', 'interpolate', 'manifold'],
                        help='Generation mode: generate, reconstruct, interpolate, or manifold')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--latent_dim', type=int, default=20,
                        help='Latent dimension (must match trained model)')
    parser.add_argument('--hidden_dim', type=int, default=400,
                        help='Hidden dimension (must match trained model)')
    
    # Generation parameters
    parser.add_argument('--num_samples', type=int, default=64,
                        help='Number of samples to generate (for generate mode)')
    parser.add_argument('--num_images', type=int, default=10,
                        help='Number of images to reconstruct (for reconstruct mode)')
    parser.add_argument('--num_steps', type=int, default=10,
                        help='Number of interpolation steps (for interpolate mode)')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Directory containing MNIST data')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for data loading')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Directory to save generated outputs')
    
    args = parser.parse_args()
    
    main(args)
