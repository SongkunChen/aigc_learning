"""Utility functions for VAE training and visualization."""

import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import make_grid
import os


# Color constants for consistent plotting
PLOT_COLORS = {
    'total_loss': 'blue',
    'recon_loss': 'green',
    'kl_loss': 'red'
}


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: The model to save
        optimizer: The optimizer state to save
        epoch: Current epoch number
        loss: Current loss value
        filepath: Path to save the checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """
    Load model checkpoint.
    
    Args:
        model: The model to load weights into
        optimizer: The optimizer to load state into
        filepath: Path to the checkpoint file
        device: Device to load the model on
        
    Returns:
        tuple: (epoch, loss) from the checkpoint
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"Checkpoint loaded from {filepath}, epoch {epoch}, loss {loss:.4f}")
    return epoch, loss


def visualize_reconstruction(model, data_loader, device, num_images=8, save_path=None):
    """
    Visualize original images and their reconstructions.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader containing test data
        device: Device to run inference on
        num_images: Number of images to visualize
        save_path: Path to save the visualization (optional)
    """
    model.eval()
    with torch.no_grad():
        # Get a batch of images
        data, _ = next(iter(data_loader))
        data = data[:num_images].to(device)
        
        # Reconstruct images
        recon_batch, _, _ = model(data)
        
        # Move to CPU for visualization
        data = data.cpu()
        recon_batch = recon_batch.cpu()
        
        # Create comparison plot
        fig, axes = plt.subplots(2, num_images, figsize=(num_images * 2, 4))
        
        for i in range(num_images):
            # Original images
            axes[0, i].imshow(data[i].squeeze(), cmap='gray')
            axes[0, i].axis('off')
            if i == 0:
                axes[0, i].set_title('Original', fontsize=12)
            
            # Reconstructed images
            axes[1, i].imshow(recon_batch[i].view(28, 28), cmap='gray')
            axes[1, i].axis('off')
            if i == 0:
                axes[1, i].set_title('Reconstructed', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Reconstruction visualization saved to {save_path}")
        
        plt.close()


def visualize_generated_samples(model, device, num_samples=64, save_path=None):
    """
    Generate and visualize samples from the latent space.
    
    Args:
        model: Trained VAE model
        device: Device to run inference on
        num_samples: Number of samples to generate
        save_path: Path to save the visualization (optional)
    """
    model.eval()
    with torch.no_grad():
        # Generate samples
        samples = model.sample(num_samples, device)
        samples = samples.cpu()
        
        # Create grid of samples
        grid_size = int(np.sqrt(num_samples))
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
        
        for i in range(grid_size):
            for j in range(grid_size):
                idx = i * grid_size + j
                axes[i, j].imshow(samples[idx].view(28, 28), cmap='gray')
                axes[i, j].axis('off')
        
        plt.suptitle('Generated Samples from Latent Space', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Generated samples visualization saved to {save_path}")
        
        plt.close()


def visualize_latent_space(model, data_loader, device, save_path=None):
    """
    Visualize the 2D latent space (only works if latent_dim=2).
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader containing test data
        device: Device to run inference on
        save_path: Path to save the visualization (optional)
    """
    if model.latent_dim != 2:
        print("Latent space visualization only available for latent_dim=2")
        return
    
    model.eval()
    latents = []
    labels_list = []
    
    with torch.no_grad():
        for data, labels in data_loader:
            data = data.to(device)
            mu, _ = model.encode(data.view(-1, model.input_dim))
            latents.append(mu.cpu().numpy())
            labels_list.append(labels.numpy())
    
    latents = np.concatenate(latents, axis=0)
    labels_list = np.concatenate(labels_list, axis=0)
    
    # Plot latent space
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(latents[:, 0], latents[:, 1], c=labels_list, 
                         cmap='tab10', alpha=0.6, s=10)
    plt.colorbar(scatter, label='Digit')
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('VAE Latent Space Visualization')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Latent space visualization saved to {save_path}")
    
    plt.close()


def plot_training_curves(train_losses, save_path=None):
    """
    Plot training loss curves.
    
    Args:
        train_losses: Dictionary containing loss history
        save_path: Path to save the plot (optional)
    """
    epochs = range(1, len(train_losses['total']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Total loss
    axes[0].plot(epochs, train_losses['total'], 
                 f"{PLOT_COLORS['total_loss']}-", linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].grid(True, alpha=0.3)
    
    # Reconstruction loss
    axes[1].plot(epochs, train_losses['recon'], 
                 f"{PLOT_COLORS['recon_loss']}-", linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Reconstruction Loss (BCE)')
    axes[1].grid(True, alpha=0.3)
    
    # KL divergence
    axes[2].plot(epochs, train_losses['kl'], 
                 f"{PLOT_COLORS['kl_loss']}-", linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].set_title('KL Divergence')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.close()
