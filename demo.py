"""
Quick demo script for VAE.

This script demonstrates the basic workflow of training and using a VAE
with minimal configuration. Ideal for quick testing and learning.

Usage:
    python demo.py
"""

import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

from vae.models.vae_model import VAE, vae_loss
from vae.utils.visualization import (
    visualize_reconstruction,
    visualize_generated_samples
)


def quick_train(epochs=10, batch_size=128, latent_dim=20):
    """Quick training demo with minimal epochs."""
    
    print("="*60)
    print("VAE Quick Demo - AIGC Learning")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n✓ Using device: {device}")
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    
    # Create directories
    os.makedirs('demo_outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Load data
    print(f"\n✓ Loading MNIST dataset...")
    transform = transforms.Compose([transforms.ToTensor()])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"✓ Training samples: {len(train_dataset)}")
    print(f"✓ Test samples: {len(test_dataset)}")
    
    # Initialize model
    print(f"\n✓ Initializing VAE (latent_dim={latent_dim})...")
    model = VAE(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    print(f"\n✓ Training for {epochs} epochs...")
    print("-"*60)
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            optimizer.zero_grad()
            
            recon_batch, mu, logvar = model(data)
            loss, bce, kld = vae_loss(recon_batch, data, mu, logvar)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_loss = train_loss / len(train_loader.dataset)
        print(f"Epoch {epoch:2d}/{epochs} - Loss: {avg_loss:.4f}")
    
    print("-"*60)
    print("✓ Training completed!")
    
    # Generate visualizations
    print("\n✓ Generating visualizations...")
    
    # Reconstructions
    visualize_reconstruction(
        model, test_loader, device,
        save_path='demo_outputs/demo_reconstruction.png'
    )
    
    # Generated samples
    visualize_generated_samples(
        model, device,
        save_path='demo_outputs/demo_generated.png'
    )
    
    print("✓ Visualizations saved to demo_outputs/")
    
    # Save model
    torch.save(model.state_dict(), 'demo_outputs/demo_model.pth')
    print("✓ Model saved to demo_outputs/demo_model.pth")
    
    print("\n" + "="*60)
    print("Demo completed successfully! 🎉")
    print("="*60)
    print("\nNext steps:")
    print("1. Check demo_outputs/ for generated images")
    print("2. Try full training: python train.py --epochs 50")
    print("3. Read VAE_README.md for detailed documentation")
    print("="*60)


if __name__ == '__main__':
    # Run quick demo with 10 epochs
    quick_train(epochs=10, batch_size=128, latent_dim=20)
