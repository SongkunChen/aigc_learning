"""
Variational Autoencoder (VAE) Implementation

This module implements a VAE for learning the basic concepts of AIGC.
VAE learns to encode data into a latent space and decode it back, enabling
generation of new samples by sampling from the learned latent distribution.

Key Concepts:
1. Encoder: Maps input to latent distribution parameters (mu, logvar)
2. Decoder: Reconstructs input from latent representation
3. Reparameterization Trick: Enables backpropagation through stochastic sampling
4. Loss Function: Reconstruction loss + KL divergence regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    """
    Variational Autoencoder for MNIST dataset.
    
    Architecture:
    - Encoder: 784 -> 400 -> 2*latent_dim (mu and logvar)
    - Decoder: latent_dim -> 400 -> 784
    
    Args:
        input_dim (int): Dimension of input data (default: 784 for MNIST)
        hidden_dim (int): Dimension of hidden layers (default: 400)
        latent_dim (int): Dimension of latent space (default: 20)
    """
    
    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=20):
        super(VAE, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # Encoder layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder layers
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)
        
    def encode(self, x):
        """
        Encoder: Maps input to latent distribution parameters.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim)
            
        Returns:
            tuple: (mu, logvar) where
                mu: Mean of latent distribution
                logvar: Log variance of latent distribution
        """
        h = F.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = mu + eps * sigma
        
        This allows gradients to flow through the sampling operation.
        
        Args:
            mu (torch.Tensor): Mean of the latent distribution
            logvar (torch.Tensor): Log variance of the latent distribution
            
        Returns:
            torch.Tensor: Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """
        Decoder: Maps latent representation back to input space.
        
        Args:
            z (torch.Tensor): Latent representation
            
        Returns:
            torch.Tensor: Reconstructed input
        """
        h = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h))
    
    def forward(self, x):
        """
        Forward pass through VAE.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            tuple: (reconstructed_x, mu, logvar)
        """
        mu, logvar = self.encode(x.view(-1, self.input_dim))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
    
    def sample(self, num_samples, device):
        """
        Generate new samples from the latent space.
        
        Args:
            num_samples (int): Number of samples to generate
            device (torch.device): Device to generate samples on
            
        Returns:
            torch.Tensor: Generated samples
        """
        z = torch.randn(num_samples, self.latent_dim).to(device)
        samples = self.decode(z)
        return samples


def vae_loss(recon_x, x, mu, logvar):
    """
    VAE loss function: Reconstruction loss + KL divergence.
    
    The loss consists of two terms:
    1. Reconstruction loss: How well the decoder reconstructs the input
    2. KL divergence: Regularizes the latent space to be close to N(0, 1)
    
    Args:
        recon_x (torch.Tensor): Reconstructed input
        x (torch.Tensor): Original input
        mu (torch.Tensor): Mean of latent distribution
        logvar (torch.Tensor): Log variance of latent distribution
        
    Returns:
        tuple: (total_loss, reconstruction_loss, kl_divergence)
    """
    # Reconstruction loss (Binary Cross Entropy)
    # Measures how well we can reconstruct the input
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    
    # KL divergence loss
    # KL(N(mu, sigma) || N(0, 1))
    # = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return BCE + KLD, BCE, KLD
