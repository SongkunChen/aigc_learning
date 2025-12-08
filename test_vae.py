"""
Test script to validate VAE implementation.

This script runs basic tests to ensure the VAE model works correctly.
"""

import torch
import numpy as np
from vae.models.vae_model import VAE, vae_loss


# Test constants
FLOAT_TOLERANCE = 1e-5  # Relative tolerance (rtol) for torch.isclose() comparisons


def test_model_initialization():
    """Test that model initializes correctly."""
    print("Testing model initialization...")
    
    model = VAE(input_dim=784, hidden_dim=400, latent_dim=20)
    
    assert model.input_dim == 784
    assert model.hidden_dim == 400
    assert model.latent_dim == 20
    
    # Check layers exist
    assert hasattr(model, 'fc1')
    assert hasattr(model, 'fc_mu')
    assert hasattr(model, 'fc_logvar')
    assert hasattr(model, 'fc3')
    assert hasattr(model, 'fc4')
    
    print("✓ Model initialization test passed")


def test_forward_pass():
    """Test forward pass with dummy data."""
    print("Testing forward pass...")
    
    model = VAE(input_dim=784, hidden_dim=400, latent_dim=20)
    batch_size = 16
    
    # Create dummy input
    x = torch.randn(batch_size, 1, 28, 28)
    
    # Forward pass
    recon_x, mu, logvar = model(x)
    
    # Check output shapes
    assert recon_x.shape == (batch_size, 784), f"Expected {(batch_size, 784)}, got {recon_x.shape}"
    assert mu.shape == (batch_size, 20), f"Expected {(batch_size, 20)}, got {mu.shape}"
    assert logvar.shape == (batch_size, 20), f"Expected {(batch_size, 20)}, got {logvar.shape}"
    
    # Check output range (sigmoid output should be [0, 1])
    assert (recon_x >= 0).all() and (recon_x <= 1).all(), "Reconstruction should be in [0, 1]"
    
    print("✓ Forward pass test passed")


def test_encode():
    """Test encoder."""
    print("Testing encoder...")
    
    model = VAE(latent_dim=20)
    batch_size = 8
    
    x = torch.randn(batch_size, 784)
    mu, logvar = model.encode(x)
    
    assert mu.shape == (batch_size, 20)
    assert logvar.shape == (batch_size, 20)
    
    print("✓ Encoder test passed")


def test_reparameterize():
    """Test reparameterization trick."""
    print("Testing reparameterization...")
    
    model = VAE(latent_dim=20)
    batch_size = 8
    
    mu = torch.randn(batch_size, 20)
    logvar = torch.randn(batch_size, 20)
    
    z = model.reparameterize(mu, logvar)
    
    assert z.shape == (batch_size, 20)
    
    # Test that it's stochastic (different calls should give different results)
    z1 = model.reparameterize(mu, logvar)
    z2 = model.reparameterize(mu, logvar)
    
    assert not torch.allclose(z1, z2), "Reparameterization should be stochastic"
    
    print("✓ Reparameterization test passed")


def test_decode():
    """Test decoder."""
    print("Testing decoder...")
    
    model = VAE(latent_dim=20)
    batch_size = 8
    
    z = torch.randn(batch_size, 20)
    recon_x = model.decode(z)
    
    assert recon_x.shape == (batch_size, 784)
    assert (recon_x >= 0).all() and (recon_x <= 1).all()
    
    print("✓ Decoder test passed")


def test_sample():
    """Test sampling new images."""
    print("Testing sample generation...")
    
    model = VAE(latent_dim=20)
    device = torch.device('cpu')
    
    num_samples = 10
    samples = model.sample(num_samples, device)
    
    assert samples.shape == (num_samples, 784)
    assert (samples >= 0).all() and (samples <= 1).all()
    
    print("✓ Sample generation test passed")


def test_loss_function():
    """Test VAE loss function."""
    print("Testing loss function...")
    
    batch_size = 16
    input_dim = 784
    
    # Create dummy data
    x = torch.rand(batch_size, input_dim)
    recon_x = torch.rand(batch_size, input_dim)
    mu = torch.randn(batch_size, 20)
    logvar = torch.randn(batch_size, 20)
    
    # Compute loss
    total_loss, bce, kld = vae_loss(recon_x, x, mu, logvar)
    
    # Check that losses are scalars
    assert total_loss.dim() == 0, "Total loss should be scalar"
    assert bce.dim() == 0, "BCE should be scalar"
    assert kld.dim() == 0, "KLD should be scalar"
    
    # Check that total loss is sum of components
    assert torch.isclose(total_loss, bce + kld, rtol=FLOAT_TOLERANCE)
    
    # Check that losses are non-negative
    assert total_loss >= 0
    assert bce >= 0
    
    print("✓ Loss function test passed")


def test_gradient_flow():
    """Test that gradients flow properly."""
    print("Testing gradient flow...")
    
    model = VAE(latent_dim=20)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    batch_size = 16
    x = torch.rand(batch_size, 1, 28, 28)
    
    # Forward pass
    recon_x, mu, logvar = model(x)
    loss, _, _ = vae_loss(recon_x, x, mu, logvar)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    
    # Check that gradients exist
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
    
    # Take optimizer step
    optimizer.step()
    
    print("✓ Gradient flow test passed")


def test_different_latent_dims():
    """Test model with different latent dimensions."""
    print("Testing different latent dimensions...")
    
    for latent_dim in [2, 10, 20, 50, 100]:
        model = VAE(latent_dim=latent_dim)
        x = torch.randn(8, 1, 28, 28)
        
        recon_x, mu, logvar = model(x)
        
        assert mu.shape[1] == latent_dim
        assert logvar.shape[1] == latent_dim
        
    print("✓ Different latent dimensions test passed")


def test_cuda_compatibility():
    """Test CUDA compatibility if available."""
    if not torch.cuda.is_available():
        print("⊘ CUDA not available, skipping GPU test")
        return
    
    print("Testing CUDA compatibility...")
    
    device = torch.device('cuda')
    model = VAE(latent_dim=20).to(device)
    
    batch_size = 16
    x = torch.randn(batch_size, 1, 28, 28).to(device)
    
    recon_x, mu, logvar = model(x)
    
    assert recon_x.is_cuda
    assert mu.is_cuda
    assert logvar.is_cuda
    
    print("✓ CUDA compatibility test passed")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("Running VAE Tests")
    print("="*60)
    print()
    
    tests = [
        test_model_initialization,
        test_forward_pass,
        test_encode,
        test_reparameterize,
        test_decode,
        test_sample,
        test_loss_function,
        test_gradient_flow,
        test_different_latent_dims,
        test_cuda_compatibility,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ Test failed: {test.__name__}")
            print(f"  Error: {str(e)}")
            failed += 1
        print()
    
    print("="*60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("="*60)
    
    if failed == 0:
        print("\n🎉 All tests passed!")
        return True
    else:
        print(f"\n⚠ {failed} test(s) failed")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
