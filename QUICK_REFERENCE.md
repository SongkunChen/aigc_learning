# VAE Quick Reference Guide

## 🚀 Quick Commands

### Basic Training
```bash
# Install dependencies
pip install -r requirements.txt

# Quick demo (10 epochs)
python demo.py

# Full training (50 epochs)
python train.py --epochs 50

# Training with 2D latent space for visualization
python train.py --latent_dim 2 --epochs 50
```

### Generation
```bash
# Generate new samples
python generate.py --mode generate --checkpoint checkpoints/best_model.pth

# Reconstruct test images
python generate.py --mode reconstruct --checkpoint checkpoints/best_model.pth

# Interpolate between images
python generate.py --mode interpolate --checkpoint checkpoints/best_model.pth

# Visualize 2D latent manifold (requires latent_dim=2)
python generate.py --mode manifold --checkpoint checkpoints/best_model.pth --latent_dim 2
```

## 📊 Understanding Outputs

### During Training
- `checkpoints/best_model.pth` - Best model based on test loss
- `checkpoints/checkpoint_epoch_N.pth` - Periodic checkpoints
- `outputs/reconstruction_epoch_N.png` - Original vs reconstructed
- `outputs/generated_epoch_N.png` - Generated samples
- `outputs/training_curves.png` - Loss evolution

### Generated Files
- `demo_outputs/` - Quick demo results
- `outputs/` - Full training visualizations
- `data/` - MNIST dataset (auto-downloaded)

## 🎯 Learning Workflow

### Step 1: Run Demo (5 minutes)
```bash
python demo.py
# Check demo_outputs/ for results
```

### Step 2: Train with 2D Latent Space (10 minutes)
```bash
python train.py --latent_dim 2 --epochs 30
# Visualize how VAE organizes latent space
python generate.py --mode manifold --checkpoint checkpoints/best_model.pth --latent_dim 2
```

### Step 3: Full Training (20 minutes)
```bash
python train.py --latent_dim 20 --epochs 50
# Generate new samples
python generate.py --mode generate --checkpoint checkpoints/best_model.pth
```

### Step 4: Experiment
- Try different latent dimensions (2, 10, 20, 50, 100)
- Modify hidden layer size (200, 400, 800)
- Adjust learning rate (1e-4, 1e-3, 1e-2)

## 🔑 Key Concepts

### VAE Components
1. **Encoder**: x → (μ, log σ²)
2. **Reparameterization**: z = μ + σ ⊙ ε
3. **Decoder**: z → x'
4. **Loss**: BCE(x, x') + KL(q(z|x) || p(z))

### Loss Terms
- **Reconstruction Loss (BCE)**: How well we reconstruct the input
- **KL Divergence**: Regularizes latent space to be N(0,1)
- **Total Loss**: Sum of both terms

### Latent Space Properties
- **Continuous**: Small changes in z → small changes in output
- **Structured**: Similar data close together
- **Generative**: Random z → valid output

## ⚙️ Common Hyperparameters

### Model Size
```bash
# Small (fast training)
--hidden_dim 200 --latent_dim 10

# Medium (default)
--hidden_dim 400 --latent_dim 20

# Large (better quality)
--hidden_dim 800 --latent_dim 50
```

### Training Speed
```bash
# Fast testing
--epochs 10 --batch_size 256

# Balanced
--epochs 50 --batch_size 128

# Thorough
--epochs 100 --batch_size 64
```

## 🐛 Troubleshooting

### CUDA Out of Memory
```bash
python train.py --batch_size 64  # Reduce batch size
```

### Poor Reconstructions
- Train longer: `--epochs 100`
- Larger hidden: `--hidden_dim 800`
- Smaller latent: `--latent_dim 10`

### Import Errors
```bash
pip install -r requirements.txt
```

## 📈 Performance Tips

### For RTX 3090
```bash
# Optimal settings
python train.py \
    --batch_size 256 \
    --hidden_dim 512 \
    --latent_dim 32 \
    --num_workers 8 \
    --epochs 50
```

### For CPU
```bash
# Reduced settings
python train.py \
    --batch_size 64 \
    --epochs 10 \
    --num_workers 2
```

## 📚 Files Overview

### Core Implementation
- `vae/models/vae_model.py` - VAE architecture
- `vae/utils/visualization.py` - Visualization tools
- `train.py` - Training script
- `generate.py` - Generation script

### Documentation
- `README.md` - Project overview
- `VAE_README.md` - Detailed theory and guide
- `QUICK_REFERENCE.md` - This file
- `config.ini` - Configuration template

### Testing
- `demo.py` - Quick demo
- `test_vae.py` - Unit tests

## 🎓 Next Steps

1. ✓ Run demo.py to understand the workflow
2. ✓ Read VAE_README.md for theory
3. ✓ Train with different latent dimensions
4. ✓ Generate and visualize samples
5. ✓ Experiment with hyperparameters
6. → Read original VAE paper
7. → Implement variants (β-VAE, etc.)
8. → Try other datasets

## 💡 Code Examples

### Custom Training Loop
```python
from vae.models.vae_model import VAE, vae_loss
import torch

model = VAE(latent_dim=20)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training step
recon_x, mu, logvar = model(x)
loss, bce, kld = vae_loss(recon_x, x, mu, logvar)
loss.backward()
optimizer.step()
```

### Generate Samples
```python
model.eval()
with torch.no_grad():
    samples = model.sample(num_samples=10, device=device)
```

### Encode/Decode
```python
model.eval()
with torch.no_grad():
    mu, logvar = model.encode(x)
    z = model.reparameterize(mu, logvar)
    recon = model.decode(z)
```

---

**For detailed information, see [VAE_README.md](VAE_README.md)**
