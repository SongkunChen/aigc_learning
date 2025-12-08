# VAE Usage Examples

This file provides concrete examples of using the VAE framework.

## Installation

```bash
# Clone the repository
git clone https://github.com/SongkunChen/aigc_learning.git
cd aigc_learning

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate  # On Windows

# Install dependencies
pip install -r requirements.txt

# Verify installation
python validate.py
```

## Example 1: Quick Demo (Recommended for First-Time Users)

```bash
# Run a quick demo with 10 epochs
python demo.py
```

**Output:**
- `demo_outputs/demo_reconstruction.png` - Original vs reconstructed images
- `demo_outputs/demo_generated.png` - Generated samples
- `demo_outputs/demo_model.pth` - Trained model

**Time:** ~2-3 minutes on RTX 3090, ~10-15 minutes on CPU

## Example 2: Basic Training

```bash
# Train with default settings (50 epochs, latent_dim=20)
python train.py --epochs 50

# Monitor training progress in terminal
# Outputs will be saved every 10 epochs
```

**Key Outputs:**
- `checkpoints/best_model.pth` - Best model
- `outputs/final_reconstruction.png` - Quality check
- `outputs/final_generated.png` - Generated digits
- `outputs/training_curves.png` - Loss evolution

## Example 3: Visualizing Latent Space (2D)

```bash
# Train with 2D latent space
python train.py --latent_dim 2 --epochs 50

# Visualize the latent manifold
python generate.py --mode manifold \
    --checkpoint checkpoints/best_model.pth \
    --latent_dim 2
```

**What you'll see:**
- A grid showing what the VAE generates at different points in 2D space
- Smooth transitions between digit types
- Understanding of how VAE organizes latent space

## Example 4: High-Quality Training

```bash
# Train a larger model for better quality
python train.py \
    --latent_dim 64 \
    --hidden_dim 512 \
    --epochs 100 \
    --batch_size 256 \
    --lr 0.001
```

**When to use:**
- Research or production use
- When you need best possible quality
- When you have GPU available

## Example 5: Generate New Samples

```bash
# Generate 100 new digit samples
python generate.py \
    --mode generate \
    --checkpoint checkpoints/best_model.pth \
    --num_samples 100
```

**Output:** `outputs/generated_samples.png`

## Example 6: Reconstruction Quality Check

```bash
# See how well VAE reconstructs test images
python generate.py \
    --mode reconstruct \
    --checkpoint checkpoints/best_model.pth \
    --num_images 20
```

**Output:** `outputs/reconstructions.png`
- Top row: Original images
- Bottom row: Reconstructed images

## Example 7: Latent Space Interpolation

```bash
# Smoothly interpolate between two images
python generate.py \
    --mode interpolate \
    --checkpoint checkpoints/best_model.pth \
    --num_steps 10
```

**Output:** `outputs/interpolation.png`
- Shows smooth transition in latent space
- Demonstrates continuity of learned representation

## Example 8: Experiment with Different Latent Dimensions

```bash
# Train models with different latent dimensions
for dim in 2 10 20 50 100; do
    echo "Training with latent_dim=$dim"
    python train.py \
        --latent_dim $dim \
        --epochs 30 \
        --output_dir outputs/latent_$dim \
        --checkpoint_dir checkpoints/latent_$dim
done

# Compare the results
```

## Example 9: CPU Training (No GPU)

```bash
# Reduce batch size and epochs for CPU
python train.py \
    --epochs 10 \
    --batch_size 64 \
    --num_workers 2
```

**Note:** Much slower than GPU, but works fine for learning.

## Example 10: Custom Configuration

Create `my_config.ini`:
```ini
[model]
latent_dim = 32
hidden_dim = 512

[training]
epochs = 100
batch_size = 256
learning_rate = 0.0005
```

Then modify train.py to read this config (exercise for the reader!).

## Using in Python Scripts

### Example: Generate Samples Programmatically

```python
import torch
from vae.models.vae_model import VAE

# Load trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VAE(latent_dim=20).to(device)
checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Generate 10 new samples
with torch.no_grad():
    samples = model.sample(10, device)
    # samples shape: (10, 784)
    # Reshape to images: samples.view(10, 28, 28)
```

### Example: Encode Your Own Data

```python
import torch
from vae.models.vae_model import VAE
from PIL import Image
import numpy as np

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VAE(latent_dim=20).to(device)
checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load and preprocess your image
img = Image.open('my_digit.png').convert('L')
img = img.resize((28, 28))
img_array = np.array(img) / 255.0
img_tensor = torch.FloatTensor(img_array).view(1, 784).to(device)

# Encode to latent space
with torch.no_grad():
    mu, logvar = model.encode(img_tensor)
    print(f"Latent representation: {mu}")
    
    # Reconstruct
    recon = model.decode(mu)
    recon_img = recon.view(28, 28).cpu().numpy()
```

### Example: Interpolate Between Two Images

```python
import torch
import matplotlib.pyplot as plt
from vae.models.vae_model import VAE

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VAE(latent_dim=20).to(device)
checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Assume img1 and img2 are loaded images (tensors of shape [1, 784])
with torch.no_grad():
    mu1, _ = model.encode(img1)
    mu2, _ = model.encode(img2)
    
    # Interpolate
    steps = 10
    for i in range(steps):
        alpha = i / (steps - 1)
        z = (1 - alpha) * mu1 + alpha * mu2
        interpolated = model.decode(z)
        
        plt.subplot(1, steps, i+1)
        plt.imshow(interpolated.view(28, 28).cpu(), cmap='gray')
        plt.axis('off')
    
    plt.savefig('my_interpolation.png')
```

## Troubleshooting

### Issue: "No module named 'torch'"
**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: CUDA out of memory
**Solution:**
```bash
python train.py --batch_size 64
# or
python train.py --batch_size 32
```

### Issue: Reconstructions look blurry
This is expected! VAE reconstructions are often blurry because:
1. BCE loss encourages averaging
2. VAE trades perfect reconstruction for good latent space

**Solutions:**
- Train longer
- Increase model capacity (--hidden_dim 800)
- Use β-VAE (requires code modification)

### Issue: Training is slow
**CPU Training:**
- Use smaller batch size: --batch_size 32
- Reduce epochs: --epochs 10
- Use fewer workers: --num_workers 2

**GPU Training:**
- Increase batch size: --batch_size 256
- Use more workers: --num_workers 8

## Next Steps

1. **Experiment with hyperparameters**
   - Try latent_dim: 2, 10, 20, 50, 100
   - Try hidden_dim: 200, 400, 800
   - Try different learning rates

2. **Implement variants**
   - β-VAE (add β weight to KL term)
   - Conditional VAE (condition on digit class)
   - Convolutional VAE (use conv layers)

3. **Try other datasets**
   - Fashion-MNIST
   - CIFAR-10 (requires conv layers)
   - Your own dataset

4. **Study the theory**
   - Read VAE_README.md
   - Read original paper: https://arxiv.org/abs/1312.6114
   - Study the code in vae/models/vae_model.py

## Performance Benchmarks

**RTX 3090 (batch_size=128):**
- Training: ~1.5 sec/epoch
- 50 epochs: ~2 minutes
- Generation: <1 second

**CPU (Intel i7, batch_size=128):**
- Training: ~20 sec/epoch
- 50 epochs: ~17 minutes
- Generation: ~2 seconds

## Tips for Learning

1. **Start small**: Run demo.py first
2. **Visualize**: Use latent_dim=2 to see latent space
3. **Experiment**: Change one parameter at a time
4. **Read code**: The code is heavily commented
5. **Compare**: Train with different settings and compare
6. **Read theory**: Understand why VAE works

## Resources

- **Documentation**: VAE_README.md (theory and concepts)
- **Quick Reference**: QUICK_REFERENCE.md (commands)
- **This File**: Examples and code snippets
- **Code**: vae/ directory (implementation)
- **Paper**: [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)

---

Have fun learning! 🚀
