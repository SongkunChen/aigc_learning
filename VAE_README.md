# Variational Autoencoder (VAE) - AIGC Learning Framework

This repository contains a comprehensive implementation of Variational Autoencoders (VAEs) for learning the fundamental concepts and workflow of AI-Generated Content (AIGC). The implementation is designed for educational purposes and is optimized for development on Ubuntu 22.04 with PyTorch and NVIDIA RTX 3090.

## 📚 Table of Contents

- [What is VAE?](#what-is-vae)
- [Theory and Concepts](#theory-and-concepts)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Understanding the Code](#understanding-the-code)
- [Examples](#examples)
- [Hardware Requirements](#hardware-requirements)

## 🧠 What is VAE?

A **Variational Autoencoder (VAE)** is a generative model that learns to encode data into a compressed latent representation and decode it back. Unlike standard autoencoders, VAEs learn a probabilistic mapping, making them powerful tools for:

- **Generating new samples**: Creating new data similar to training data
- **Learning meaningful representations**: Discovering underlying structure in data
- **Data compression**: Encoding data efficiently
- **Anomaly detection**: Identifying unusual patterns

VAEs are foundational to modern AIGC techniques and are precursors to more advanced models like:
- Diffusion Models (Stable Diffusion, DALL-E)
- Vector Quantized VAE (VQ-VAE)
- Variational Diffusion Models

## 📖 Theory and Concepts

### Key Components

1. **Encoder (Recognition Network)**
   - Maps input data `x` to latent distribution parameters: `μ (mu)` and `σ² (variance)`
   - Learns to compress data into a lower-dimensional representation
   - Formula: `q(z|x) = N(z; μ(x), σ²(x))`

2. **Latent Space**
   - A compressed representation of the input
   - Typically follows a standard normal distribution N(0, 1)
   - Enables smooth interpolation and generation

3. **Reparameterization Trick**
   - Allows gradients to flow through stochastic sampling
   - `z = μ + σ ⊙ ε`, where `ε ~ N(0, 1)`
   - Critical for training with backpropagation

4. **Decoder (Generative Network)**
   - Reconstructs data from latent representation
   - Learns the mapping: `p(x|z)`
   - Generates new samples when given random latent vectors

5. **Loss Function**
   - **Reconstruction Loss**: Binary Cross-Entropy (BCE) - how well we reconstruct input
   - **KL Divergence**: Regularizes latent space to be close to N(0, 1)
   - **Total Loss**: `L = BCE + KL_divergence`

### Mathematical Formulation

**Objective**: Maximize the Evidence Lower Bound (ELBO)

```
ELBO = E[log p(x|z)] - KL(q(z|x) || p(z))
     = Reconstruction Loss - KL Divergence
```

Where:
- `p(z) = N(0, I)` is the prior
- `q(z|x)` is the approximate posterior (encoder)
- `p(x|z)` is the likelihood (decoder)

## 🔧 Installation

### Prerequisites

- Ubuntu 22.04 (or similar Linux distribution)
- Python 3.8+
- NVIDIA GPU (RTX 3090 recommended)
- CUDA 11.8+ and cuDNN

### Setup Steps

1. **Clone the repository**
```bash
git clone https://github.com/SongkunChen/aigc_learning.git
cd aigc_learning
```

2. **Create a virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Verify CUDA availability**
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"}')"
```

## 🚀 Quick Start

### Train a VAE on MNIST

```bash
# Basic training (50 epochs)
python train.py --epochs 50 --batch_size 128 --latent_dim 20

# Training with 2D latent space (for visualization)
python train.py --epochs 50 --latent_dim 2

# Custom configuration
python train.py \
    --epochs 100 \
    --batch_size 256 \
    --latent_dim 32 \
    --hidden_dim 512 \
    --lr 0.001
```

### Generate New Samples

```bash
# Generate 100 new samples
python generate.py --mode generate --checkpoint checkpoints/best_model.pth --num_samples 100

# Reconstruct test images
python generate.py --mode reconstruct --checkpoint checkpoints/best_model.pth

# Interpolate between images
python generate.py --mode interpolate --checkpoint checkpoints/best_model.pth

# Explore latent manifold (only for 2D latent space)
python generate.py --mode manifold --checkpoint checkpoints/best_model.pth --latent_dim 2
```

## 📚 Usage

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--latent_dim` | 20 | Dimension of latent space |
| `--hidden_dim` | 400 | Dimension of hidden layers |
| `--epochs` | 50 | Number of training epochs |
| `--batch_size` | 128 | Batch size for training |
| `--lr` | 1e-3 | Learning rate |
| `--data_dir` | ./data | Directory for MNIST data |
| `--checkpoint_dir` | ./checkpoints | Directory to save checkpoints |
| `--output_dir` | ./outputs | Directory for visualizations |
| `--save_interval` | 10 | Save checkpoint every N epochs |

### Generation Arguments

| Argument | Description |
|----------|-------------|
| `--mode` | Mode: generate, reconstruct, interpolate, or manifold |
| `--checkpoint` | Path to trained model checkpoint (required) |
| `--num_samples` | Number of samples to generate (default: 64) |
| `--num_images` | Number of images to reconstruct (default: 10) |
| `--num_steps` | Number of interpolation steps (default: 10) |

## 📁 Project Structure

```
aigc_learning/
├── vae/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── vae_model.py          # Core VAE implementation
│   └── utils/
│       ├── __init__.py
│       └── visualization.py      # Visualization utilities
├── train.py                      # Training script
├── generate.py                   # Generation/inference script
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
├── README.md                     # This file
├── data/                         # MNIST dataset (auto-downloaded)
├── checkpoints/                  # Saved model checkpoints
└── outputs/                      # Generated visualizations
```

## 🔍 Understanding the Code

### 1. Model Architecture (`vae/models/vae_model.py`)

The VAE consists of:
- **Encoder**: Input (784) → Hidden (400) → μ and log σ² (20 each)
- **Decoder**: Latent (20) → Hidden (400) → Output (784)

```python
# Key methods:
- encode(x): Maps input to latent parameters (μ, log σ²)
- reparameterize(μ, log σ²): Samples z using reparameterization trick
- decode(z): Reconstructs input from latent code
- forward(x): Complete forward pass
- sample(n): Generates n new samples
```

### 2. Loss Function

```python
def vae_loss(recon_x, x, mu, logvar):
    # Reconstruction loss (BCE)
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL divergence
    KLD = -0.5 * sum(1 + log(σ²) - μ² - σ²)
    
    return BCE + KLD
```

### 3. Training Loop (`train.py`)

1. Load MNIST dataset
2. Initialize VAE model
3. For each epoch:
   - Forward pass through encoder and decoder
   - Compute loss (reconstruction + KL)
   - Backpropagate and update weights
   - Visualize results periodically
4. Save checkpoints and generate visualizations

### 4. Generation (`generate.py`)

Multiple modes:
- **Generate**: Sample random latent vectors and decode
- **Reconstruct**: Encode real images and decode them
- **Interpolate**: Smoothly transition between two latent codes
- **Manifold**: Visualize the entire 2D latent space (if latent_dim=2)

## 🎨 Examples

### Example 1: Basic Training

```bash
# Train with default settings
python train.py

# Output:
# - checkpoints/best_model.pth
# - outputs/final_reconstruction.png
# - outputs/final_generated.png
# - outputs/training_curves.png
```

### Example 2: 2D Latent Space Visualization

```bash
# Train with 2D latent space
python train.py --latent_dim 2 --epochs 50

# Visualize latent space
python generate.py --mode manifold --checkpoint checkpoints/best_model.pth --latent_dim 2

# This creates a grid showing what the decoder generates
# at different points in the 2D latent space
```

### Example 3: High-Capacity Model

```bash
# Train a larger model
python train.py \
    --latent_dim 64 \
    --hidden_dim 1024 \
    --epochs 100 \
    --batch_size 256
```

## 💻 Hardware Requirements

### Recommended Setup
- **OS**: Ubuntu 22.04 LTS
- **GPU**: NVIDIA RTX 3090 (24GB VRAM)
- **RAM**: 16GB+
- **Storage**: 10GB for data and outputs

### Performance Expectations
With RTX 3090:
- Training speed: ~1-2 seconds per epoch (MNIST, batch_size=128)
- Full training (50 epochs): ~2-3 minutes
- GPU memory usage: ~500MB-2GB (depending on batch size)

### CPU-Only Mode
The code also works on CPU (much slower):
```bash
# No special flags needed - automatically detects available device
python train.py --epochs 10  # Fewer epochs recommended for CPU
```

## 🎓 Learning Path

1. **Start Simple**: Train with default parameters
   ```bash
   python train.py --epochs 20
   ```

2. **Visualize Latent Space**: Use 2D latent space
   ```bash
   python train.py --latent_dim 2 --epochs 50
   python generate.py --mode manifold --checkpoint checkpoints/best_model.pth --latent_dim 2
   ```

3. **Experiment**: Try different architectures
   - Change latent dimensions (2, 10, 20, 50, 100)
   - Modify hidden layer sizes (200, 400, 800)
   - Adjust learning rates (1e-4, 1e-3, 1e-2)

4. **Generate**: Create new samples
   ```bash
   python generate.py --mode generate --checkpoint checkpoints/best_model.pth --num_samples 100
   ```

5. **Analyze**: Study the training curves and loss components
   - Look at `outputs/training_curves.png`
   - Compare reconstruction loss vs KL divergence
   - Understand the trade-off between the two terms

## 📊 Understanding the Outputs

### Training Outputs

1. **training_curves.png**: Shows loss evolution over epochs
   - Total loss = Reconstruction + KL divergence
   - Watch for convergence (decreasing loss)

2. **reconstruction_epoch_N.png**: Original vs reconstructed images
   - Top row: Original MNIST digits
   - Bottom row: VAE reconstructions
   - Good reconstructions indicate good learning

3. **generated_epoch_N.png**: Samples from latent space
   - Random samples showing what VAE has learned
   - Should look like realistic digits

4. **latent_space_epoch_N.png** (if latent_dim=2):
   - Scatter plot of encoded test images
   - Colors represent digit classes
   - Shows how VAE organizes the latent space

### Generation Outputs

1. **generated_samples.png**: New synthetic digits
2. **reconstructions.png**: Quality of reconstruction
3. **interpolation.png**: Smooth transitions between digits
4. **latent_manifold.png**: Full latent space exploration (2D only)

## 🔬 Key Concepts to Learn

### 1. Reparameterization Trick
- Why it's needed: Enables backpropagation through sampling
- How it works: `z = μ + σ ⊙ ε` where `ε ~ N(0,1)`
- Without it, we couldn't train with gradient descent

### 2. KL Divergence Regularization
- Forces latent distribution to be close to N(0,1)
- Enables smooth latent space for generation
- Trade-off with reconstruction quality

### 3. Latent Space Properties
- Continuous: Small changes in z → small changes in output
- Structured: Similar data points are close in latent space
- Generative: Random z values produce valid outputs

### 4. Loss Balancing
- Reconstruction loss wants perfect reconstructions
- KL divergence wants standard normal distribution
- VAE learns the optimal balance

## 🚧 Common Issues and Solutions

### Issue: "CUDA out of memory"
**Solution**: Reduce batch size
```bash
python train.py --batch_size 64
```

### Issue: Poor reconstructions
**Solutions**:
- Train for more epochs
- Increase hidden dimension
- Reduce latent dimension (less compression)

### Issue: KL divergence dominates
**Solution**: This is normal early in training. It should balance out. If not, you can add a weight to the KL term (β-VAE).

## 📚 Further Reading

- Original VAE Paper: [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- Tutorial: [Understanding VAEs](https://arxiv.org/abs/1606.05908)
- β-VAE: [Disentangled Representations](https://arxiv.org/abs/1804.03599)
- VQ-VAE: [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)

## 🤝 Contributing

This is an educational project. Feel free to:
- Experiment with different architectures
- Try other datasets
- Implement variants (β-VAE, VQ-VAE, etc.)
- Add new visualization tools

## 📝 License

This project is for educational purposes. Feel free to use and modify.

## 🙏 Acknowledgments

- MNIST dataset from Yann LeCun's website
- PyTorch team for the excellent framework
- VAE paper by Kingma and Welling

---

**Happy Learning! 🚀**

For questions or issues, please open an issue on GitHub.
