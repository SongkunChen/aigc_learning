# AIGC Learning - AI-Generated Content Frameworks

This repository contains reproductions of mature AIGC (AI-Generated Content) frameworks for educational purposes. The implementations are designed to help understand the fundamental concepts and workflows of generative AI models.

## 🎯 Overview

Educational implementations of foundational AIGC frameworks, optimized for:
- **Platform**: Ubuntu 22.04
- **Framework**: PyTorch 2.0+
- **Hardware**: NVIDIA RTX 3090 (or similar)

## 📚 Implemented Frameworks

### 1. Variational Autoencoder (VAE)

A comprehensive implementation of VAE for learning the basics of generative modeling.

**Features:**
- Complete VAE architecture with encoder-decoder structure
- Training pipeline with MNIST dataset
- Multiple generation modes (sampling, reconstruction, interpolation)
- Comprehensive visualizations and learning materials
- Well-documented code with theory explanations

**Quick Start:**
```bash
# Install dependencies
pip install -r requirements.txt

# Train VAE
python train.py --epochs 50 --latent_dim 20

# Generate samples
python generate.py --mode generate --checkpoint checkpoints/best_model.pth
```

📖 **[Full VAE Documentation](VAE_README.md)**

## 🛠️ Installation

```bash
# Clone repository
git clone https://github.com/SongkunChen/aigc_learning.git
cd aigc_learning

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 📁 Project Structure

```
aigc_learning/
├── vae/                    # VAE implementation
│   ├── models/            # Model architectures
│   └── utils/             # Utility functions
├── train.py               # Training script
├── generate.py            # Generation script
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── VAE_README.md         # Detailed VAE documentation
```

## 🎓 Learning Objectives

This repository helps you understand:

1. **Generative Models**: How AI creates new content
2. **Latent Space**: Compressed representations of data
3. **Training Pipelines**: End-to-end model training
4. **Loss Functions**: Balancing different objectives
5. **Sampling & Generation**: Creating new data from learned distributions

## 🔜 Future Frameworks

Planned implementations:
- [ ] Generative Adversarial Networks (GANs)
- [ ] Diffusion Models
- [ ] Vector Quantized VAE (VQ-VAE)
- [ ] Transformer-based Generators

## 💻 System Requirements

- **OS**: Ubuntu 22.04 LTS (or compatible Linux)
- **Python**: 3.8 or higher
- **GPU**: NVIDIA RTX 3090 recommended (24GB VRAM)
- **CUDA**: 11.8 or higher
- **RAM**: 16GB minimum

## 📖 Learning Resources

Each framework includes:
- Detailed theory and mathematical formulations
- Step-by-step implementation guides
- Comprehensive code documentation
- Visualization tools
- Example outputs
- Best practices and tips

## 🤝 Contributing

This is an educational project. Contributions are welcome:
- Bug fixes
- Documentation improvements
- New framework implementations
- Additional examples and tutorials

## 📝 License

Educational use. Feel free to learn, modify, and share.

## 🙏 Acknowledgments

- PyTorch team for the excellent deep learning framework
- Research papers and original authors of these methods
- Open-source community for inspiration and tools

---

**Happy Learning! 🚀**
