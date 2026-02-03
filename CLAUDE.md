# CLAUDE.md - AI Assistant Guide for audio-diffusion-pytorch

## Project Overview

**audio-diffusion-pytorch** is a fully-featured audio generation library built on PyTorch that implements diffusion models for audio synthesis. It provides modular, composable components for various audio generation tasks.

**Key Facts:**
- **Version:** 0.1.3 (Beta)
- **Author:** Flavio Schneider (archinetai)
- **License:** MIT
- **Python:** 3.6+
- **Repository:** https://github.com/archinetai/audio-diffusion-pytorch

### Supported Applications
- Unconditional audio generation
- Text-conditional audio generation (T5 embeddings)
- Diffusion-based upsampling (e.g., 3kHz → 48kHz)
- Diffusion vocoders (mel-spectrogram → waveform)
- Diffusion autoencoders (audio compression/reconstruction)
- Audio inpainting (fill masked portions of audio)

**Important:** No pre-trained models are provided. Configurations in examples are indicative and untested. See [Moûsai paper](https://arxiv.org/abs/2301.11757) for production configs.

---

## Codebase Structure

```
audio-diffusion-pytorch/
├── audio_diffusion_pytorch/     # Main package (~1,000 lines)
│   ├── __init__.py              # Public API exports
│   ├── diffusion.py             # Core diffusion algorithms (355 lines)
│   ├── models.py                # High-level model classes (251 lines)
│   ├── components.py            # U-Net architecture & plugins (237 lines)
│   └── utils.py                 # Utility functions (125 lines)
├── tests/
│   └── testcustomloss.py        # Custom loss function example
├── setup.py                     # Package configuration
├── .pre-commit-config.yaml      # Code quality hooks
├── .github/workflows/           # CI/CD (PyPI publishing)
└── README.md                    # Usage documentation with examples
```

---

## Module Architecture

### diffusion.py - Core Diffusion Algorithms

**Distributions:**
- `Distribution` - Abstract interface for noise distributions
- `UniformDistribution` - Uniform random sampling [vmin, vmax]

**Schedules:**
- `Schedule` - Abstract interface for diffusion schedules
- `LinearSchedule` - Linear interpolation from start to end values

**Diffusion Methods:**
- `Diffusion` - Base interface (nn.Module)
- `VDiffusion` - V-objective diffusion (velocity prediction instead of noise)
- `ARVDiffusion` - Autoregressive variant for variable-length sequences

**Samplers:**
- `Sampler` - Base interface
- `VSampler` - DDIM sampling with configurable num_steps (recommended: 10-100)
- `ARVSampler` - Autoregressive sampling for long sequences

**Inpainters:**
- `Inpainter` - Base interface
- `VInpainter` - Fill masked regions using resampling technique

### models.py - High-Level Model Classes

- `DiffusionModel` - Base orchestrator combining U-Net + diffusion + sampler
- `DiffusionAE` - Autoencoder with encoder injection at configurable depth
- `DiffusionUpsampler` - Low-res → high-res audio (uses `AppendChannelsPlugin`)
- `DiffusionVocoder` - Mel-spectrogram → waveform conversion
- `DiffusionAR` - Long-sequence autoregressive generation
- `EncoderBase` / `AdapterBase` - Abstract bases for custom encoders

### components.py - U-Net & Plugins

**U-Net Factory:**
- `UNetV0()` - Builds customizable U-Net (built on `a-unet` library)
  - Configurable: channels, factors, items, attention, cross-attention per layer
  - Supports: time conditioning, text conditioning, classifier-free guidance

**Plugins:**
- `LTPlugin` - Learned Transform (pre/post convolution)
- `AppendChannelsPlugin` - Concatenate conditioning channels to input
- `MelSpectrogram` - Waveform → mel-spectrogram conversion

### utils.py - Utilities

**Type Guards:** `exists()`, `iff()`, `is_sequence()`, `default()`
**Sequence Ops:** `to_list()`, `prod()`, `closest_power_2()`
**Kwargs Helpers:** `groupby()`, `prefix_dict()`, `group_dict_by_prefix()`
**DSP:** `resample()`, `downsample()`, `upsample()` (sinc interpolation)
**PyTorch:** `randn_like()` with generator support

---

## Public API (Exported from `__init__.py`)

```python
# Distributions & Schedules
from audio_diffusion_pytorch import Distribution, UniformDistribution
from audio_diffusion_pytorch import Schedule, LinearSchedule

# Diffusion Methods
from audio_diffusion_pytorch import Diffusion, VDiffusion

# Samplers & Inpainters
from audio_diffusion_pytorch import Sampler, VSampler, VInpainter

# Models
from audio_diffusion_pytorch import (
    DiffusionModel,
    DiffusionAE,
    DiffusionUpsampler,
    DiffusionVocoder,
    DiffusionAR,
    EncoderBase,
)

# Components
from audio_diffusion_pytorch import UNetV0, XUNet, LTPlugin, MelSpectrogram
```

---

## Development Workflow

### Installation

```bash
# From PyPI
pip install audio-diffusion-pytorch

# For development
git clone https://github.com/archinetai/audio-diffusion-pytorch
cd audio-diffusion-pytorch
pip install -e .
```

### Dependencies

**Core (required):**
```
torch>=1.6
torchaudio
tqdm
einops>=0.6
a-unet
data-science-types>=0.2
```

**Optional (for specific features):**
```
transformers          # Text conditioning (T5)
audio_encoders_pytorch  # DiffusionAE encoders
auraloss              # Audio-specific loss functions (e.g., MultiResolutionSTFTLoss)
```

### Pre-commit Hooks

The project uses pre-commit for code quality. Setup:

```bash
pip install pre-commit
pre-commit install
```

**Configured hooks:**
1. `black` - Code formatting (88 char line length, experimental string processing)
2. `isort` - Import sorting (black profile)
3. `flake8` - Linting (ignores E203, W503; F401 in `__init__.py`)
4. `mypy` - Type checking

### Running Pre-commit Manually

```bash
pre-commit run --all-files
```

### CI/CD

- **Trigger:** GitHub release publication
- **Action:** Build and publish to PyPI using token authentication
- **Workflow:** `.github/workflows/python-publish.yml`

---

## Code Style Conventions

### Formatting
- **Black** with 88-character line length
- **isort** with black profile
- No trailing whitespace, files end with newline

### Naming
- `snake_case` for functions, variables, parameters
- `PascalCase` for classes
- Type variables: single uppercase letters (`T`)

### Type Hints
- Full type annotations on all public functions
- Use `TypeGuard` from `typing_extensions` for type narrowing
- Use `Optional[T]` for nullable types

### Documentation
- Docstrings are minimal; code is self-documenting
- Complex logic has inline comments
- README.md contains usage examples

### Architecture Patterns
- **Factory Pattern:** `UNetV0()` creates U-Net variants
- **Plugin Pattern:** `LTPlugin`, `AppendChannelsPlugin` wrap networks
- **Strategy Pattern:** Pluggable diffusion methods, samplers, loss functions
- **Composition over Inheritance:** Models aggregate diffusion/sampler components
- **Abstract Base Classes:** `EncoderBase`, `AdapterBase` for extensibility

---

## Key Technical Details

### Audio Data Format
- Shape: `[batch_size, channels, length]`
- Example: `torch.randn(1, 2, 2**18)` for stereo audio with 262144 samples

### V-Diffusion Training
```python
# Forward pass computes loss automatically
loss = model(audio_waveform)
loss.backward()
```

### Sampling
```python
# Generate from noise
noise = torch.randn(1, 2, 2**18)
sample = model.sample(noise, num_steps=10)  # num_steps: 10-100 recommended
```

### Text Conditioning
```python
# Requires transformers library
model = DiffusionModel(
    use_text_conditioning=True,
    use_embedding_cfg=True,  # Classifier-free guidance
    embedding_max_length=64,
    embedding_features=768,  # T5-base
    cross_attentions=[0, 0, 0, 1, 1, 1, 1, 1, 1],
)

# Training with CFG masking
loss = model(audio, text=['description'], embedding_mask_proba=0.1)

# Sampling with CFG scale
sample = model.sample(noise, text=['description'], embedding_scale=5.0, num_steps=10)
```

### Custom Loss Functions
```python
from auraloss.freq import MultiResolutionSTFTLoss

model = DiffusionModel(
    loss_fn=MultiResolutionSTFTLoss(),  # Instead of default MSE
    ...
)
```

---

## Common Tasks

### Adding a New Diffusion Method
1. Create class inheriting from `Diffusion` in `diffusion.py`
2. Implement `forward()` for training loss computation
3. Create corresponding `Sampler` subclass
4. Export in `__init__.py`

### Adding a New Model Type
1. Create class inheriting from `DiffusionModel` in `models.py`
2. Override `forward()` for custom training logic
3. Override `sample()` for custom generation logic
4. Export in `__init__.py`

### Creating Custom Encoders (for DiffusionAE)
```python
class MyEncoder(EncoderBase):
    def __init__(self):
        super().__init__()
        self.out_channels = 32  # Required attribute
        self.downsample_factor = 64  # Required attribute
        # ... your encoder layers ...

    def forward(self, x, with_info=False):
        # Return (latent, info) if with_info else latent
        ...
```

---

## Testing

Currently example-based testing via `tests/testcustomloss.py`. No formal test framework.

```bash
# Run the custom loss example
cd tests
python testcustomloss.py
```

**Note:** Requires `audio_encoders_pytorch` and `auraloss` packages.

---

## Common Pitfalls

1. **Missing Dependencies:** Text conditioning requires `transformers`, DiffusionAE examples require `audio_encoders_pytorch`

2. **Shape Mismatches:** Ensure audio tensors are `[batch, channels, length]`, not `[batch, length, channels]`

3. **U-Net Configuration:** All sequence parameters (`channels`, `factors`, `items`, `attentions`, etc.) must have the same length

4. **Memory Issues:** Large batch sizes with attention layers can exhaust GPU memory; reduce batch size or attention layers

5. **Sampling Steps:** Too few steps (< 10) may produce low quality; too many (> 100) adds unnecessary compute

---

## References

The library implements techniques from these papers:
- **DDPM:** Denoising Diffusion Probabilistic Models (Ho et al., 2020)
- **DDIM:** Denoising Diffusion Implicit Models (Song et al., 2020)
- **V-Diffusion:** Progressive Distillation for Fast Sampling (Salimans & Ho, 2022)
- **Imagen:** Photorealistic Text-to-Image Diffusion Models (Saharia et al., 2022)
- **Moûsai:** Text-to-Music Generation (Schneider et al., 2023)
