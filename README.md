# Robot Trajectron+ (RT+)

**An Enhanced Brain-Machine Interface Assistive Controller with User Input and Contextual Encoding**

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.0-red.svg)](https://pytorch.org/)

## Overview

**Robot Trajectron+ (RT+)** is a probabilistic trajectory prediction model designed for assistive robotics applications, particularly Brain-Machine Interface (BMI) controlled wheelchairs. Building upon [Robot Trajectron](https://arxiv.org/pdf/2402.02499.pdf) (ICRA 2024), RT+ introduces two critical enhancements:

1. **User Input Encoding**: Incorporates noisy user velocity commands (simulating EEG-based BMI signals) into the prediction framework
2. **Contextual Spatial Encoding**: Leverages 3D environmental context (walls, obstacles, goals) through advanced feature extraction methods

RT+ models the probability distribution of a robot's future trajectory conditioned on:

-   Past robot trajectory (position, velocity, acceleration)
-   Past user velocity commands
-   Spatial context from the environment

The model uses a Conditional Variational Autoencoder (CVAE) framework with discrete latent variables to capture multimodal trajectory distributions and diverse user intentions.

![RT+ Architecture](images/rtp_arch.png)

## Key Features

-   **Multi-Modal Trajectory Prediction**: Models multiple plausible futures using GMM-based output distributions
-   **Noise-Robust User Intent Modeling**: Trained on trajectories with simulated EEG noise (white, pink, Brownian)
-   **Flexible Context Encoding**: Supports multiple feature extractors (2D CNN, 3D CNN, Vision Transformer)
-   **Procedurally Generated Training Data**: Utilizes Binary Space Partitioning (BSP) for diverse indoor navigation scenarios
-   **Real-Time Prediction**: Efficient forward pass for online trajectory forecasting

## Architecture

### Model Components

RT+ predicts future robot velocities by modeling:

```
p(y | x, u, c) = Σ_z p_ψ(y | x, u, c, z) p_θ(z | x, u, c)
```

Where:

-   `x`: Robot history (position, velocity, acceleration) ∈ ℝ^(T_obs × 6)
-   `u`: User velocity history ∈ ℝ^(T_obs × 2)
-   `c`: Context features ∈ ℝ^(feature_dim)
-   `y`: Future robot velocities ∈ ℝ^(T_pred × 2)
-   `z`: Discrete latent variable encoding trajectory modes

### Network Architecture

1. **History Encoder**: LSTM processes robot state history
2. **Context Encoder**: CNN/ViT extracts spatial features from 3D occupancy grids
3. **Future Encoder** (training only): Bidirectional LSTM encodes ground truth futures
4. **Latent Variable**: Discrete CVAE with Bernoulli distribution over N×K modes
5. **Decoder**: GRU cell autoregressively generates GMM parameters for future velocities

### Context Encoding Options

-   **2D CNN** (default): Efficient spatial feature extraction from projected occupancy grids
-   **3D CNN**: Direct 3D volumetric processing preserving depth information
-   **Vision Transformer (ViT)**: Attention-based feature learning with mean/max pooling

## Performance

RT+ demonstrates significant improvements over baseline models across different noise conditions:

| Noise Type             | RT (ADE/FDE)  | RT + User (ADE/FDE) | **RT+ (ADE/FDE)** |
| ---------------------- | ------------- | ------------------- | ----------------- |
| White                  | 14.45 / 25.84 | 11.29 / 20.26       | **6.59 / 10.01**  |
| White & Pink           | 14.45 / 25.84 | 8.33 / 13.26        | **7.58 / 11.39**  |
| White & Brownian       | 14.45 / 25.84 | 12.17 / 21.05       | **10.73 / 18.48** |
| White, Pink & Brownian | 14.45 / 25.84 | 10.23 / 17.25       | **7.65 / 12.22**  |

### Context Encoder Comparison

| Method             | ADE      | FDE       |
| ------------------ | -------- | --------- |
| 2D CNN             | **7.65** | 12.22     |
| 3D CNN             | 11.41    | 20.48     |
| ViT (Max Pooling)  | 16.48    | 29.95     |
| ViT (Mean Pooling) | 7.25     | **11.83** |

_Results on multi-room navigation scenarios with white, pink & Brownian noise_

## Installation

### Requirements

```bash
Python >= 3.8
PyTorch >= 2.0.0
CUDA >= 11.7 (for GPU support)
```

### Dependencies

Install required packages:

```bash
pip install torch==2.0.0 torchvision==0.15.1
pip install numpy==1.24.4 matplotlib==3.7.2 seaborn==0.12.2
pip install scipy==1.10.1 scikit-learn==0.22.1
pip install opencv-python==4.8.0.74 tqdm==4.45.0
pip install tensorboardX vit-pytorch pybullet
```

### Environment Setup

```bash
# Clone the repository
git clone https://github.com/jadipas/RT.git
cd RT

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset

### Data Structure

Training data consists of trajectories collected from procedurally generated multi-room environments:

```
{
  "trajectories": [[[x1, y1, z1], [x2, y2, z2], ...]],
  "uinput": [[[vx1, vy1], [vx2, vy2], ...]],
  "walls": [[[wx1, wy1], [wx2, wy2], ...]],
  "goals": [[[gx1, gy1, gz1]]],
  "obstacles": [[[ox1, oy1], [ox2, oy2], ...]],
  "frequency": 10
}
```

### Data Generation

Maps are generated using **Binary Space Partitioning (BSP)**:

-   Creates realistic multi-room structures
-   Random start/goal positions
-   A\* pathfinding for expert trajectories
-   Trajectory smoothing via interpolation

![Generated Map 1](images/g_map1.png)
![Generated Map 2](images/g_map2.png)
![Generated Map 3](images/g_map3.png)

**User input modeling:**

```
U^t = (X^(t+1) - X^t) / Δt + ε
```

Where `ε` represents noise: white, pink, Brownian, or combinations thereof.

### Noise Simulation

-   **White Noise**: Uncorrelated Gaussian variability
-   **Pink Noise**: 1/f spectrum, models physiological drift
-   **Brownian Noise**: Random walk behavior, long-term correlations

## Usage

### Training

```bash
python main.py \
  --conf config/config.json \
  --data_path /path/to/training_data.json \
  --log_dir experiments/RT+/models \
  --train_epochs 250 \
  --batch_size 128 \
  --eval_every 10 \
  --device cuda:0
```

#### Key Arguments

-   `--conf`: Path to hyperparameter configuration (JSON)
-   `--data_path`: Path to training dataset (pickle format)
-   `--train_epochs`: Number of training epochs (default: 250)
-   `--batch_size`: Batch size for training (default: 128)
-   `--eval_every`: Evaluate on validation set every N epochs
-   `--k_eval`: Number of samples for evaluation (default: 25)
-   `--device`: Training device (`cuda:0` or `cpu`)

### Evaluation

```bash
python evaluate.py \
  --conf config/test_config.json \
  --data_path /path/to/test_data.json \
  --checkpoint /path/to/checkpoint.pth \
  --batch_size 256
```

Computes ADE (Average Displacement Error) and FDE (Final Displacement Error) metrics.

### Visualization

```bash
python visualization.py \
  --conf config/test_config.json \
  --data_path /path/to/test_data.json \
  --checkpoint /path/to/checkpoint.pth
```

Generates trajectory visualizations with:

-   Ground truth trajectories (black dashed)
-   Predicted trajectory samples (blue)
-   Context visualization (walls, obstacles, goals)

## Results and Examples

Example predictions and trajectory analyses:

![Example 1](images/exp1-1.png)
![Example 2](images/exp1-2.png)
![Example 3](images/exp1-3.png)
![Example 4](images/exp1-4.png)
![Example 5](images/exp1-5.png)
![Example 6](images/exp1-6.png)
![Example 7](images/exp1-7.png)
![Example 8](images/exp1-8.png)

![Data Visualization](images/data1.png)

### Inference Example

```python
import torch
from model.trajectron import Trajectron
import json

# Load model
with open('config/config.json', 'r') as f:
    hyperparams = json.load(f)

model = Trajectron(hyperparams, log_writer=None, device='cuda:0')
checkpoint = torch.load('path/to/checkpoint.pth')
model.model.load_state_dict(checkpoint['model_state_dict'])

# Prepare batch
batch = (first_history_index, x_t, y_t, x_st_t, y_st_t, cxt_t)

# Predict
predictions = model.predict(
    batch=batch,
    ph=12,  # prediction horizon
    num_samples=25,
    z_mode=True,  # use most likely latent mode
    gmm_mode=True  # use GMM mode (maximum likelihood)
)
```

## Configuration

### Hyperparameters

Key hyperparameters in `config/config.json`:

```json
{
    "prediction_horizon": 12,
    "minimum_history_length": 1,
    "maximum_history_length": 7,
    "enc_rnn_dim_history": 32,
    "enc_rnn_dim_future": 32,
    "dec_rnn_dim": 128,
    "N": 2,
    "K": 25,
    "GMM_components": 1,
    "kl_weight": 100.0,
    "kl_min": 0.1,
    "use_context": true,
    "encoder": "2Dcnn",
    "context_feature_dim": 32,
    "grid_size": 16,
    "resolution": 2
}
```

### Context Encoding Configuration

**2D CNN** (Recommended):

```json
{
    "encoder": "2Dcnn",
    "grid_size": 16,
    "resolution": 2
}
```

**3D CNN**:

```json
{
    "encoder": "3Dcnn",
    "grid_size": 16
}
```

**Vision Transformer**:

```json
{
    "encoder": "ViT",
    "grid_size": 16,
    "resolution": 2,
    "vit": {
        "patch_size": 2,
        "depth": 6,
        "heads": 8,
        "mlp_dim": 512
    }
}
```

## Project Structure

```
RT/
├── model/                      # Neural network models
│   ├── trajectron.py          # Main Trajectron wrapper
│   ├── mgcvae.py              # Multi-modal CVAE implementation
│   ├── discrete_latent.py     # Discrete latent variable
│   ├── gmm2d.py / gmm3d.py    # Gaussian Mixture Models
│   ├── dynamics.py            # Motion models
│   └── model_utils.py         # Training utilities
├── dataset/                    # Data processing
│   ├── preprocessing.py       # Data loading and augmentation
│   └── mapping.py             # Context grid projection
├── evaluation/                 # Evaluation metrics
│   └── evaluation.py          # ADE, FDE computation
├── config/                     # Configuration files
│   ├── config.json            # Training configurations
│   └── test_config.json       # Evaluation config
├── util/                       # Utility functions
│   ├── astar.py               # A* pathfinding
│   └── manip.py               # Trajectory manipulation
├── logs/                       # Training logs
├── maps_small/                 # Generated maps
├── main.py                     # Training script
├── evaluate.py                 # Evaluation script
├── visualization.py            # Visualization script
├── accuracy.py                 # PyBullet simulation accuracy test
└── README.md
```

## Evaluation Metrics

### Average Displacement Error (ADE)

Mean Euclidean distance between predicted and ground truth trajectories across all timesteps:

```
ADE = (1/T) Σ_{t=1}^T ||x_t - x̂_t||_2
```

### Final Displacement Error (FDE)

Euclidean distance at the final predicted timestep:

```
FDE = ||x_T - x̂_T||_2
```

Both metrics are computed over multiple samples (default: 25) and the minimum error is reported (best-of-K).

## Mathematical Formulation

RT+ models the trajectory distribution using a CVAE framework:

**Training Objective (ELBO):**

```
max_{θ,ψ,φ} E[log p_ψ(y|x,u,c,z)] - β·KL(q_φ(z|x,u,c,y) || p_θ(z|x,u,c))
```

**Prior and Posterior:**

-   p*θ(z|x,u,c): Bernoulli(B*θ), B_θ = MLP(h^T_obs; θ_m)
-   q*φ(z|x,u,c,y): Bernoulli(B*φ), B_φ = MLP([h^T_obs; h^+]; φ_m)

**Decoder Output:**

-   Future velocities modeled as GMMs with parameters (μ^t_c, Σ^t_c, α^t_c)
-   Autoregressive generation: [G^t, h^t] = LSTM([ŷ^(t-1), z, h^(t-1)]; ψ)

**Inference:**

```
z_best = argmax_z p_θ(z|x,u,c)
ŷ_ml = argmax p_ψ(y|x,u,c,z_best)
```

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{song2024robot,
  title={Robot Trajectron: Improving Assistive Robotics with Trajectory Prediction},
  author={Song, et al.},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2024}
}
```

## Related Projects

-   **Original Robot Trajectron**: [mousecpn/Robot-Trajectron](https://github.com/mousecpn/Robot-Trajectron)
-   **Traj100k Dataset**: [mousecpn/Traj100k-Dataset](https://github.com/mousecpn/Traj100k-Dataset)
-   **ROS Integration**: [mousecpn/RT_ws](https://github.com/mousecpn/RT_ws)

## Acknowledgments

This project builds upon:

-   **Trajectron++** by Ivanovic et al. (2020)
-   **Robot Trajectron** by Song et al. (ICRA 2024)
-   BSP map generation algorithms from procedural generation literature

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

**Note**: This implementation is designed for research purposes. For production deployment in assistive robotics applications, additional safety measures and comprehensive testing are required.
