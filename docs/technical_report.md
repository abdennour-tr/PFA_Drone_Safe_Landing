# Technical Report: Emergency Drone Landing Zone Identification and Obstacle Avoidance

This report provides the detailed technical design, architecture, and validation analysis of the graduation project: 
**"Implementation and Deployment of an AI Model for Safe Landing Zone Identification and Obstacle Avoidance during Emergency Drone Landing in Real Conditions"**.

---

## 1. Introduction and Objectives

When a drone experiences a critical system failure or a battery depletion emergency, it must immediately locate a safe landing spot. Unplanned emergency landing requires:
1. **Real-time processing**: Immediate detection of obstacles and flat surfaces.
2. **Robust semantic scene understanding**: Classifying fine-grained terrain boundaries (e.g., distinguishing between a paved area, grass, pools, trees, and people).
3. **Safety Score Assessment**: Quantitative mapping of safe areas, penalizing proximity to moving obstacles (people, dogs) or high-risk areas (pools, roads).

Our system addresses these criteria using a deep-learning-based segmentation network combined with computer vision algorithms for geometric path extraction, deployed onto Edge-AI environments.

---

## 2. Neural Network Architecture

We implemented two primary architectures: **Attention U-Net** (our main model) and **U-Net++** (for nested-dense connection comparisons), using a pretrained **EfficientNet-B0** encoder.

### 2.1 Attention U-Net Block Diagram

```
Input Image (3xHxW)
       │
   [Encoder] ───────────────────────────────── (Stage 1 Skip) ──► [Attention Gate] ──► [Concat] ──► [Double Conv] ──► Output (24xHxW)
       │                                                               ▲                 ▲
   [Stage 2] ──────────── (Stage 2 Skip) ──► [Attention Gate] ──► [Concat]               │
       │                                         ▲                 ▲                   [Up]
   [Stage 3] ────── (Stage 3 Skip) ──► [AG] ──► [Concat]           │                     │
       │                                 ▲        ▲              [Up]                [Decoder 1]
   [Stage 4] ─ (Stage 4 Skip) ──► [AG] ──► [C]    │                │                     ▲
       │                           ▲        ▲   [Up]           [Decoder 2]               │
       ▼                           │        │     │                ▲                     │
   [Stage 5] ──────────────────── [Up] ──► [Decoder 3] ────────────┘                     │
(Bottleneck)                                                                             │
       │                                                                                 │
       └─────────────────────────────────── (Deep Supervision Head 4) ───────────────────┤
       │                                                                                 │
       └─────────────────────────────────── (Deep Supervision Head 3) ───────────────────┤
       │                                                                                 │
       └─────────────────────────────────── (Deep Supervision Head 2) ───────────────────┘
```

### 2.2 The Attention Gate Mechanism

Standard skip connections in U-Net often carry irrelevant background noise from the early encoder stages. The **Attention Gate (AG)** filters these feature maps by computing spatial attention coefficients $\alpha \in [0, 1]$ before concatenation:

$$\alpha = \sigma(\psi^T(\text{ReLU}(W_x^T x + W_g^T g + b_g)) + b_{\psi})$$

Where:
- $x$ is the fine-grained encoder feature map (skip connection).
- $g$ is the coarse gating signal from the decoder.
- $W_x, W_g$ are $1 \times 1$ convolutions.
- $\sigma$ is the Sigmoid activation mapping attention weights.

The skip connection is then scaled:
$$x_{\text{attended}} = x \times \alpha$$

### 2.3 Deep Supervision

To solve the vanishing gradient problem in deep networks, we attach auxiliary classification heads to intermediate decoder features. During training, the total loss is a weighted sum:

$$\mathcal{L}_{\text{total}} = 1.0 \times \mathcal{L}(\hat{y}, y) + 0.4 \times \mathcal{L}(\hat{y}_{\text{aux1}}, y) + 0.2 \times \mathcal{L}(\hat{y}_{\text{aux2}}, y) + 0.1 \times \mathcal{L}(\hat{y}_{\text{aux3}}, y)$$

---

## 3. Data Pipeline & Training Strategy

- **Dataset**: 400 images of size 6000x4000 pixels. The masks are RGB maps containing 24 classes.
- **Pre-processing**: We resize the images to 512x512 pixels. Vectorized lookup converts RGB colors to class indices $0\dots23$ in $\mathcal{O}(1)$ time per pixel.
- **Augmentation (Albumentations)**:
  - Spatial: Horizontal/Vertical Flips, Random Rotate 90, Shift-Scale-Rotate.
  - Color: Brightness/Contrast Jitter, Gaussian Blur, Gaussian Noise.
- **Loss Function**: Combined loss of multi-class Cross Entropy ($\mathcal{L}_{CE}$) and multi-class Dice Loss ($\mathcal{L}_{\text{Dice}}$) with equal weights:
  $$\mathcal{L}_{\text{base}} = 0.5 \times \mathcal{L}_{CE} + 0.5 \times \mathcal{L}_{\text{Dice}}$$

---

## 4. Drone Landing Zone Algorithm (Distance Transform)

The model predicts a segmentation mask. To identify the safest landing spot:

1. **Binarization**: Group classes into:
   - **Safe Surface**: `paved-area`, `grass`.
   - **Obstacles**: All other 22 classes (trees, people, cars, walls, water, pools).
2. **Distance Transform**: Run $\mathcal{D}(p) = \min_{q \in \text{Obstacles}} d(p, q)$ on the safe mask.
3. **Zone Center**: The pixel representing the local maximum is our landing zone:
   $$(x_{\text{landing}}, y_{\text{landing}}) = \arg\max \mathcal{D}(p)$$
4. **Zone Radius**: The value of the distance transform at this point represents the available clearance:
   $$R = \mathcal{D}(x_{\text{landing}}, y_{\text{landing}})$$
5. **Safety Score**:
   $$\text{SafeScore} = \text{Area}(\pi R^2) - \lambda \times \frac{\text{Diag}}{\mathcal{D}_{\text{critical}} + 1}$$
   Where $\mathcal{D}_{\text{critical}}$ is the distance to critical obstacles (people, cars, water) and $\lambda$ is a penalty scaling factor.

---

## 5. Model Optimization and Deployment

For Edge-AI deployment, latency is critical. We optimized the model via two strategies:
1. **Dynamic Quantization**: Converts FP32 weights to INT8. This provides a major speedup on Edge CPUs without needing CUDA.
2. **ONNX Export**: Serializes the PyTorch graph for ONNX Runtime CPU/GPU acceleration.
3. **TensorRT**: Engine compilation for NVIDIA Jetson platforms.

### 5.1 Benchmark Flowchart
```
  [PyTorch FP32 Model] ──────► [ONNX Export] ──────► [ONNX Runtime CPU]
           │                                                 ▲
           ▼                                                 │ (Compare FPS / Latency)
[Dynamic Quantization] ──► [PyTorch INT8 (CPU)] ─────────────┘
```
