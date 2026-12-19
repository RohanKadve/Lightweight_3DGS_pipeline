# Lightweight 3D Gaussian Splatting (3DGS) Pipeline

A modular, compute-efficient **3D Gaussian Splatting (3DGS)** pipeline built in Python and PyTorch, designed to run locally on standard laptops (Apple Silicon M1/M2/M3 MPS or CPU) without requiring an NVIDIA CUDA GPU.

This project combines **Convolutional Neural Networks (CNNs)** for automated environmental frame filtering, **CPU-based Structure-from-Motion (COLMAP)** for sparse 3D reconstruction, and **Explicit 3D Gaussian Splatting with Adaptive Density Control** for real-time interactive WebGL rendering.

## Key Features

* **Two-Stage Neural & Optimization Pipeline:**
  1. **CNN Frame Selector (`1_cnn_frame_selector.py`):** A lightweight 2-layer CNN (`Conv2d`, `ReLU`, `MaxPool2d`, `Linear`, `Sigmoid`) trained to score video frames on sharpness (Laplacian variance), lighting exposure, and texture (ORB features), automatically selecting the best 100 keyframes.
  2. **CPU Structure-from-Motion (`2_reconstruct_3d.py`):** Automates COLMAP (`feature_extractor`, `exhaustive_matcher`, `mapper`) purely on CPU, computes average camera pitch angles from quaternions, and removes floating noise via **k-NN Statistical Outlier Removal**.
  3. **3DGS Training & WebGL Viewer (`3_train_3dgs_and_plot.py`):** Initializes explicit 3D Gaussians from the sparse point cloud, optimizes them using differentiable alpha-blending (`Adam`, `L1Loss`, `MSELoss`), applies **Adaptive Density Control (Prune, Clone, Split)**, and exports a standard binary `.ply` rendered in real time via Three.js/WebGL.
* **Hardware-Friendly:** Capped at ~22,000 Gaussians with 0th-order Spherical Harmonics (DC color) to run smoothly within 16GB unified memory.
* **Scale-Invariant:** Automatic scene normalization (`[-1, 1]`) allows the exact same pipeline to reconstruct both handheld mobile phone scans and outdoor drone videos.

## Project Structure

```text
├── 1_cnn_frame_selector.py      # Step 1: CNN-based environmental frame filtering
├── 2_reconstruct_3d.py          # Step 2: CPU COLMAP SfM + k-NN outlier cleaning
├── 3_train_3dgs_and_plot.py     # Step 3: 3DGS training, Adaptive Density Control & WebGL viewer
├── requirements.txt             # Python dependencies
├── .gitignore                   # Excludes heavy video & temporary workspace files
├── assets/                      # Sample results, screenshots & loss graphs
│   ├── cnn_loss_graph.png
│   ├── step2_point_cloud.png
│   ├── 3dgs_training_graphs.png
│   └── 3dgs_viewer_output.png
└── README.md
```

## Prerequisites & Installation

1. **Install COLMAP** (for Step 2):
   * **macOS (Homebrew):** `brew install colmap`
   * **Ubuntu/Linux:** `sudo apt install colmap`

2. **Install Python Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

Place your input video (mobile or drone footage) at `input/test_video.mov`, then run the 3 scripts in order:

```bash
# 1. Extract and select the best 100 keyframes using the CNN
python 1_cnn_frame_selector.py

# 2. Reconstruct camera poses and cleaned sparse 3D point cloud (CPU-only)
python 2_reconstruct_3d.py

# 3. Train 3D Gaussians with Adaptive Density Control, plot graphs, and launch WebGL viewer
python 3_train_3dgs_and_plot.py
```

Once Step 3 finishes, your browser will automatically open the interactive 3DGS viewer at `http://localhost:8000/viewer.html`.

## Results & Validation

### 1. CNN Frame Quality Training Loss
![CNN Training Loss](assets/cnn_loss_graph.png)

### 2. Cleaned Sparse 3D Point Cloud (COLMAP + k-NN)
![Cleaned Sparse 3D Point Cloud](assets/step2_point_cloud.png)

### 3. 3DGS Training Performance (L1, MSE, RMSE, PSNR)
![3DGS Training Performance](assets/3dgs_training_graphs.png)

### 4. Interactive 3D Gaussian Splatting Output (WebGL)
![3DGS WebGL Output](assets/3dgs_viewer_output.png)

## Lightweight Laptop vs. Official CUDA 3DGS

| Parameter | Official 3DGS (CUDA) | This Pipeline (M1 Pro / CPU) |
| :--- | :--- | :--- |
| **Hardware** | NVIDIA RTX GPU (CUDA) | Apple Silicon (MPS) / Laptop CPU |
| **Input Frames** | 300+ DSLR Photos | 100 CNN-Selected Video Frames |
| **Gaussian Count** | 1,000,000 – 3,000,000+ | ~22,000 (Memory-Safe Cap) |
| **Training Resolution** | 1080p | 160 × 90 |
| **Spherical Harmonics** | 3rd-Order (48 params/splat) | 0th-Order DC (3 params/splat) |
| **Training Time** | 30–60+ mins | ~5–6 mins |

## Known Limitations & Future Work

* **Reflective / Textureless Surfaces:** Smooth, glossy surfaces (e.g., shiny white plastic) produce fewer SIFT keypoints during SfM, which can leave small sparse patches. Integrating a lightweight monocular depth estimator can help fill these regions.
* **Higher-Order Lighting:** Adding 1st- or 2nd-order Spherical Harmonics in future iterations will capture view-dependent specular highlights.