import os
import shutil
import subprocess
import time
import numpy as np
import open3d as o3d

# --- FOLDER PATHS ---
WORKSPACE = "workspace"
IMAGE_DIR = os.path.join(WORKSPACE, "images")
DB_PATH = os.path.join(WORKSPACE, "database.db")
SPARSE_DIR = os.path.join(WORKSPACE, "sparse")
TXT_DIR = os.path.join(WORKSPACE, "sparse_txt")
RAW_PLY = os.path.join(WORKSPACE, "point_cloud.ply")
CLEAN_PLY = os.path.join(WORKSPACE, "point_cloud_clean.ply")


def run_colmap(command, title):
    print(f"\n[{title}] Running...")
    start = time.time()
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print(f"Error in {title}:\n", result.stderr)
        raise RuntimeError(f"{title} failed")
    print(f"[{title}] Finished in {time.time() - start:.1f}s")


def get_best_model(folder):
    best_path = None
    best_size = 0
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        pts_file = os.path.join(path, "points3D.bin")
        if os.path.isdir(path) and os.path.exists(pts_file):
            size = os.path.getsize(pts_file)
            if size > best_size:
                best_size = size
                best_path = path
    return best_path


def get_average_camera_angle(images_txt):
    angles = []
    with open(images_txt, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

        # Quaternion to camera forward Y-component gives vertical pitch angle
        forward_y = 2 * (qy * qz - qx * qw)
        angle_deg = np.degrees(np.arcsin(np.clip(-forward_y, -1.0, 1.0)))
        angles.append(abs(angle_deg))

    avg_angle = np.mean(angles) if len(angles) > 0 else 0.0
    return len(angles), avg_angle


def reconstruct():
    if not os.path.exists(IMAGE_DIR) or len(os.listdir(IMAGE_DIR)) == 0:
        print("Error: No images found. Run 1_cnn_frame_selector.py first.")
        return

    for file_path in (DB_PATH, RAW_PLY, CLEAN_PLY):
        if os.path.exists(file_path):
            os.remove(file_path)
    for dir_path in (SPARSE_DIR, TXT_DIR):
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
        os.makedirs(dir_path, exist_ok=True)

    start_total = time.time()

    # Step 1: Extract SIFT features (8000 for sharp object/monument details, CPU-only)
    run_colmap([
        "colmap", "feature_extractor",
        "--database_path", DB_PATH,
        "--image_path", IMAGE_DIR,
        "--ImageReader.single_camera", "1",
        "--FeatureExtraction.use_gpu", "0",
        "--SiftExtraction.max_num_features", "8000"
    ], "1/4 Feature Extraction")

    # Step 2: Exhaustive Matching (connects full 360-degree orbits cleanly)
    run_colmap([
        "colmap", "exhaustive_matcher",
        "--database_path", DB_PATH,
        "--FeatureMatching.use_gpu", "0",
        "--SiftMatching.cpu_brute_force_matcher", "1"
    ], "2/4 Exhaustive Matching")

    # Step 3: Structure-from-Motion (Camera Poses + Sparse 3D Point Cloud)
    run_colmap([
        "colmap", "mapper",
        "--database_path", DB_PATH,
        "--image_path", IMAGE_DIR,
        "--output_path", SPARSE_DIR
    ], "3/4 Sparse 3D Mapping")

    best_model = get_best_model(SPARSE_DIR)
    if best_model is None:
        print("Error: Could not build 3D model. Try a slower video sweep.")
        return

    # Step 4: Export Sparse Point Cloud (.ply) and Camera Poses (.txt)
    run_colmap(["colmap", "model_converter", "--input_path", best_model, "--output_path", RAW_PLY, "--output_type", "PLY"], "4a/4 Export PLY")
    run_colmap(["colmap", "model_converter", "--input_path", best_model, "--output_path", TXT_DIR, "--output_type", "TXT"], "4b/4 Export TXT")

    # Clean floating noise using k-NN Statistical Outlier Removal (Machine Learning)
    pcd = o3d.io.read_point_cloud(RAW_PLY)
    _, keep_idx = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
    pcd_clean = pcd.select_by_index(keep_idx)
    o3d.io.write_point_cloud(CLEAN_PLY, pcd_clean)

    registered, avg_angle = get_average_camera_angle(os.path.join(TXT_DIR, "images.txt"))
    print("\n--- 3D RECONSTRUCTION REPORT ---")
    print(f"Registered Keyframes : {registered} / {len(os.listdir(IMAGE_DIR))}")
    print(f"Raw 3D Points        : {len(pcd.points)}")
    print(f"Clean 3D Points      : {len(pcd_clean.points)}")
    print(f"Avg Viewpoint Angle  : {avg_angle:.1f}°")
    print(f"Total CPU Time       : {time.time() - start_total:.1f}s")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Cleaned Sparse 3D Point Cloud", width=1280, height=720)
    vis.add_geometry(pcd_clean)
    opt = vis.get_render_option()
    opt.background_color = [0.1, 0.1, 0.1]
    opt.point_size = 3.0
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    reconstruct()