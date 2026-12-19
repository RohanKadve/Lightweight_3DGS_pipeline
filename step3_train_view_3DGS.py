import os
import time
import math
import http.server
import socketserver
import webbrowser
import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- HYPERPARAMETERS ---
IMAGE_DIR = "workspace/images"
TXT_DIR = "workspace/sparse_txt"
CLEAN_PLY = "workspace/point_cloud_clean.ply"
OUT_3DGS = "workspace/custom_3dgs_model.ply"
OUT_COMP = "workspace/comparison_gt_vs_pred.png"
OUT_GRAPH = "workspace/3dgs_training_graphs.png"
HTML_FILE = "viewer.html"
PORT = 8000

RENDER_W = 160
RENDER_H = 90
EPOCHS = 200              # Faster training (~5-6 mins on M1 Pro)
LEARNING_RATE = 0.01      # Color/scale/opacity learning rate
POS_LR = 0.0003           # Tiny position LR keeps the 3D bottle shape locked
INIT_MAX_POINTS = 18000   # Keep more of your clean COLMAP points
MAX_GAUSSIANS = 22000     # Memory cap for 16GB M1 Pro

# Step 6: Adaptive Density Control Settings
DENSIFY_EVERY = 50        # Clone/Split/Prune every 50 epochs
DENSIFY_STOP = 150        # Stop adding Gaussians near end so colors settle
GRAD_THRESHOLD = 0.0002   # High gradient = needs more detail
SPLIT_SCALE_THRESH = 0.02 # Big Gaussians split; small Gaussians clone
PRUNE_OPACITY = 0.08      # Remove transparent/sky noise


# ============================================================
# EXPLICIT 3D GAUSSIAN SPLATTING MODEL (STEPS 4, 5, 7, 8)
# ============================================================
class Basic3DGSModel(nn.Module):
    def __init__(self, init_pts, init_cols, init_scales):
        super().__init__()
        # Step 4: Initialize Explicit 3D Gaussians at SfM Point Cloud
        self.pos = nn.Parameter(torch.tensor(init_pts, dtype=torch.float32))
        self.log_scales = nn.Parameter(torch.tensor(np.log(init_scales), dtype=torch.float32))
        self.logit_opacities = nn.Parameter(torch.full((len(init_pts),), 1.5, dtype=torch.float32))

        # Step 7: Spherical Harmonics (0th-order DC base color for low compute overhead)
        C0 = 0.28209479177387814
        sh_dc = (np.clip(init_cols, 0.0, 1.0) - 0.5) / C0
        self.sh_dc = nn.Parameter(torch.tensor(sh_dc, dtype=torch.float32))

    def get_properties(self):
        scales = torch.exp(torch.clamp(self.log_scales, -6.0, -3.5))
        opacities = torch.sigmoid(self.logit_opacities)
        colors = torch.clamp(self.sh_dc * 0.28209479177387814 + 0.5, 0.0, 1.0)
        return self.pos, scales, opacities, colors

    # Step 8: Project 3D Gaussians to 2D Image Plane & Alpha Blend
    def forward(self, R, t, fx, fy, cx, cy, H, W, chunk=64):
        device = self.pos.device
        means, scales, opacities, colors = self.get_properties()

        p_cam = means @ R.T + t
        z = p_cam[:, 2]
        valid = z > 0.1
        if valid.sum() == 0:
            return torch.zeros((H, W, 3), device=device), scales

        p_cam, z = p_cam[valid], z[valid]
        scales_v, op_v, col_v = scales[valid], opacities[valid], colors[valid]

        u = fx * (p_cam[:, 0] / z) + cx
        v = fy * (p_cam[:, 1] / z) + cy
        in_view = (u >= -10) & (u <= W + 10) & (v >= -10) & (v <= H + 10)
        if in_view.sum() == 0:
            return torch.zeros((H, W, 3), device=device), scales

        u, v, z = u[in_view], v[in_view], z[in_view]
        scales_v, op_v, col_v = scales_v[in_view], op_v[in_view], col_v[in_view]
        sigma = torch.clamp((scales_v * fx) / z, min=0.5, max=3.5)

        order = torch.argsort(z)
        u, v, sigma, op_v, col_v = u[order], v[order], sigma[order], op_v[order], col_v[order]

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij"
        )
        img = torch.zeros((H, W, 3), device=device)
        T = torch.ones((H, W), device=device)

        for start in range(0, len(u), chunk):
            end = min(start + chunk, len(u))
            du = xx.unsqueeze(0) - u[start:end, None, None]
            dv = yy.unsqueeze(0) - v[start:end, None, None]
            sig = sigma[start:end, None, None]

            alpha = torch.clamp(op_v[start:end, None, None] * torch.exp(-0.5 * (du*du + dv*dv) / (sig*sig + 1e-6)), 0.0, 0.99)
            cT = torch.cumprod(1.0 - alpha + 1e-6, dim=0)
            cT_shift = torch.cat([torch.ones((1, H, W), device=device), cT[:-1]], dim=0)
            w = (T.unsqueeze(0) * cT_shift) * alpha
            img = img + torch.einsum("chw,cd->hwd", w, col_v[start:end])
            T = T * cT[-1]

        return img, scales


# ============================================================
# STEP 6: ADAPTIVE DENSITY CONTROL (PRUNE, CLONE, SPLIT)
# ============================================================
@torch.no_grad()
def adaptive_density_control(model, avg_grad_norm):
    pos = model.pos.data
    log_s = model.log_scales.data
    logit_op = model.logit_opacities.data
    sh_dc = model.sh_dc.data

    scales = torch.exp(torch.clamp(log_s, -6.0, -3.5))
    opacities = torch.sigmoid(logit_op)

    # 1. PRUNE: Remove transparent/low-detail Gaussians
    keep_mask = opacities > PRUNE_OPACITY
    pos, log_s, logit_op, sh_dc = pos[keep_mask], log_s[keep_mask], logit_op[keep_mask], sh_dc[keep_mask]
    scales, grad = scales[keep_mask], avg_grad_norm[keep_mask]
    pruned_count = int((~keep_mask).sum().item())

    # 2. CLONE & SPLIT: Add detail where gradient error is high
    high_grad = grad > GRAD_THRESHOLD
    clone_mask = high_grad & (scales <= SPLIT_SCALE_THRESH)
    split_mask = high_grad & (scales > SPLIT_SCALE_THRESH)

    room_left = max(0, MAX_GAUSSIANS - len(pos))
    added_count = 0
    new_pos, new_log_s, new_op, new_sh = [], [], [], []

    # CLONE small high-gradient Gaussians
    if clone_mask.sum() > 0 and room_left > 0:
        idx = torch.where(clone_mask)[0][:room_left // 2]
        offset = torch.randn_like(pos[idx]) * scales[idx].unsqueeze(1) * 0.5
        new_pos.append(pos[idx] + offset)
        new_log_s.append(log_s[idx])
        new_op.append(logit_op[idx])
        new_sh.append(sh_dc[idx])
        added_count += len(idx)

    # SPLIT big high-gradient Gaussians into 2 smaller ones
    if split_mask.sum() > 0 and (room_left - added_count) > 0:
        idx = torch.where(split_mask)[0][:(room_left - added_count)]
        offset = torch.randn_like(pos[idx]) * scales[idx].unsqueeze(1) * 0.5
        smaller_log_s = log_s[idx] - math.log(1.6)
        log_s[idx] = smaller_log_s
        pos[idx] = pos[idx] - offset
        new_pos.append(pos[idx] + 2.0 * offset)
        new_log_s.append(smaller_log_s)
        new_op.append(logit_op[idx])
        new_sh.append(sh_dc[idx])
        added_count += len(idx)

    if new_pos:
        pos = torch.cat([pos] + new_pos, dim=0)
        log_s = torch.cat([log_s] + new_log_s, dim=0)
        logit_op = torch.cat([logit_op] + new_op, dim=0)
        sh_dc = torch.cat([sh_dc] + new_sh, dim=0)

    model.pos = nn.Parameter(pos)
    model.log_scales = nn.Parameter(log_s)
    model.logit_opacities = nn.Parameter(logit_op)
    model.sh_dc = nn.Parameter(sh_dc)

    print(f"  [Adaptive Density Control] Pruned: {pruned_count} | Added: +{added_count} | Total: {len(pos)}")
    return model


def build_optimizer(model):
    return torch.optim.Adam([
        {"params": [model.pos], "lr": POS_LR},
        {"params": [model.sh_dc, model.log_scales, model.logit_opacities], "lr": LEARNING_RATE}
    ])


def load_views(center, scale):
    cameras = {}
    with open(os.path.join(TXT_DIR, "cameras.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            params = list(map(float, p[4:]))
            is_simple = p[1] in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL")
            fx = params[0]
            fy = params[0] if is_simple else params[1]
            cx = params[1] if is_simple else params[2]
            cy = params[2] if is_simple else params[3]
            cameras[int(p[0])] = (int(p[2]), int(p[3]), fx, fy, cx, cy)

    views = []
    with open(os.path.join(TXT_DIR, "images.txt")) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    for i in range(0, len(lines), 2):
        p = lines[i].split()
        qw, qx, qy, qz = map(float, p[1:5])
        t = np.array(list(map(float, p[5:8])), dtype=np.float32)
        img_path = os.path.join(IMAGE_DIR, p[9])
        if not os.path.exists(img_path):
            continue

        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx**2 + qy**2)]
        ], dtype=np.float32)
        t_norm = (R @ center + t) / scale

        ow, oh, fx, fy, cx, cy = cameras[int(p[8])]
        sx, sy = RENDER_W / ow, RENDER_H / oh
        img = cv2.cvtColor(cv2.resize(cv2.imread(img_path), (RENDER_W, RENDER_H)), cv2.COLOR_BGR2RGB)
        views.append({"R": R, "t": t_norm, "fx": fx*sx, "fy": fy*sy, "cx": cx*sx, "cy": cy*sy, "img": img.astype(np.float32)/255.0})
    return views


def save_flat_3dgs_ply(path, pts, colors, opacities):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=15))
    normals = np.asarray(pcd.normals, dtype=np.float32)
    normals /= (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
    nn_dists = np.asarray(pcd.compute_nearest_neighbor_distance(), dtype=np.float32)

    w = 1.0 + normals[:, 2]
    qx, qy, qz = -normals[:, 1], normals[:, 0], np.zeros_like(w)
    flip = w < 1e-4
    w[flip], qx[flip], qy[flip] = 0.0, 1.0, 0.0
    q_len = np.sqrt(w*w + qx*qx + qy*qy + qz*qz) + 1e-8

    # Smooth, balanced disks (no giant blobs and no spiky needles)
    log_wide = np.log(np.clip(nn_dists * 0.65, 0.005, 0.016))
    log_thin = log_wide - 1.2
    f_dc = (np.clip(colors, 0.0, 1.0) - 0.5) / 0.28209479177387814
    op_clip = np.clip(opacities, 1e-4, 1.0 - 1e-4)
    op_logit = np.clip(np.log(op_clip / (1.0 - op_clip)) + 0.4, -2.0, 3.5)

    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"), ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])
    data = np.zeros(len(pts), dtype=dtype)
    data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    data["f_dc_0"], data["f_dc_1"], data["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    data["opacity"] = op_logit
    data["scale_0"], data["scale_1"], data["scale_2"] = log_wide, log_wide, log_thin
    data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"] = w/q_len, qx/q_len, qy/q_len, qz/q_len

    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def save_training_graphs(l1_hist, mse_hist, rmse_hist, psnr_hist):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    axs[0, 0].plot(l1_hist, color="tab:blue"); axs[0, 0].set_title("L1 Loss (MAE)"); axs[0, 0].grid(True)
    axs[0, 1].plot(mse_hist, color="tab:red"); axs[0, 1].set_title("L2 Loss (MSE)"); axs[0, 1].grid(True)
    axs[1, 0].plot(rmse_hist, color="tab:purple"); axs[1, 0].set_title("RMSE"); axs[1, 0].grid(True)
    axs[1, 1].plot(psnr_hist, color="tab:green"); axs[1, 1].set_title("PSNR (dB - Higher is Better)"); axs[1, 1].grid(True)
    for ax in axs.flat:
        ax.set_xlabel("Epoch")
    plt.suptitle("3DGS Training Performance (With Adaptive Density Control)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT_GRAPH, dpi=150)
    plt.close()


def open_viewer():
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>3DGS Preview</title>
<style>body{margin:0;overflow:hidden;background:#141414;font-family:sans-serif}
#hud{position:fixed;top:12px;left:12px;color:#fff;background:rgba(0,0,0,.6);padding:8px 12px;border-radius:6px;font-size:13px;z-index:10}</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","@mkkellogg/gaussian-splats-3d":"https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.6/build/gaussian-splats-3d.module.js"}}</script>
</head><body><div id="hud"><b>Left-Drag:</b> Orbit | <b>Right-Drag:</b> Pan | <b>Scroll:</b> Zoom</div>
<script type="module">import * as G from '@mkkellogg/gaussian-splats-3d';
const v=new G.Viewer({cameraUp:[0,-1,0],initialCameraPosition:[0,-1,-3],initialCameraLookAt:[0,0,0],sharedMemoryForWorkers:false});
v.addSplatScene('workspace/custom_3dgs_model.ply',{splatAlphaRemovalThreshold:5}).then(()=>v.start());</script></body></html>"""
    with open(HTML_FILE, "w") as f:
        f.write(html)
    print(f"\nServing 3DGS Preview at http://localhost:{PORT}/{HTML_FILE} (Ctrl+C to stop)")
    webbrowser.open(f"http://localhost:{PORT}/{HTML_FILE}")
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), http.server.SimpleHTTPRequestHandler) as httpd:
        httpd.serve_forever()


def main():
    if not os.path.exists(CLEAN_PLY):
        print("Error: Run 2_reconstruct_3d.py first.")
        return

    pcd = o3d.io.read_point_cloud(CLEAN_PLY)
    pts = np.asarray(pcd.points, dtype=np.float32)
    cols = np.asarray(pcd.colors, dtype=np.float32)

    # Automatic Scene Normalization (works for BOTH phone & drone videos)
    center = np.median(pts, axis=0).astype(np.float32)
    scale = max(float(np.percentile(np.linalg.norm(pts - center, axis=1), 95)), 1e-5)
    pts = (pts - center) / scale

    if len(pts) > INIT_MAX_POINTS:
        idx = np.random.choice(len(pts), INIT_MAX_POINTS, replace=False)
        pts, cols = pts[idx], cols[idx]

    sub = o3d.geometry.PointCloud()
    sub.points = o3d.utility.Vector3dVector(pts)
    init_scales = np.clip(np.asarray(sub.compute_nearest_neighbor_distance(), dtype=np.float32) * 0.35, 0.004, 0.025)

    views = load_views(center, scale)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = Basic3DGSModel(pts, cols, init_scales).to(device)
    optimizer = build_optimizer(model)

    l1_fn, mse_fn = nn.L1Loss(), nn.MSELoss()
    l1_hist, mse_hist, rmse_hist, psnr_hist = [], [], [], []
    grad_accum = torch.zeros(len(pts), device=device)
    grad_steps = 0

    print(f"Training 3DGS with Adaptive Density Control on {device} | Start Points: {len(pts)}")
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        v = views[np.random.randint(0, len(views))]
        R = torch.tensor(v["R"], device=device)
        t = torch.tensor(v["t"], device=device)
        gt = torch.tensor(v["img"], device=device)

        optimizer.zero_grad()
        pred, scales = model(R, t, v["fx"], v["fy"], v["cx"], v["cy"], RENDER_H, RENDER_W)
        l1 = l1_fn(pred, gt)
        mse = mse_fn(pred, gt)
        loss = l1 + 0.05 * torch.mean(scales)
        loss.backward()

        if model.pos.grad is not None:
            grad_accum += model.pos.grad.norm(dim=1)
            grad_steps += 1

        optimizer.step()

        rmse = math.sqrt(mse.item())
        psnr = 20.0 * math.log10(1.0 / max(rmse, 1e-6))
        l1_hist.append(l1.item()); mse_hist.append(mse.item())
        rmse_hist.append(rmse); psnr_hist.append(psnr)

        # Trigger Step 6: Adaptive Density Control
        if epoch % DENSIFY_EVERY == 0 and epoch <= DENSIFY_STOP and grad_steps > 0:
            model = adaptive_density_control(model, grad_accum / grad_steps)
            optimizer = build_optimizer(model)
            grad_accum = torch.zeros(len(model.pos), device=device)
            grad_steps = 0

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{EPOCHS}] | L1: {l1.item():.4f} | MSE: {mse.item():.4f} | PSNR: {psnr:.2f} dB")
            if device.type == "mps":
                torch.mps.empty_cache()

    print(f"Training done in {time.time() - start:.1f}s!")
    save_training_graphs(l1_hist, mse_hist, rmse_hist, psnr_hist)

    with torch.no_grad():
        v = views[0]
        pred, _ = model(torch.tensor(v["R"], device=device), torch.tensor(v["t"], device=device),
                        v["fx"], v["fy"], v["cx"], v["cy"], RENDER_H, RENDER_W)
        comp = np.hstack([v["img"], np.clip(pred.cpu().numpy(), 0, 1)])
        cv2.imwrite(OUT_COMP, cv2.resize(cv2.cvtColor((comp*255).astype(np.uint8), cv2.COLOR_RGB2BGR), (640, 180)))

        means, _, opacities, colors = model.get_properties()
        keep = (opacities > 0.15).cpu().numpy()
        save_flat_3dgs_ply(OUT_3DGS, means.cpu().numpy()[keep], colors.cpu().numpy()[keep], opacities.cpu().numpy()[keep])

    print(f"Saved Graphs to {OUT_GRAPH} and 3DGS Model ({keep.sum()} Gaussians) to {OUT_3DGS}")
    open_viewer()


if __name__ == "__main__":
    main()