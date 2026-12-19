import cv2 #loads opencv to read video files, resize images, converts to greyscale, etects blur/corners.
import numpy as np #loads numpy for fast math on arrays/lists of numbers
import os #python checks if files exists, create folders and delet old files
import torch #pytorch deeplearning framework
import torch.nn as nn #neursl network building blocks conv2d linear relu mseloss
import matplotlib 
matplotlib.use("Agg") #saves graphs directly as png without popups
import matplotlib.pyplot as plt #loads plotting tool oss graph

#easy to change settings
VIDEO_PATH = "input/test_video.mov"
OUTPUT_DIR = "workspace/images"
CNN_GRAPH_PATH = "workspace/cnn_loss_graph.png"

MAX_FRAMES = 100 #most clean frames
SAMPLE_COUNT = 200 #evenly spaced frames checked
CNN_EPOCHS = 40 #training cnn over those sample count
CNN_LR = 0.005 #how big step optimizer takes when updating weights


#neural network
class FrameQualityCNN(nn.Module): #crating custom nn from pytorch base nn.module class handles weight tracking and cpu support
    def __init__(self): #constructor running once when we crate the netwrok to build layers
        super().__init__() #initializes pytorch parent nn.module
        self.conv_layers = nn.Sequential( #
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()   # Outputs quality score between 0.0 (bad) and 1.0 (best)
        )

    def forward(self, x):
        return self.fc(self.conv_layers(x))


def main():
    if not os.path.exists(VIDEO_PATH):
        print("Error: Video not found:", VIDEO_PATH)
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for f in os.listdir(OUTPUT_DIR):
        os.remove(os.path.join(OUTPUT_DIR, f))

    video = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // SAMPLE_COUNT)
    orb = cv2.ORB_create(nfeatures=1000)

    frames_720p = []
    cnn_inputs = []
    target_scores = []
    idx = 0

    print(f"Scanning video ({total_frames} frames, step={step})...")
    while True:
        ret, frame = video.read()
        if not ret:
            break

        if idx % step == 0:
            h, w = frame.shape[:2]
            if w > 1280:
                frame = cv2.resize(frame, (1280, int(h * (1280 / w))))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Quality label from Sharpness (Laplacian) + Lighting + Texture (ORB)
            blur = min(cv2.Laplacian(gray, cv2.CV_64F).var() / 150.0, 1.0)
            light = 1.0 - abs(np.mean(gray) - 127.5) / 127.5
            feat = min(len(orb.detect(gray, None)) / 500.0, 1.0)
            score = 0.5 * blur + 0.25 * light + 0.25 * feat

            small = cv2.resize(gray, (64, 64)).astype(np.float32) / 255.0
            frames_720p.append(frame)
            cnn_inputs.append(small)
            target_scores.append(score)

        idx += 1
    video.release()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X = torch.tensor(np.array(cnn_inputs), dtype=torch.float32).unsqueeze(1).to(device)
    Y = torch.tensor(np.array(target_scores), dtype=torch.float32).unsqueeze(1).to(device)

    cnn = FrameQualityCNN().to(device)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=CNN_LR)
    mse_loss = nn.MSELoss()
    mae_loss = nn.L1Loss()

    mse_history, mae_history = [], []
    print(f"Training FrameQualityCNN on {device} for {CNN_EPOCHS} epochs...")

    for epoch in range(1, CNN_EPOCHS + 1):
        optimizer.zero_grad()
        pred = cnn(X)
        loss = mse_loss(pred, Y)
        loss.backward()
        optimizer.step()

        mse_history.append(loss.item())
        mae_history.append(mae_loss(pred, Y).item())

    # Save CNN Training Loss Graph
    plt.figure(figsize=(8, 4))
    plt.plot(mse_history, label="MSE Loss (L2)", color="blue")
    plt.plot(mae_history, label="MAE Loss (L1)", color="orange")
    plt.title("Neural Network 1 (CNN) - Frame Quality Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(CNN_GRAPH_PATH, dpi=150)
    plt.close()

    # Select top MAX_FRAMES in chronological order
    with torch.no_grad():
        scores = cnn(X).squeeze().cpu().numpy()

    top_k = min(MAX_FRAMES, len(frames_720p))
    best_indices = sorted(np.argsort(scores)[-top_k:])

    for i, frame_i in enumerate(best_indices):
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"frame_{i:04d}.jpg"), frames_720p[frame_i])

    print("\n--- CNN FRAME SELECTION REPORT ---")
    print(f"Candidate Frames Scored : {len(frames_720p)}")
    print(f"Best Keyframes Saved    : {len(best_indices)}")
    print(f"Final CNN MSE Loss      : {mse_history[-1]:.5f}")
    print(f"Saved Graph             : {CNN_GRAPH_PATH}")


if __name__ == "__main__":
    main()