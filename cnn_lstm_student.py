"""
cnn_lstm_student.py
Student-style implementation of Frame-by-Frame Video Prediction using CNN -> LSTM -> CNN decoder.

Author: AADEESH Reddi
Notes:
- Small synthetic moving-square dataset for quick experiments.
- MSE loss, CNN encoder / LSTM temporal module / CNN decoder.
- Saves best checkpoint to checkpoints/predictor_best.pt

Usage:
    python cnn_lstm_student.py --mode train_predictor
    python cnn_lstm_student.py --mode eval --ckpt checkpoints/predictor_best.pt
"""

import os
import random
import argparse

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.utils import make_grid

# -----------------------------
# Simple config (easy to change)
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 64
SEQ_LEN = 6            # number of input frames
PRED_STEPS = 1         # predict this many next frames (1)
CHANNELS = 1
BATCH_SIZE = 32
EPOCHS = 8
LR = 1e-3

ENC_FEAT = 128
LSTM_HIDDEN = 256

CHECKPOINT_DIR = "checkpoints"
SAMPLES_DIR = "samples"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)


# -----------------------------
# Tiny synthetic dataset: moving square
# -----------------------------
class MovingSquareDataset(Dataset):
    def __init__(self, seq_len=SEQ_LEN + PRED_STEPS, img_size=IMG_SIZE, square=8, num_seqs=3000, max_speed=3):
        super().__init__()
        self.seq_len = seq_len
        self.img_size = img_size
        self.square = square
        self.num_seqs = num_seqs
        self.max_speed = max_speed

    def __len__(self):
        return self.num_seqs

    def __getitem__(self, idx):
        T = self.seq_len
        H = W = self.img_size
        s = self.square

        # random start and velocity
        x = random.randint(0, W - s)
        y = random.randint(0, H - s)
        vx = random.choice([-1, 1]) * random.randint(0, self.max_speed)
        vy = random.choice([-1, 1]) * random.randint(0, self.max_speed)
        if random.random() < 0.2: vx = 0
        if random.random() < 0.2: vy = 0

        seq = np.zeros((T, 1, H, W), dtype=np.float32)
        for t in range(T):
            frame = np.zeros((H, W), dtype=np.float32)
            x0 = max(0, int(round(x)))
            y0 = max(0, int(round(y)))
            x1 = min(W, x0 + s)
            y1 = min(H, y0 + s)
            frame[y0:y1, x0:x1] = 1.0
            seq[t, 0] = frame

            x += vx
            y += vy
            # bounce
            if x < 0:
                x = 0; vx *= -1
            if x + s > W:
                x = W - s; vx *= -1
            if y < 0:
                y = 0; vy *= -1
            if y + s > H:
                y = H - s; vy *= -1

        # return tensor shaped (T, C, H, W)
        return torch.from_numpy(seq)


# -----------------------------
# Model components (student-style, improved)
# -----------------------------
class StudentEncoder(nn.Module):
    def __init__(self, in_ch=1, feat_dim=ENC_FEAT):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 4, 2, 1),   # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),     # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),    # 8x8
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(128 * 8 * 8, feat_dim)

    def forward(self, x):
        # x: (B, C, H, W)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)


class StudentDecoder(nn.Module):
    def __init__(self, feat_dim=ENC_FEAT, out_ch=1):
        super().__init__()
        self.fc = nn.Linear(feat_dim, 128 * 8 * 8)
        self.deconv = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 16x16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 32x32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, out_ch, 4, 2, 1),# 64x64
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(h.size(0), 128, 8, 8)
        return self.deconv(h)


class StudentPredictor(nn.Module):
    def __init__(self, feat_dim=ENC_FEAT, hidden=LSTM_HIDDEN, pred_steps=PRED_STEPS):
        super().__init__()
        self.encoder = StudentEncoder(in_ch=CHANNELS, feat_dim=feat_dim)
        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden, batch_first=True)
        self.hidden_to_feat = nn.Linear(hidden, feat_dim)
        self.decoder = StudentDecoder(feat_dim=feat_dim, out_ch=CHANNELS)
        # proper learned projection for autoregressive step
        self.feat_to_hidden = nn.Linear(feat_dim, hidden)
        self.pred_steps = pred_steps

    def forward(self, seq):
        # seq: (B, T, C, H, W)
        B, T, C, H, W = seq.shape
        # use reshape (handles non-contiguous tensors)
        flat = seq.reshape(B * T, C, H, W)
        feats = self.encoder(flat)                  # (B*T, feat)
        feats = feats.view(B, T, -1)                # (B, T, feat)
        out, _ = self.lstm(feats)                   # (B, T, hidden)
        last_h = out[:, -1, :]                      # (B, hidden)

        preds = []
        h = last_h
        for _ in range(self.pred_steps):
            z = self.hidden_to_feat(h)              # (B, feat)
            frame = self.decoder(z)                 # (B, C, H, W)
            preds.append(frame.unsqueeze(1))
            # encode predicted frame and update hidden with learned layer
            feat_next = self.encoder(frame)
            h = torch.tanh(self.feat_to_hidden(feat_next))

        preds = torch.cat(preds, dim=1)             # (B, pred_steps, C, H, W)
        return preds


# -----------------------------
# Utilities for saving samples
# -----------------------------
def save_grid(inp_seq, gt_next, pred_next, path, n=3):
    # inp_seq: (B, T, C, H, W), gt_next/pred_next: (B, T_out, C, H, W)
    B = inp_seq.size(0)
    n = min(n, B)
    rows = []
    for i in range(n):
        for t in range(inp_seq.size(1)):
            rows.append(inp_seq[i, t])
        rows.append(gt_next[i, 0])
        rows.append(pred_next[i, 0].detach())
    grid = make_grid(torch.stack(rows, dim=0), nrow=inp_seq.size(1) + 2, padding=2)
    plt.figure(figsize=(10, 3 * n))
    plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray", vmin=0, vmax=1)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# -----------------------------
# Training and evaluation loops
# -----------------------------
def train_predictor():
    print("Starting training (student demo)...")
    ds = MovingSquareDataset(num_seqs := 4000)
    val_count = int(0.1 * len(ds))
    train_count = len(ds) - val_count
    train_ds, val_ds = random_split(ds, [train_count, val_count])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = StudentPredictor().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in loop:
            # batch: (B, seq_len, 1, H, W)
            batch = batch.to(DEVICE)
            inp = batch[:, :SEQ_LEN, ...]                          # input frames
            gt = batch[:, SEQ_LEN:SEQ_LEN + PRED_STEPS, ...]       # ground-truth next frame(s)

            preds = model(inp)                                    # (B, pred_steps, C, H, W)
            loss = criterion(preds, gt)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop.set_postfix(train_loss=loss.item())

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                inp = batch[:, :SEQ_LEN, ...]
                gt = batch[:, SEQ_LEN:SEQ_LEN + PRED_STEPS, ...]
                preds = model(inp)
                val_loss += criterion(preds, gt).item() * batch.size(0)
        val_loss /= len(val_ds)
        print(f"Epoch {epoch} done. Val MSE: {val_loss:.6f}")

        # save best
        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "opt_state": optimizer.state_dict(),
                "val_loss": val_loss
            }
            torch.save(ckpt, os.path.join(CHECKPOINT_DIR, "predictor_best.pt"))
            print("Saved checkpoint -> checkpoints/predictor_best.pt")

        # sample from first val batch
        with torch.no_grad():
            sample = next(iter(val_loader))
            sample = sample.to(DEVICE)
            inp = sample[:, :SEQ_LEN, ...]
            gt = sample[:, SEQ_LEN:SEQ_LEN + PRED_STEPS, ...]
            preds = model(inp)
            save_grid(inp.cpu(), gt.cpu(), preds.cpu(), os.path.join(SAMPLES_DIR, f"epoch{epoch}_sample.png"), n=3)

    print("Training finished. (student)")


def eval_predictor(ckpt_path):
    print("Loading checkpoint:", ckpt_path)
    data = torch.load(ckpt_path, map_location=DEVICE)
    model = StudentPredictor().to(DEVICE)
    model.load_state_dict(data["model_state"])
    model.eval()

    ds = MovingSquareDataset(num_seqs := 200)
    loader = DataLoader(ds, batch_size=8)
    sample = next(iter(loader)).to(DEVICE)
    inp = sample[:, :SEQ_LEN, ...]
    gt = sample[:, SEQ_LEN:SEQ_LEN + PRED_STEPS, ...]
    with torch.no_grad():
        preds = model(inp)
    save_grid(inp.cpu(), gt.cpu(), preds.cpu(), os.path.join(SAMPLES_DIR, "eval_sample.png"), n=4)
    print("Saved evaluation sample to samples/eval_sample.png")


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="train_predictor",
                   help="train_predictor | eval")
    p.add_argument("--ckpt", type=str, default=os.path.join(CHECKPOINT_DIR, "predictor_best.pt"))
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "train_predictor":
        train_predictor()
    elif args.mode == "eval":
        if not os.path.exists(args.ckpt):
            print("Checkpoint not found:", args.ckpt)
            return
        eval_predictor(args.ckpt)
    else:
        print("invalid mode. choose train_predictor or eval")


if __name__ == "__main__":
    main()
