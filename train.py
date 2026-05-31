import argparse
import torch
import torch.nn as nn
from tqdm import tqdm
import os

from model import HSTN
from dataset import get_dataloaders
from evaluate import evaluate
from utils import set_seed, count_parameters

# --- ARGUMENT PARSER ---
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="ETTm1")
parser.add_argument("--output_len", type=int, default=96)
args = parser.parse_args()

print("Dataset:", args.dataset)
print("Output Length:", args.output_len)

# --- REPRODUCIBILITY & DEVICE CONFIGURATION ---
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- PARAMETERS CONFIGURATION ---
INPUT_LEN = 96
OUTPUT_LEN = args.output_len
BATCH_SIZE = 64
d_model = 128
n_layers = 3
EPOCHS = 15

# --- LOAD DATA LOADERS ---
train_loader, val_loader, test_loader, INPUT_DIM = get_dataloaders(
    args.dataset, INPUT_LEN, OUTPUT_LEN, BATCH_SIZE
)

# --- BUILD ARCHITECTURE MODULE ---
model = HSTN(
    input_len=INPUT_LEN,
    output_len=OUTPUT_LEN,
    input_dim=INPUT_DIM,
    d_model=d_model,
    n_layers=n_layers,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)
criterion = nn.MSELoss()

print(f"Total Parameters: {count_parameters(model)}")
print("--> Target Device set to execution:", device)

os.makedirs("checkpoints", exist_ok=True)
model_save_path = f"checkpoints/best_hstn_{args.dataset}_{args.output_len}.pth"
best_val = float("inf")
patience, counter = 10, 0

# ============================================================
# OPTIMIZATION LOOP EXECUTION PIPELINE
# ============================================================
for epoch in range(EPOCHS):
    # --- TRAINING PHASE ---
    model.train()
    t_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        output = model(x)
        loss = criterion(output, y)

        # L2 Regularization
        l2_lambda = 1e-4
        l2_reg = torch.tensor(0.0).to(device)
        for param in model.parameters():
            l2_reg += torch.norm(param)
        loss += l2_lambda * l2_reg

        loss.backward()

        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        t_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    # --- VALIDATION PHASE ---
    model.eval()
    v_loss = 0
    with torch.no_grad():
        for x_v, y_v in val_loader:
            x_v, y_v = x_v.to(device), y_v.to(device)
            v_loss += criterion(model(x_v), y_v).item()

    v_loss /= len(val_loader)
    scheduler.step(v_loss)

    current_lr = optimizer.param_groups[0]["lr"]
    avg_t_loss = t_loss / len(train_loader)

    print(f"\n--- Epoch {epoch+1} Summary ---")
    print(f"Train Loss: {avg_t_loss:.6f} | Val Loss: {v_loss:.6f} | LR: {current_lr:.6f}")

    # Checkpointing Check Evaluation
    if v_loss < best_val:
        print(f" New Best Val Loss detected ({v_loss:.6f})! Saving weights to {model_save_path}...")
        best_val = v_loss
        counter = 0
        torch.save(model.state_dict(), model_save_path)
    else:
        counter += 1
        print(f"No improvement. Patience: {counter}/{patience}")
        if counter >= patience:
            print(" Early stopping triggered! Model is starting to overfit.")
            break
    print("-" * 30)

# ============================================================
# FINAL POST-TRAINING INFERENCE TESTING EVALUATION
# ============================================================
print(f"\n--> Loading best performing weights checkpoint from: {model_save_path}")
model.load_state_dict(torch.load(model_save_path, weights_only=True))

print("\nValidation Results:")
evaluate(model, val_loader, "Validation")

print("\nTest Results:")
evaluate(model, test_loader, "Test")