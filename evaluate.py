import torch
import torch.nn.functional as F

def evaluate(model, loader, dataset_split_name="Test"):
    model.eval()
    mse_total = 0
    mae_total = 0
    n = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(next(model.parameters()).device)
            y = y.to(next(model.parameters()).device)

            pred = model(x)

            mse_total += F.mse_loss(pred, y, reduction='sum').item()
            mae_total += F.l1_loss(pred, y, reduction='sum').item()
            n += y.numel()

    final_mse = mse_total / n
    final_mae = mae_total / n
    print(f"{dataset_split_name} MSE: {final_mse:.6f}")
    print(f"{dataset_split_name} MAE: {final_mae:.6f}")