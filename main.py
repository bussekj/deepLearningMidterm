import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, fbeta_score

# ==============================
# 1. Dataset Definition
# ==============================
class ECGDataset(Dataset):
    def __init__(self, csv_file, is_train=True):
        # Read CSV and convert feature columns to numeric safely.
        df = pd.read_csv(csv_file)

        # Separate features and labels (if present)
        if 'type' in df.columns and is_train:
            label_map = {'F': 0, 'N': 1, 'Q': 2, 'SVEB': 3, 'VEB': 4}
            # Map labels; unknown labels become -1
            self.y = df['type'].map(label_map).fillna(-1).astype(np.int64).values
            X_df = df.drop(columns=['type']).copy()
        else:
            X_df = df.copy()
            self.y = None

        # Try to coerce all feature columns to numeric. Non-convertible entries become NaN.
        X_df = X_df.apply(pd.to_numeric, errors='coerce')

        # Fill NaNs with column medians (or 0 if a column is entirely NaN)
        try:
            col_medians = X_df.median()
            # Replace columns where median is NaN (all values were non-numeric) with 0
            col_medians = col_medians.fillna(0)
            X_df = X_df.fillna(col_medians)
        except Exception:
            # Fallback: convert remaining NaNs to 0
            X_df = X_df.fillna(0)

        # Final numpy array with float32 dtype
        self.X = X_df.values.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx]).unsqueeze(0)  # (1, seq_len)
        if self.y is not None:
            return x, torch.tensor(self.y[idx])
        return x

# ==============================
# 2. CNN Model Definition
# ==============================
class ECGCNN(nn.Module):
    def __init__(self, input_len, num_classes=5):
        super(ECGCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ==============================
# 3. Model Statistics (Params + FLOPs)
# ==============================
def count_model_stats(model, input_shape=(1, 1, 187)):
    """Estimate trainable parameters and approximate FLOPs."""
    from thop import profile  # Kaggle should have this, otherwise pip install thop
    dummy_input = torch.randn(input_shape)
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    print(f"Trainable parameters: {params:,}")
    print(f"Estimated FLOPs: {flops:,}")
    return params, flops

# ==============================
# 4. Training & Evaluation
# ==============================
def train_model(model, train_loader, val_loader, epochs=30, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                y_pred.extend(preds.argmax(1).cpu().numpy())
                y_true.extend(y_batch.cpu().numpy())

        acc = accuracy_score(y_true, y_pred)
        # Use fbeta_score for F2 (beta=2). f1_score does not accept `beta`.
        f2 = fbeta_score(y_true, y_pred, average='macro', beta=2)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.4f} | F2: {f2:.4f}")

    return model

# ==============================
# 5. Main Execution
# ==============================
if __name__ == "__main__":
    # Load data
    train_data = ECGDataset("INCART 2-lead Arrhythmia Database.csv", is_train=True)
    X_train, X_val, y_train, y_val = train_test_split(train_data.X, train_data.y, test_size=0.2, random_state=42)

    # Dataloaders
    train_loader = DataLoader(
        [(torch.tensor(x).unsqueeze(0), torch.tensor(y)) for x, y in zip(X_train, y_train)],
        batch_size=64, shuffle=True)
    val_loader = DataLoader(
        [(torch.tensor(x).unsqueeze(0), torch.tensor(y)) for x, y in zip(X_val, y_val)],
        batch_size=64, shuffle=False)

    # Initialize and count model stats
    seq_len = X_train.shape[1]
    model = ECGCNN(input_len=seq_len)
    params, flops = count_model_stats(model, input_shape=(1, 1, seq_len))

    # Train model
    model = train_model(model, train_loader, val_loader, epochs=20, lr=1e-3)

    # Predict on test set
    test_data = ECGDataset("MIT-BIH Arrhythmia Database.csv", is_train=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    model.eval()
    preds = []
    with torch.no_grad():
        for X_batch in test_loader:
            X_batch = X_batch.to(next(model.parameters()).device)
            outputs = model(X_batch)
            preds.extend(outputs.argmax(1).cpu().numpy())

    # Save predictions
    submission = pd.DataFrame({
        "id": np.arange(len(preds)),
        "type": preds
    })
    submission.to_csv("submission.csv", index=False)

    print("✅ Saved submission.csv")
    print(f"Model params: {params:,} | FLOPs: {flops:,}")
