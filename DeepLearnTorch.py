import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class DeepLearningModel:
    """封裝 Pytorch 訓練、驗證與推論流程的可重複使用 class"""

    def __init__(self, model, loss_fn, optimizer, device=None):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def train_one_epoch(self, dataloader):
        self.model.train()
        total_loss = 0

        for X, y in tqdm(dataloader, desc="Training", leave=False):
            X, y = X.to(self.device), y.to(self.device)

            preds = self.model(X)
            loss = self.loss_fn(preds, y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for X, y in tqdm(dataloader, desc="Validating", leave=False):
                X, y = X.to(self.device), y.to(self.device)
                preds = self.model(X)
                loss = self.loss_fn(preds, y)
                total_loss += loss.item()

        return total_loss / len(dataloader)

    def fit(self, train_loader, val_loader=None, epochs=10):
        for epoch in range(1, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")

            train_loss = self.train_one_epoch(train_loader)
            print(f"Train Loss: {train_loss:.4f}")

            if val_loader:
                val_loss = self.validate(val_loader)
                print(f"Val Loss:   {val_loss:.4f}")

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            preds = self.model(X)
        return preds.cpu()

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
