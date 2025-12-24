import torch
from torch.utils.data import DataLoader

class Trainer:
    def __init__(self, model, optimizer, device='cpu'):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device

    def train_epoch(self, dataloader: DataLoader, loss_fn):
        self.model.train()
        total_loss = 0.0
        for batch in dataloader:
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)
            logits = self.model(x)
            loss = loss_fn(logits, y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)
