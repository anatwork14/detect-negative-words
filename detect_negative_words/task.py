"""detect-negative-words: A Flower / PyTorch app."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Subset
from detect_negative_words.dataset import *

class NegativeWordDetectModel(nn.Module):
    def __init__(self, vocab_size, embed_dim = 50, hidden_dim=64, num_classes = 3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size+1, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first = True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)
        logits = self.fc(h[-1])
        return logits

def load_data(partition_id: int, num_partitions: int, batch_size: int = 32):
    """
    Load partitioned NegativeWordDataset data and return train/test DataLoaders.
    """
    # --- Create full dataset ---
    dataset = NegativeWordDataset()

    # --- Partition dataset (by indices) ---
    total_size = len(dataset)
    partition_size = total_size // num_partitions
    start = partition_id * partition_size
    end = (partition_id + 1) * partition_size if partition_id < num_partitions - 1 else total_size

    partition_indices = list(range(start, end))
    partition_dataset = Subset(dataset, partition_indices)

    # --- Train/test split (80/20 for this partition) ---
    train_size = int(0.8 * len(partition_dataset))
    test_size = len(partition_dataset) - train_size
    train_dataset, test_dataset = random_split(
        partition_dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # --- DataLoaders ---
    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=batch_size)

    return trainloader, testloader, dataset.vocab


def train(model, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    model.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    running_loss = 0.0
    for _ in range(epochs):
        for sentences, labels in trainloader:
            sentences = sentences.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(sentences), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss


def test(model, testloader, device):
    """Validate the model on the test set."""
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for sentences, labels in testloader:
            sentences = sentences.to(device)
            labels = labels.to(device)
            outputs = model(sentences)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy
