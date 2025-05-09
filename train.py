import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from model import DJMaxModel
import matplotlib.pyplot as plt
import os


# Custom Dataset class to load video and label data
class VideoDataset(Dataset):
    def __init__(self, video_path, label_path):
        # Load preprocessed video and label numpy files
        self.video = np.load(video_path)  # (T, H, W, C)
        self.labels = np.load(label_path)  # (T, 6)
        self.video = np.transpose(self.video, (0, 3, 1, 2))  # (T, C, H, W)
        
    def __len__(self):
        return 1
    
    def __getitem__(self, idx):
        # Convert video to float tensor and resize frames
        video = torch.from_numpy(self.video).float()
        video = F.interpolate(video, size=(112, 64), mode='bilinear') # resize to (C, 112, 64)
        
        # Convert labels to float tensor
        labels = torch.from_numpy(self.labels).float()
        return video, labels

# Main training loop
def train():
    config = {
        'lr': 0.001,        # Learning rate
        'batch_size': 1,    # Single video per batch
        'num_epochs': 10,   # Number of full passes over data
        'seq_length': 100   # Number of frames per training chunk
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # Load dataset and wrap it in a DataLoader (no shuffling needed since it's just one video)
    dataset = VideoDataset(
        "cv_final/video_preproc/trimmed_capture-1745601849.9010592.npy",
        "cv_final/key_log_preprop/key_log-1745601849.9010592.npy"
    )
    train_loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Initialize model
    model = DJMaxModel().to(device)

    # Use pos_weight to compensate for class imbalance
    pos_weight = torch.tensor([21764 / 3112] * 6).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    # Training over multiple epochs
    for epoch in range(config['num_epochs']):
        model.train()
        epoch_loss = 0

        # Loop over each sample in the dataset (only one in this case)
        for video, labels in train_loader:
            video = video.to(device)    # shape: (1, T, C, H, W)
            labels = labels.to(device)  # shape: (1, T, 6)

            seq_len = video.shape[1]
            # Train on sequential chunks
            # I have this because if it is too big it crashes my MAC :(
            for i in range(0, seq_len, config['seq_length']):
                chunk = video[:, i:i+config['seq_length']]          # shape: (1, chunk_len, C, H, W)
                chunk_labels = labels[:, i:i+config['seq_length']]  # shape: (1, chunk_len, 6)
                chunk_len = chunk.shape[1]                          

                optimizer.zero_grad()
                outputs = model(chunk, torch.tensor([chunk_len]).to(device))  # raw logits

                loss = criterion(outputs.squeeze(0), chunk_labels.squeeze(0))
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

        # Average loss per chunk for reporting
        avg_loss = epoch_loss / (seq_len / config['seq_length'])
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
        
        # Save model checkpoint after each epoch
        torch.save(model.state_dict(), f"checkpoint_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()