import torch
import torch.nn as nn
import timm
from torchvision.models import resnet18, ResNet18_Weights


"""
DJMax Neural Network Model
==========================

This model is designed for predicting multi-hot key presses (6 keys) in rhythm gameplay (e.g., DJMax),
using screen recordings of gameplay videos.

Model Architecture:
-------------------
1. CNN Feature Extractor:
   - Uses a partial ResNet-18 backbone pretrained on ImageNet.
   - Input: frame of size (3 x 112 x 64)
   - Output: 128-dimensional feature vector per frame

2. GRU Sequence Model:
   - A single-layer GRU processes the sequence of per-frame features.
   - Captures short-term temporal dynamics across frames.

3. Fully Connected Output:
   - A linear layer maps GRU outputs to 6 units (one for each key).
   - Sigmoid activation (applied during evaluation) produces key probabilities ∈ [0, 1].

Design Notes:
-------------
- This is a multi-label prediction task (no softmax; uses sigmoid per key).
- Input: tensor of shape (batch_size, T, 3, 112, 64), where T = sequence length.
- Labels: binary matrix of shape (T, 6), one-hot per frame per key.
"""


class DJMaxModel(nn.Module):
    def __init__(self, rnn_type='GRU', hidden_size=384, num_layers=3):
        super(DJMaxModel, self).__init__()
        
        # CNN Feature Extractor
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        # maintain vertical resolution
        resnet.conv1.stride = (1, 2)
        resnet.layer2[0].conv1.stride = (2, 2)
        resnet.layer2[0].downsample[0].stride = (2, 2)
        
        self.feature_extractor = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            # resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
        )
        
        dummy_input = torch.zeros(1, 3, 112, 64)
        with torch.no_grad():
            dummy_output = self.feature_extractor(dummy_input)
        self.feature_dim = dummy_output.shape[1]
        self.feature_H = dummy_output.shape[2]
        self.feature_W = dummy_output.shape[3]
        
        # split features into "tracks". Assume self.feature_W is divisible by 4
        self.slices = [(0, self.feature_W//2), 
                       (0, self.feature_W//4), 
                       (self.feature_W//4, self.feature_W//2), 
                       (self.feature_W//2, self.feature_W//2 + self.feature_W//4),
                       (self.feature_W//2 + self.feature_W//4, self.feature_W),
                       (self.feature_W//2, self.feature_W)]

        # extract key information from "tracks"
        self.nkey_extract = nn.Conv2d(self.feature_dim, 1, (1, self.feature_W//4), padding="valid")
        self.skey_extract = nn.Conv2d(self.feature_dim, 1, (1, self.feature_W//2), padding="valid")

        # feed each extracted sequence to RNN
        self.hidden_size = hidden_size
        self.rnn = nn.GRU(input_size=self.feature_H, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True)
        
        # convert hidden state to key probability for each track
        self.fc = nn.Linear(hidden_size, 1) 
        
        # Used for inference
        self.last_hidden = None

    def forward(self, x, lengths):
        # x shape: (batch, seq_len, C, H, W)
        batch_size, seq_len = x.shape[0], x.shape[1]
        # we will only use batch size 1 for convenience
        
        # assert batch_size == 1
        features = self.feature_extractor(x.squeeze(0)) # shape: seq_len, self.feature_dim, self.feature_H, self.feature_W
        
        # split into tracks and extract key information, then assemble the sequences
        input_to_rnn = []
        for start, end in self.slices[0:1]:
            slice = features[:,:,:,start:end] # split width-wise 
            slice = slice.contiguous()
            slice = self.skey_extract(slice) # compress width and channels
            input_to_rnn.append(slice)
        for start, end in self.slices[1:5]:
            slice = features[:,:,:,start:end] # split width-wise 
            slice = slice.contiguous()
            slice = self.nkey_extract(slice) # compress width and channels
            input_to_rnn.append(slice)
        for start, end in self.slices[5:]:
            slice = features[:,:,:,start:end] # split width-wise 
            slice = slice.contiguous()
            slice = self.skey_extract(slice) # compress width and channels
            input_to_rnn.append(slice)
        
        input_to_rnn = torch.stack(input_to_rnn, dim=2) 
        input_to_rnn = input_to_rnn.squeeze(4).permute(2, 1, 0, 3).squeeze(1) # shape: 6, seq_len, self.feature_H
        
        # predict key triggers for each "track" sequence
        rnn_out, _ = self.rnn(input_to_rnn)

        rnn_out = rnn_out.reshape(6, seq_len, self.hidden_size).permute(1, 0, 2)
        out = self.fc(rnn_out) # shape: seq_len, 6, 1

        return out.unsqueeze(0).squeeze(-1) # shape: 1, seq_len, 6
    
    def inference_forward(self, x):
        # x is just 1 frame, ndim = 4, of shape (1, C, H, W)
        
        # assert batch_size == 1
        features = self.feature_extractor(x) # shape: 1, self.feature_dim, self.feature_H, self.feature_W
        
        # split into tracks and extract key information, then assemble the sequences
        input_to_rnn = []
        for start, end in self.slices[0:1]:
            slice = features[:,:,:,start:end] # split width-wise 
            slice = slice.contiguous()
            slice = self.skey_extract(slice) # compress width and channels
            input_to_rnn.append(slice)
        for start, end in self.slices[1:5]:
            slice = features[:,:,:,start:end] # split width-wise 
            slice = slice.contiguous()
            slice = self.nkey_extract(slice) # compress width and channels
            input_to_rnn.append(slice)
        for start, end in self.slices[5:]:
            slice = features[:,:,:,start:end] # split width-wise 
            slice = slice.contiguous()
            slice = self.skey_extract(slice) # compress width and channels
            input_to_rnn.append(slice)
        
        input_to_rnn = torch.stack(input_to_rnn, dim=2) 
        input_to_rnn = input_to_rnn.squeeze(4).permute(2, 1, 0, 3).squeeze(1) # shape: 6, 1, self.feature_H
        
        # predict key triggers for each "track" sequence
        rnn_out, hidden = self.rnn(input_to_rnn, self.last_hidden)
        self.last_hidden = hidden.contiguous().to(x.device)
        rnn_out = rnn_out.reshape(6, 1, self.hidden_size).permute(1, 0, 2)
        out = self.fc(rnn_out) # shape: 1, 6, 1

        return out.unsqueeze(0).squeeze(-1) # shape: 1, 1, 6