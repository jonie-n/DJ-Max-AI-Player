import torch
import torch.nn as nn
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
    def __init__(self, rnn_type='GRU', hidden_size=256, num_layers=3):
        super(DJMaxModel, self).__init__()
        
        # CNN Feature Extractor
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.feature_dim = 256
        
        # RNN
        self.rnn = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Output
        self.fc = nn.Linear(hidden_size, 6)

        # Used for inference
        self.last_hidden = None

    def forward(self, x, lengths):
        # x shape: (batch, seq_len, C, H, W)
        batch_size, seq_len = x.shape[0], x.shape[1]
        # we will only use batch size 1 for convenience
        # assert batch_size == 1
        
        # features = self.feature_extractor(
        #     x.reshape(batch_size * seq_len, *x.shape[2:])
        # )
        # features = features.reshape(batch_size, seq_len, -1)

        features = self.feature_extractor(
            x.squeeze(0)
        )
        features = features.reshape(1, seq_len, -1)
        
        # packed = nn.utils.rnn.pack_padded_sequence(
        #     features, 
        #     lengths.cpu(), 
        #     batch_first=True, 
        #     enforce_sorted=False
        # )
        
        # rnn_out, _ = self.rnn(packed)
        rnn_out, _ = self.rnn(features)
        # rnn_out, _ = nn.utils.rnn.pad_packed_sequence(rnn_out, batch_first=True)
        
        return self.fc(rnn_out) 
    
    def inference_forward(self, x):
        # x is just 1 frame, ndim = 4, of shape (1, C, H, W)
        features = self.feature_extractor(x)
        features = features.reshape(1, 1, 256)
        rnn_out, hidden = self.rnn(features, self.last_hidden)
        self.last_hidden = hidden 
        return self.fc(rnn_out)