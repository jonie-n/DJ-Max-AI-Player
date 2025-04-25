import torch
import torch.nn as nn
import torchvision.models as models

"""
TODO: 

- Preprocess each frame into tensors with basic CNN
    - we have video frames and we want to convert 
      them into numerical tensors that can be fed into a neural network.
    - using  CNN (Convolutional Neural Network), like a pretrained 
      ResNet or a smaller custom one, to extract features from each frame.
- Create sequences of features for RNN input
    - analyzing how frames change over time.
    - Each frame in the sequence becomes a feature vector 
      (via the CNN), and the sequence becomes a 2D array
- implement differnet RNN variants to see which on is the best
    - Simple RNN (baseline): basic, but weaker at remembering long-term patterns.
    - LSTM: better memory, widely used.
    - GRU: simpler and faster than LSTM, still strong.
- Add linear output layer mapping RNN output to 6-way multi-hot key predictions
    - After the RNN processes the frame sequence, you get an output at each time step (frame).
    - You pass this output through a final linear layer to get 6 values - one per DJMAX key
    - most likely we will use sigmoid activation to turn those into probabilities (between 0 and 1).
    - The output might look like: [0.2, 0.99, 0.01, 0.01, 0.5, 0.1] - means only key 1 is definitely pressed.
- Implement loss function (likely Binary Cross Entropy) and training loop
    - we are using doing multi-label classification (multiple keys at once), 
      we should use Binary Cross Entropy (BCE) loss, not softmax.
    - BCE compares predicted probabilities with true labels (0 or 1) for each key.
    - the training loop should
        - Feed in video frames
        - Predict keypresses per frame
        - Calculate loss between predictions and true key log
        - Backpropagate and update model weights
"""
