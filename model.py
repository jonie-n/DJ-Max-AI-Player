import tensorflow as tf 
from tensorflow.keras import layers
import os 
import numpy 

class DJMaxModel(tf.keras.Model):
    
    def __init__(self, rnn_type='GRU', hidden_size=64, num_layers=1):
        super().__init__()

        backbone = tf.keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=(224, 128, 3)
        )
        feature_extractor = tf.keras.Model(
            inputs = backbone.input,
            outputs = backbone.get_layer("conv3_block4_out").output
        ) # make the network smaller

        self.frame_processor = tf.keras.Sequential([
            layers.TimeDistributed(feature_extractor, name="resnet_feature_extractor"),
            layers.TimeDistributed(layers.GlobalAveragePooling2D(), name="global_average_pooling"),
            layers.TimeDistributed(layers.Dense(hidden_size), name="dense")  # to GRU input size
        ], name="frame_processor")

        self.masking = layers.Masking(mask_value=0.0, name="masking")

        self.rnn = layers.GRU(hidden_size, return_sequences=True)
        # rnn_layers = []
        # for _ in range(num_layers):
        #     rnn_layers.append(layers.GRU(hidden_size, return_sequences=True))
        # self.rnn = tf.keras.Sequential(rnn_layers, name="rnn_layers")

        self.fc = layers.TimeDistributed(layers.Dense(6, activation="sigmoid"), name="dense")

    def call(self, input):
        x = self.frame_processor(input)
        x = self.masking(x)
        x = self.rnn(x)
        x = self.fc(x)
        return x

