import tensorflow as tf
from model import DJMaxModel
from dataset import Dataset
import os 
import numpy 

class CustomModelSaver(tf.keras.callbacks.Callback):
    """ Custom Keras callback for saving weights of networks. """

    def __init__(self, checkpoint_dir: str):
        super().__init__()

        self.checkpoint_dir = checkpoint_dir

    def on_epoch_end(self, epoch, logs=None):
        cur_acc = logs["accuracy"]

        save_name = "weights.e{0:03d}-acc{1:.4f}.weights.h5".format(
            epoch, cur_acc)

        save_location = os.path.join(self.checkpoint_dir, save_name)
        self.model.save_weights(save_location)

def train():
    callback_list = [
        tf.keras.callbacks.TensorBoard(
            log_dir="./tf_train_logs",
            update_freq='batch',
            profile_batch=0),
        CustomModelSaver("./tf_checkpoints")
    ]
    model = DJMaxModel('GRU', 64, 1)
    model(tf.keras.Input(shape=(None, 224, 128, 3)))
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.MeanSquaredError,
        metrics=['accuracy'],
    )
    model.summary()

    ds = Dataset("capture_preprop", "key_log_preprop", window=100, batch_size=1)
    model.fit(x=ds.batched_data, epochs=10, steps_per_epoch=40, callbacks=callback_list)

def main():
    train()

if __name__ == "__main__":
    main()