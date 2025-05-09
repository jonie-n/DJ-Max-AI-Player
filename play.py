import numpy as np
import cv2
import time
from mss import mss
from pynput.keyboard import Controller, Key
import tensorflow as tf

INPUT_SHAPE = (224, 128, 3)

KEYS = {
  0: Key.shift,
  1: 'a',
  2: 'x',
  3: '.',
  4: "'",
  5: Key.shift_r
}

class Player:
  """
  Runs and loads the model, captures screenshots,
  and presses the accurate keys.
  """
  def __init__(self):
        self.keyboard = Controller()
        self.key_pressed_state = {i: False for i in range(6)}
        self.sct = mss()
        self.model = self.get_loaded_model("checkpoints/checkpoint_epoch_10.pth")
  
  def get_loaded_model(self, path):
        """
        Loads the trained TensorFlow model from the given path.
        """
        try:
            print("Loading model...")
            return tf.keras.models.load_model(path)
        except Exception as e:
            print("Failed to load model:", e)
            return None
  
  def preprocess_frame(self, frame):
        """
        Processes the frame to feed into the model.
        """
        frame = cv2.resize(frame, (128, 224))
        return np.expand_dims(frame.astype(np.float32) / 255.0, axis=0)
  
  def update_keys(self, predictions):
        """
        Presses and releases keys based on model accuracy.
        """
        for lane, prob in enumerate(predictions):
            is_pressed = self.key_pressed_state[lane]

            if is_pressed and prob < 0.8:
                self.keyboard.release(KEYS[lane])
                is_pressed = False
            elif not is_pressed and prob >= 0.8:
                self.keyboard.press(KEYS[lane])
                is_pressed = True
            self.key_pressed_state[lane] = is_pressed
  
  def release_keys(self):
        """
        Releases all pressed keys.
        """
        for lane, is_pressed in self.key_pressed_state.items():
            if is_pressed:
                self.keyboard.release(KEYS[lane])
                self.key_pressed_state[lane] = False
        print("Keys have been released.")
  
  def play(self):
        """
        Play loop that captures the screen, makes prediction, and presses the keys.
        """

        print("Starting program...")
        try:
            while True:
                start_time = time.time()
                screen = self.sct.grab({'top': 65, 'left': 352, 'width': 256, 'height': 448})
                frame = np.frombuffer(screen.rgb, dtype=np.uint8).reshape((screen.height, screen.width, 3))[::2, ::2, :]
                processed_frame = self.preprocess_frame(frame)
                prediction = self.model.predict(processed_frame, verbose=0)[0]
                
                self.update_keys(prediction)

                time.sleep(max(1/30 - (time.time() - start_time), 0))

        except KeyboardInterrupt:
            print("Interrupted.")

        finally:
            self.release_keys()
            cv2.destroyAllWindows()

def main():
    player = Player()
    if player.model:
        player.play()
    else:
        print("Exiting program.")

if __name__ == "__main__":
  main()
