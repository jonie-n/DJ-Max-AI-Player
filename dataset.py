import tensorflow as tf
import cv2 
import numpy as np 
import os


class Dataset():

    def __init__(self, capture_path: str, key_log_path: str, window: int=100, batch_size: int=None):
        self.capture_path = capture_path
        self.key_log_path = key_log_path
        self.window = window
        self.data = tf.data.Dataset.from_generator(
            self.data_gen, 
            output_signature=(
                tf.TensorSpec(shape=(None, 224, 128, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(None, 6), dtype=tf.int32)
            )
        )
        if batch_size is not None:
            self.batch_size = batch_size
            self.batched_data = self.data.padded_batch(
                batch_size=self.batch_size, 
                padded_shapes=([None, 224, 128, 3], [None, 6]),
                padding_values=(tf.constant(0, dtype=tf.float32), tf.constant(0, dtype=tf.int32))
            ).prefetch(1)
        else:
            self.data = self.data.prefetch(1)

    def data_gen(self):
        videos = os.listdir(self.capture_path)
        videos = [ video for video in videos if video[0] != "."] 
        videos = videos[:1]
        for video in videos:
            print(f"Fetching 1 video {video}")
            cap = cv2.VideoCapture(os.path.join(self.capture_path, video))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_arr = np.zeros((frame_count, 224, 128, 3), dtype=np.uint8)
            for i in range(frame_count):
                ret, frame = cap.read()
                if not ret:
                    break
                video_arr[i] = frame
            cap.release()

            # convert to float, 0~1
            video_arr = video_arr.astype(np.float32) / 255.0

            key_log = video.replace("trimmed_capture", "key_log").replace(".mp4", ".npy")
            key_log = np.load(os.path.join(self.key_log_path, key_log))
            key_log = key_log.astype(np.int32)

            if video_arr.shape[0] != key_log.shape[0]:
                print(f"Mismatched frame count for {video}, skipping.")
                continue

            for start in range(0, frame_count - self.window + 1, self.window):
                end = start + self.window 
                window_frames = video_arr[start:end]
                window_keys = key_log[start:end]
                print(f"Fetching 1 chunk from {start}")
                yield (window_frames, window_keys)