import torch
import torch.optim as optim
from torch.utils.data import Dataset
import numpy as np
import torch.nn.functional as F
import os
import cv2

class VideoDataset(Dataset):

    def __init__(self, videos_path, labels_path):
        if videos_path.endswith("npy"):
            self.videos = [video for video in os.listdir(videos_path) if video[0] != "." and video.endswith("npy")]
            self.use_npy_videos = True
        else:
            self.videos = [video for video in os.listdir(videos_path) if video[0] != "." and video.endswith("mp4")]
            self.use_npy_videos = False
        self.videos_path = videos_path
        self.labels_path = labels_path
        

    def __len__(self):
        return len(self.videos)
    
    def __getitem__(self, idx):

        video_name = self.videos[idx]
        
        if self.use_npy_videos:
            video = np.load(os.path.join(self.videos_path, video_name)).astype(np.float32) / 255.0
        else:
            cap = cv2.VideoCapture(os.path.join(self.videos_path, video_name))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # video = np.zeros((frame_count, 224, 128, 3), dtype=np.uint8)
            frames = []
            for i in range(frame_count):
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame.copy())
            cap.release()

            video = np.stack(frames, axis=0)  

            # convert to float, 0~1
            video = video.astype(np.float32) / 255.0
            
        key_log_name = video_name.replace("trimmed_capture", "key_log").replace(".mp4", ".npy")
        key_log = np.load(os.path.join(self.labels_path, key_log_name))
        key_log = key_log.astype(np.int32)

        # transpose the channel format!! torch uses channel_first unlike cv2
        video = np.transpose(video, (0, 3, 1, 2))
        video = torch.from_numpy(video).float()
        video = F.interpolate(video, size=(112, 64), mode='bilinear') # resize to (C, 112, 64)

        labels = torch.from_numpy(key_log).float()
        return video, labels