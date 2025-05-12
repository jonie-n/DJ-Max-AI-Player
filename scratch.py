# import os 

# logs = os.listdir("./key_log")
# count = 0
# logs = [log for log in logs if log[0] != "."]
# for key_log in logs:
#     with open(os.path.join("./key_log", key_log)) as f:
#         lines = f.readlines()
#         count += sum([line.count("release") for line in lines])

# print("Recorded " + str(count) + " key triggers")

# import dataset

# d = dataset.Dataset("./capture_preprop", "./key_log_preprop", batch_size=8)
# for video_batch, key_log_batch in d.batched_data.take(1):
#     print("Video batch shape:", video_batch.shape)
#     print("Key log batch shape:", key_log_batch.shape)
#     print("Video dtype:", video_batch.dtype)
#     print("Key log dtype:", key_log_batch.dtype)


# arr = [float('inf') for _ in range(1342177280)] # 10GB

# import torch
# import torch.optim as optim
# from torch.utils.data import Dataset
# import numpy as np
# import torch.nn.functional as F
# import os
# import cv2

# class VideoDataset(Dataset):
#     # def __init__(self, video_path, label_path):
#     #     # Load preprocessed video and label numpy files
#     #     self.video = np.load(video_path)  # (T, H, W, C)
#     #     self.labels = np.load(label_path)  # (T, 6)
#     #     self.video = np.transpose(self.video, (0, 3, 1, 2))  # (T, C, H, W)
    
#     def __init__(self, videos_path, labels_path):
#         self.videos = [video for video in os.listdir(videos_path) if video[0] != "." and video.endswith("mp4")]
#         self.videos_path = videos_path
#         self.labels_path = labels_path

#     def __len__(self):
#         return 1
    
#     def __getitem__(self, idx):
#         # # Convert video to float tensor and resize frames
#         # video = torch.from_numpy(self.video).float()
#         # video = F.interpolate(video, size=(112, 64), mode='bilinear') # resize to (C, 112, 64)
        
#         # # Convert labels to float tensor
#         # labels = torch.from_numpy(self.labels).float()
#         # return video, labels

#         video_name = self.videos[0]

#         cap = cv2.VideoCapture(os.path.join(self.videos_path, video_name))
#         frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         video = np.zeros((frame_count, 224, 128, 3), dtype=np.uint8)
#         for i in range(frame_count):
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             video[i] = frame
#         cap.release()

#         # convert to float, 0~1
#         video = video.astype(np.float32) / 255.0
#         key_log_name = video_name.replace("trimmed_capture", "key_log").replace(".mp4", ".npy")
#         key_log = np.load(os.path.join(self.labels_path, key_log_name))
#         key_log = key_log.astype(np.int32)

#         np.save(key_log_name, key_log)
#         np.save(video_name, video)

# ds = VideoDataset("./capture_preprop", "./key_log_preprop")
# ds.__getitem__(0)

# import time
# for i in range(2):
#     time.sleep(1)
#     print(i, end='\r')

# import time
# from pynput.keyboard import Controller

# keyboard = Controller()

# for i in range(1):
#     keyboard.press('q')
#     time.sleep(1)
#     keyboard.release('q')
#     time.sleep(1)

import torch.nn.functional as F
import torch 
# loss = torch.nn.BCEWithLogitsLoss()
# print(loss(torch.tensor([0.0]), torch.tensor([1.0])))
def moving_avg(t):
    # shape of t is (B, T, 6)
    t = t.permute(0, 2, 1)
    k_size = 7
    center = k_size // 2
    kernel = [1 - abs(i - center)/center for i in range(k_size)]
    
    kernel = torch.tensor(kernel)
    kernel = kernel.repeat(6, 1).unsqueeze(1).to(t.device)
    
    p_size = k_size // 2
    out = F.conv1d(t, kernel, groups=6, padding=p_size)
    
    return out.permute(0, 2, 1)
 

x = moving_avg(torch.tensor([[0,0,0,0,0,0],[1,1,1,1,1,1],[0,0,0,0,0,0]], dtype=torch.float32).unsqueeze(0))
print(x)