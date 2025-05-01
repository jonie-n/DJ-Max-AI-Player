import numpy as np 
import cv2 
import os
import matplotlib.pyplot as plt
from time import time, sleep
from mss import mss 
import imageio
import threading
from pynput import keyboard

def validation(log: str, from_path: str):
    """
    Checks that keys left shift, a, x, ., ', and right shift are closed, 
    i.e. every press is followed by a release. Returns False if this 
    validation fails, and True otherwise.
    """
    from_path = os.path.join(from_path, log)
    
    with open(from_path) as f:
        lines = f.readlines()
        lines = [line.split(' ') for line in lines]
    
    key_map = None
    if len(lines[0][3]) == 1 and ord(lines[0][3]) in range(48, 54):
        key_states = {str(i): False for i in range(6)}
    else:
        key_map = {"Key.shift": "0", "a": "1", "A": "1", "x": "2", "X": "2", 
                  ".": "3", ">": "3", "'": "4", '"': "4", "Key.shift_r": "5"}
        key_states = {str(i): False for i in range(6)}
    
    for line in lines:
        action = line[2]
        key = line[3].strip()
        
        if key_map and key in key_map:
            key = key_map[key]
        elif key_map:
            continue
            
        if action == "press":
            if key_states[key]:
                print(f"Validation failed for {log}: Key {key} pressed while already pressed at frame {line[1]}")
                return False
            key_states[key] = True
        elif action == "release":
            if not key_states[key]:
                print(f"Validation failed for {log}: Key {key} released without being pressed at frame {line[1]}")
                return False
            key_states[key] = False
    
    for key, state in key_states.items():
        if state:
            print(f"Validation failed for {log}: Key {key} was never released")
            return False
    
    return True

def map_keys(log: str, from_path: str, to_path: str):
    """
    Given keys for gameplay, prepares key_log so that alphabetical and other
    keys are converted to integers 0, ..., 5, for left shift, a, x, ., ', 
    and right shift respectively. Any other key triggers are removed.

    Inputs: 
    log == file name of the key_log;
    from_old == True if read from original data then save elsewhere, False if 
        operates directly on preprocessed data;
    
    """
    print(f"map_keys: Reading key logs from {from_path} and writing to {to_path}.")
    
    os.makedirs(to_path, exist_ok=True)

    key_map = {"Key.shift":0,"a":1,"A":1,"x":2,"X":2,".":3,">":3,"'":4,'"':4,"Key.shift_r":5}

    def change_line(line: str):
        lst = line.split(" ")
        if lst[3] in key_map:
            lst[3] = str(key_map[lst[3]])
        else: # illegal key trigger 
            return None
        line = " ".join(lst)
        return line 
    
    # read in all data then write everything to a new file. truncate if exists
    
    from_path = os.path.join(from_path, log)

    with open(from_path) as f:
        lines = f.readlines()

    key_str = lines[0].split(' ')[3]
    if len(key_str) == 1 and ord(key_str) in range(48, 54):
        print("Key log already mapped. Nothing was changed.")
        return 

    new_lines = [ change_line(line) for line in lines]
    new_lines = [line for line in new_lines if line is not None]
    with open(os.path.join(to_path, log), 'w') as f:
        f.writelines(new_lines)
    return 

def trim_video(video: str, start: int, duration: int, video_from_path: str, key_from_path: str, video_to_path: str, key_to_path: str):
    """
    Trims video and adjusts time and frame stamps in key_log accordingly
    """
    video_path = os.path.join(video_from_path, video)
    key_log = video.replace(".mp4", ".txt").replace("capture", "key_log")
    key_log_path = os.path.join(key_from_path, key_log)

    print(f"trim_video: Reading video from {video_from_path}, key log from {key_from_path}, and writing video to {video_to_path}, key log to {key_to_path}.")
    os.makedirs(video_to_path, exist_ok=True)
    os.makedirs(key_to_path, exist_ok=True)

    trimmed_video_path = os.path.join(video_to_path, f"trimmed_{video}")
    trimmed_key_log_path = os.path.join(key_to_path, f"trimmed_{key_log}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = min(start + duration, total_frames)

    if start < 0 or start >= total_frames:
        raise ValueError(f"Invalid start: {start}.")
 
    if duration <= 0 or start + duration > total_frames:
        print(f"Warning: Adjusted duration to {end - start} frames")
    
    trimmed_frames = []
    for i in range(total_frames):
        _, frame = cap.read()
        
        if start <= i < end:
            trimmed_frames.append(frame) 
    cap.release()

    out = cv2.VideoWriter(trimmed_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (trimmed_frames[0].shape[1], trimmed_frames[0].shape[0]))
    
    for frame in trimmed_frames:
        out.write(frame)
    out.release()

    with open(key_log_path, 'r') as f:
        key_log_lines = f.readlines()

    adjusted_lines = []
    for line in key_log_lines:
        parts = line.split(' ')
        timestamp = float(parts[0])
        framestamp = float(parts[1])

        if 0 <= framestamp - start < duration:
            new_line = f"{timestamp - (start * (1/fps))} {framestamp - start} {parts[2]} {parts[3]}"
            adjusted_lines.append(new_line)

    with open(trimmed_key_log_path, 'w') as f:
        f.writelines(adjusted_lines)
    
    return (trimmed_video_path, trimmed_key_log_path)

def trim_video_batch(info_path: str, video_from_path: str, key_from_path: str, video_to_path: str, key_to_path: str):
    """
    Trims all videos and key logs in the given directories.
    """
    print(f"trim_video_batch: Reading video from {video_from_path}, key logs from {key_from_path}, and writing videos to {video_to_path}, key logs to {key_to_path}.")
    os.makedirs(video_to_path, exist_ok=True)
    os.makedirs(key_to_path, exist_ok=True)

    with open(info_path) as f:
        info = f.readlines()
    
    info = [line.split(' ') for line in info]

    for line in info:
        video_name = line[0]
        start = line[1]
        end = line[2]
        duration = end - start

        trim_video(video_name, start, duration, video_from_path=video_from_path, key_from_path=key_from_path, video_to_path=video_to_path, key_to_path=key_to_path)
    print(f"Processed {len(info)} videos and key logs")
    return
    
def retime_key_log(key_log: str, from_path: str, to_path: str, threshold: int=3, ):
    """
    Standardizes how long a key is pressed if it is a short press.
    e.g. make every short press == 3 frames
    """
    return NotImplementedError()

def key_log_to_array(log: str, from_path: str, show: bool=True, save: bool=False, reverse_time_axis: bool=True):
    """
    Converts a key_log to a 2D np.array of shape (6, frame_count)
    Example:
    [[0, 0, 0, 1, 1, 1],    --> keys (0, ..., 5)
     [0, 0, 0, 1, 1, 1],    |
     [1, 1, 0, 0, 0, 0],    |
     [1, 1, 0, 0, 0, 0],    v time (frames)
     [1, 1, 0, 0, 0, 0],
     [1, 0, 0, 0, 0, 0]]
    where 0 means key not pressed, and 1 means key pressed

    Note: option reverse_time_axis only effects the image displayed and/or saved
    the array returned is not affected 

    Inputs:
    log == file name of the key_log;
    from_path == path to the folder containing key_logs;
    show == True if display the visualization, False otherwise;
    save == True if save the displayed image, doesn't save if False; 
    reverse_time_axis == True if reverse the time axis of displayed and/or saved 
        image;
    
    Returns:
    a np.array of shape (total_frame_count, 6)
    """
    print(f"key_log_to_array: Reading key logs from {from_path}.")
    from_path = os.path.join(from_path, log)

    # gets the number of frames
    video_file = log.replace("key_log", "capture").replace("txt", "mp4")
    cap = cv2.VideoCapture(os.path.join("./capture", video_file))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    vis = np.zeros((frame_count, 6))
    with open(from_path) as f:
        lines = f.readlines()
        lines = [ line.split(' ') for line in lines]
    
    if ord(lines[0][3]) not in range(48, 54):
        raise ValueError("Invalid argument. Key not parsed. Call map_keys()")

    last_row = vis[0]

    j = 0
    frame_stamp = int(float(lines[0][1]))
    for i in range(len(vis)):
        if i < frame_stamp:
            vis[i] = last_row 
        elif i == frame_stamp:
            while i == frame_stamp:
                key = int(lines[j][3])
                last_row[key] = 1 if lines[j][2] == "press" else 0 
                j += 1
                if j == len(lines):
                    frame_stamp = float('inf')
                    break
                else:
                    frame_stamp = int(float(lines[j][1]))
            vis[i] = last_row
            
    
    if show or save:
        # expand the image horizontally for better visualization
        # original vis array not changed
        width = 360
        expanded_vis = np.zeros((vis.shape[0], width))
        for i in range(width):
            expanded_vis[:, i] = vis[:, i // (width // 6)]
        if reverse_time_axis:
            expanded_vis = expanded_vis[::-1,:]
        if save:
            save_dir = "./key_log_visualizations"
            if not os.path.isdir(save_dir):
                os.makedirs(save_dir)
            plt.imsave(os.path.join(save_dir, log.replace('txt', 'png')), expanded_vis, cmap='gray')
        if show:
            plt.imshow(expanded_vis, cmap='gray')
            plt.title(log)
            plt.show()
    
    return vis

def video_to_npy(video: str, from_path: str, to_path: str):
    """
    Converts a video frame-by-frame to a npy file for easy reading.
    """
    print(f"video_to_npy: Reading video from {from_path} and writing to {to_path}.")
    os.makedirs(to_path, exist_ok=True)

    from_path = os.path.join(from_path, video)
    cap = cv2.VideoCapture(from_path)
    frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    frames = np.array(frames)  # shape: (num_frames, height, width, 3)
    np.save(os.path.join(to_path, video.replace(".mp4", ".npy")), frames)

    return 

def key_log_to_npy(log: str, from_path: str, to_path: str):
    """
    Converts a key log to a npy file for easy reading.
    """
    print(f"key_log_to_npy: Reading video from {from_path} and writing to {to_path}.")
    os.makedirs(to_path, exist_ok=True)

    arr = key_log_to_array(log, from_path=from_path, show=False, save=False)

    np.save(os.path.join(to_path, log.replace(".txt", ".npy")), arr)

    return 


logs_path = "./key_log"
capture_path = "./capture"
# | |
# V V
preprop_logs_path = "./key_log_preprop"
preprop_capture_path = "./capture_preprop"
# | |
# V V
npy_capture_path = "./npy_capture"
npy_logs_path = "./npy_key_log"

def main():
    logs = os.listdir(logs_path)
    logs = [ log for log in logs if log[0] != '.' ] #remove .DS_Store

    """
    TODO:
    1. Validate key logs
    2. Trim videos and key logs
    3. Map the keys for each key log
    4. Save each video and key log to npy files
    5. (Optional) Create visualizations of key logs
    """

    for log in logs:
        if not validation(log, from_path=logs_path): # validates key logs
            return 0
    
    trim_video_batch("./capture/trim_info.txt", capture_path, logs_path, preprop_logs_path, preprop_capture_path)
    for log in logs:
        map_keys(log, from_path=preprop_logs_path, to_path=preprop_logs_path) # map keys to integers
        key_log_to_array(log, from_path=preprop_logs_path, show=False, save=True) # visualization
        video_to_npy(log.replace("key_log", "capture").replace(".txt", ".mp4"), from_path=preprop_capture_path, to_path=npy_capture_path)
        key_log_to_npy(log, from_path=preprop_logs_path, to_path=npy_logs_path)
    

if __name__ == "__main__":
    main()
    