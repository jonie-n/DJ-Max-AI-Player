import numpy as np 
import cv2 
import os
import matplotlib.pyplot as plt
from time import time, sleep
from mss import mss 
import imageio
import threading
from pynput import keyboard

logs_path = "./key_log"
capture_path = "./capture"
new_path = "./key_log_preprop"

def validation(log: str, from_old: bool=True):
    """
    Checks that keys left shift, a, x, ., ', and right shift are closed, 
    i.e. every press is followed by a release. Returns False if this 
    validation fails, and True otherwise.
    """
    raise NotImplementedError()

def map_keys(log: str, from_old: bool=True):
    """
    Given keys for gameplay, prepares key_log so that alphabetical and other
    keys are converted to integers 0, ..., 5, for left shift, a, x, ., ', 
    and right shift respectively. Any other key triggers are removed.

    Inputs: 
    log == file name of the key_log;
    from_old == True if read from original data then save elsewhere, False if 
        operates directly on preprocessed data;
    
    """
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
    
    if from_old:
        from_path = os.path.join(logs_path, log)
    else:
        from_path = os.path.join(new_path, log)

    with open(from_path) as f:
        lines = f.readlines()

    key_str = lines[0].split(' ')[3]
    if len(key_str) == 1 and ord(key_str) in range(48, 54):
        print("Key log already mapped. Nothing was changed.")
        return 

    new_lines = [ change_line(line) for line in lines]
    new_lines = [line for line in new_lines if line is not None]
    with open(os.path.join(new_path, log), 'w') as f:
        f.writelines(new_lines)
    
    return 

def trim_video(video, key_log, start, duration):
    """
    Trims video and adjust time and frame stamps in key_log accordingly
    """
    return NotImplementedError()

def retime_key_log(key_log, threshold):
    """
    Standardizes how long a key is pressed if it is a short press.
    e.g. make every short press == 3 frames
    """
    return NotImplementedError()

def key_log_to_array(log: str, from_old: bool=True, show: bool=True, save: bool=False, reverse_time_axis: bool=True):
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
    from_old == True if read from original data then save elsewhere, False if 
        operates directly on preprocessed data;
    show == True if display the visualization, False otherwise;
    save == True if save the displayed image, doesn't save if show is False; 
    reverse_time_axis == True if reverse the time axis of displayed and/or saved 
        image;
    
    Returns:
    a np.array of shape (total_frame_count, 6)
    """
    if from_old:
        from_path = os.path.join(logs_path, log)
    else:
        from_path = os.path.join(new_path, log)

    # gets the number of frames
    video_file = log.replace("key_log", "capture").replace("txt", "mp4")
    cap = cv2.VideoCapture(os.path.join(capture_path, video_file))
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

def main():
    if not os.path.isdir(new_path):
        os.makedirs(new_path)

    logs = os.listdir(logs_path)
    logs = [ log for log in logs if log[0] != '.' ] #remove .DS_Store
    for log in logs:
        map_keys(log, from_old=True) # map keys to integers
        key_log_to_array(log, from_old=False, show=False, save=True)
    

if __name__ == "__main__":
    main()
    