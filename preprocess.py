import numpy as np 
import cv2 
import os
import matplotlib.pyplot as plt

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
    print(f"map_keys: {log} {from_path} ==> {to_path}.")
    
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

def trim_video(video: str, start: int, duration: int, video_from_path: str, video_to_path: str, key_from_path: str=None, key_to_path: str=None):
    """
    Trims video and adjusts time and frame stamps in key_log accordingly.
    Automatically crops video to the center if video size is not 128x224.
    
    Note: If key_from_path is not given, does not adjust key_log.
    """
    video_path = os.path.join(video_from_path, video)
    key_log = video.replace(".mp4", ".txt").replace("capture", "key_log")
    if key_from_path is not None:
        key_log_path = os.path.join(key_from_path, key_log)
    else:
        key_log_path = None

    print(f"trim_video: {video} {video_from_path} ==> {video_to_path}.")
    os.makedirs(video_to_path, exist_ok=True)
    if key_to_path is not None:
        os.makedirs(key_to_path, exist_ok=True)

    trimmed_video_path = os.path.join(video_to_path, f"trimmed_{video}")
    if key_to_path is not None:
        trimmed_key_log_path = os.path.join(key_to_path, f"trimmed_{key_log}")
    else:
        trimmed_key_log_path = None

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
            if frame.shape[0] != 224:
                # auto-crop to 128x224
                # {'top':65, 'left':352, 'width':256, 'height':448}, down by 2x
                frame = frame[:224, 176:304, :]
            
            assert frame.shape[0] == 224 and frame.shape[1] == 128
            trimmed_frames.append(frame) 
    cap.release()

    out = cv2.VideoWriter(trimmed_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (trimmed_frames[0].shape[1], trimmed_frames[0].shape[0]))
    
    for frame in trimmed_frames:
        out.write(frame)
    out.release()

    if key_log_path is not None:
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
    
def retime_key_log(key_log: str, from_path: str, to_path: str, threshold: int=3, ):
    """
    Standardizes how long a key is pressed if it is a short press.
    e.g. make every short press == 3 frames
    """
    return NotImplementedError()

def key_log_to_array(log: str, from_path: str, trim_info: tuple[int, int]=None, show: bool=True, save: bool=False, reverse_time_axis: bool=True):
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

    Note: reverse_time_axis only effects the image displayed and/or saved
    the array returned is not affected; 
    show == True if display the visualization, False otherwise;
    save == True if save the displayed image, doesn't save if False; 

    Note: if trim_info is provided, trims the key log. The tuple would be 
    interpreted as (start frame inclusive, end frame exclusive)

    Returns:
    a np.array of shape (total_frame_count, 6)
    """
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
        
    if trim_info is not None:
        vis = vis[trim_info[0]:trim_info[1], :]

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

def key_log_to_npy(log: str, from_path: str, to_path: str, trim_info: tuple[int, int]=None, visualization: bool=False):
    """
    Converts a key log to a npy file for easy reading.

    Note: if trim_info is provided, performs trim when saving to npy. The tuple 
    is interpreted as (start frame inclusive, end frame exclusive), 
    """
    print(f"key_log_to_npy: {log} {from_path} ==> {to_path}.")
    os.makedirs(to_path, exist_ok=True)

    arr = key_log_to_array(log, trim_info=trim_info, from_path=from_path, show=False, save=visualization)

    np.save(os.path.join(to_path, log.replace(".txt", ".npy")), arr)

    return 


# copied from test_model.py
# Commented out video to npy conversion function
def video_to_npy(video_path: str, output_path: str):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    frames = np.array(frames)
    np.save(output_path, frames)
    print(f"Saved {len(frames)} frames to {output_path}")


# Commented out directory processing logic
def process_all_mp4_in_directory(mp4_dir, output_dir):
    # Loop through all mp4 files in the given directory
    for filename in os.listdir(mp4_dir):
        if filename.endswith(".mp4"):
            video_path = os.path.join(mp4_dir, filename)
            
            # Get the base filename without extension
            base_filename = os.path.splitext(filename)[0]
            
            # Define paths for output video .npy and label .npy
            video_npy_path = os.path.join(output_dir, f"{base_filename}.npy")
            # label_path = os.path.join(label_dir, f"key_log-{base_filename}.npy")
            
            # Check if the .npy file already exists, skip if it does
            if not os.path.exists(video_npy_path):
                os.makedirs(output_dir, exist_ok=True)
                video_to_npy(video_path, video_npy_path)
                
logs_path = "./key_log"
capture_path = "./capture"
# | |
# V V
preprop_logs_path = "./key_log_preprop"
preprop_capture_path = "./capture_preprop"

def main():
    logs = os.listdir(logs_path)
    logs = [ log for log in logs if log[0] != '.' ] #remove .DS_Store

    """
    TODO:
    1. Validate key logs
    2. Trim (and crop) videos
    3. Map the keys for each key log
    4. Trim and save each key log to npy files
    5. (Optional) Create visualizations of key logs
    """

    # 1. Validate
    for log in logs:
        if not validation(log, from_path=logs_path): # validates key logs
            return 0
    
    with open("./capture/trim_info.txt") as f:
        trim_info = f.readlines()
    trim_info = [line.split(' ') for line in trim_info]
    trim_info_dict = dict()
    for info in trim_info:
        name = info[0].removeprefix("capture-").removesuffix(".mp4")
        trim_info_dict[name] = (int(info[1]), int(info[2])) # start, end
    
    # 2. Trim (and crop) videos
    # 3. Map keys
    # 4. Trim and save keys
    for log in logs:
        name = log.removeprefix("key_log-").removesuffix(".txt")
        trim_info_tup = trim_info_dict[name]
        map_keys(log, from_path=logs_path, to_path=preprop_logs_path) # map keys to integers
        trim_video(f"capture-{name}.mp4", trim_info_tup[0], trim_info_tup[1]-trim_info_tup[0], video_from_path=capture_path, video_to_path=preprop_capture_path)
        key_log_to_npy(log, from_path=preprop_logs_path, to_path=preprop_logs_path, trim_info=trim_info_tup, visualization=True)
        print() 
    
    print(f"Processed {len(logs)} video-key_log pairs.")

if __name__ == "__main__":
    # uncomment main() to preprocess data
    # main()
    
    # optionally, convert trimmed videos to npy
    process_all_mp4_in_directory(preprop_capture_path, "./capture_preprop_npy")
    