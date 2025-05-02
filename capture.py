import numpy as np 
import cv2 
from time import time, sleep
from mss import mss 
import imageio
import threading
from pynput import keyboard

"""
Records screen and keyboard triggers during gameplay.
Assuming video framerate is 30FPS **DO NOT CHANGE FPS** 
The top left corner of the computer screen is recorded, with 
resolution 128x224 and 30FPS. Meanwhile, key triggers are also recorded.

To start recording, use:
    python3 capture.py 
To stop and save recording, click on the preview window then press:
    q 
To stop and not save recording, click on the preview window then press:
    s

Key logs are formatted as:
    [timestamp] [framestamp] [action] [key]
    11.210010766983032 336.0 press a 
    11.294611930847168 338.0 release a 
Timestamps are exact moment (in seconds) when the key is triggered.
Framestamps are exact frame in the video when the key is triggered, which might 
be more useful for training because the model would take in one frame at a time 
and make a movement, if any. White frames are inserted at the beginning of 
videos to ensure synchronization.

Note: If a key is pressed while SHIFT is pressed, the [key] entry might be 
incorrect. e.g. "a" => "A". We need to preprocess the data before training.

Note: In DJMax, 4+2 keys are used. Those are "a", "x", ".", "'", left and right 
shift on my machine. Players can rebind these keys. We might want to use 
numbers like "0", "1", ..., "5" for training purposes.

Note: If we trim the videos, we need to adjust time and frame stamps of key logs 
accordingly. Also, we might want to crop the video, enhance contrast, or do any 
preprocessing needed to improve robustness of the model.
"""

running = True 
latest_frame = None 
start_time = None
fps = 30
key_log = []
frame_time_log = []
frames = []

def start_mss_screen_record():
    """
    Starts the screen recording thread, then returns the Thread object
    """
    def mms_screen_record():
        global latest_frame, start_time, running

        sct = mss()
        while running:
            # tic = time()
            frame = sct.grab({'top':65, 'left':352, 'width':256, 'height':448})
            # latest_frame = np.array(frame)[::4,::4,:3]
            
            # a faster conversion:
            latest_frame = np.frombuffer(frame.rgb, dtype=np.uint8).reshape((frame.height, frame.width, 3))[::4,::4,:].copy()

            frames.append(latest_frame)
            frame_time_log.append(time())
            # print(f"frame time {(time() - tic)*1000:.4f}ms, rate {1/(time() - tic):.4f} fps",end='\r')
            
    capture = threading.Thread(target=mms_screen_record)
    capture.start()
    return capture
        
def start_keyboard_record():
    """
    Starts the keyboard recording thread, then returns the Thread object
    """
    def on_press(key):
        if not running:
            return False
        try:
            key_str = key.char
        except AttributeError:
            key_str = str(key)
        key_log.append((time() - start_time, "press", key_str))

    def on_release(key):
        if not running:
            return False
        try:
            key_str = key.char 
        except AttributeError:
            key_str = str(key)
        key_log.append((time() - start_time, "release", key_str))

    # Collect events until released
    # ...or, in a non-blocking fashion:
    listener = keyboard.Listener(
        on_press=on_press,
        on_release=on_release)
    listener.start()
    return listener

def save_video():
    """
    Saves the recorded screenshots to a continuous video (semi-nearest-frame).
    """
    global frame_time_log, fps, frames
    writer = imageio.get_writer(f"capture-{start_time}.mp4", fps=fps, codec='libx264', quality=8)
    frame_duration = 1/fps
    frame_time_log = [t - start_time for t in frame_time_log]
    assert len(frames) == len(frame_time_log)
    frames.insert(0, np.ones(frames[0].shape).astype(np.uint8)*255)
    frame_time_log.insert(0, 0)

    i = 0
    tgk_frame_time = 0
    while i < len(frames)-1:
        if frame_time_log[i+1] > tgk_frame_time:
            # frame = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
            writer.append_data(frames[i], {'duration': frame_duration})
            tgk_frame_time += frame_duration
        else:
            while i < len(frames)-1 and frame_time_log[i+1] <= tgk_frame_time:
                i += 1
            
    writer.close()

def main():
    global latest_frame, running, start_time, fps
    start_time = time()
    
    screen_capture = start_mss_screen_record()
    keyboard_capture = start_keyboard_record()

    while running:
        if latest_frame is not None:
            cv2.imshow("screen", cv2.cvtColor(latest_frame, cv2.COLOR_RGB2BGR))
            k = cv2.waitKey(1)
            if k == ord('q'): # quit normally
                running = False
                break
            elif k == ord('s'): # stop recording, no saving
                print("Stopping recording")
                running = False
                cv2.destroyAllWindows()
                screen_capture.join()
                sleep(2)
                control = keyboard.Controller()
                control.press('q')
                keyboard_capture.join()
                exit(0)
    
    cv2.destroyAllWindows()
    frame_time = 1/fps
    print("Saving key entries")
    with open(f"key_log-{start_time}.txt", "w") as f:
        for entry in key_log:
            f.write(f"{entry[0]} {entry[0] // frame_time} {entry[1]} {entry[2]} \n")
    screen_capture.join()
    sleep(2)
    control = keyboard.Controller()
    control.press('q')
    keyboard_capture.join()
    print("Saving video")
    save_video()

if __name__ == "__main__":
    main()