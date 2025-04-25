import numpy as np 
import cv2 
from time import time, sleep
from mss import mss 
import imageio
import threading
from pynput import keyboard

def map_keys(key_log):
    """
    Given keys for gameplay, prepares key_log so that alphabetical and other
    keys are converted to integers 0, ..., 5
    """
    return NotImplementedError()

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

def key_log_to_array(key_log):
    """
    Converts a key_log to a 2D np.array of shape (6, frame_count)
    Example:
    [[0, 0, 0, 1, 1, 1, 0, 0, ],    --> time (frame)
     [0, 0, 0, 1, 1, 1, 0, 0, ],    |
     [1, 1, 0, 0, 0, 0, 0, 0, ],    |
     [0, 0, 0, 0, 0, 0, 1, 1, ],    v keys (0, ..., 5)
     [0, 0, 0, 0, 0, 0, 0, 0, ],
     [0, 0, 0, 0, 0, 0, 0, 0, ]]
    where 0 means key not pressed, and 1 means key pressed
    """
    return NotImplementedError()