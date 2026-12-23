# This loads TUM data for the most part.

import os
import math
import cv2
import numpy as np
from dataclasses import dataclass

# camera intrinsics? i'm not exactly sure what these are just yet...
FX = 517.306408
FY = 516.469215
CX = 318.643040
CY = 255.313989

def read_txt(path: str):
    l = []
    with open(path) as f:
        # TODO: python throws error if line is just blank. 
        for line in f:
            if line[0] == '#':
                continue
            else:
                # A line in TUM format is usually like [timestamp] [attribute1] [attribute2] ..... 
                # so return back a list of tuples, first elem of tuple being timestamp, and second elem being a list of the attribute after
                parts = line.split()
                l.append((float(parts[0]), parts[1:]))
    return l

# input: path to a depth PNG
# output: numpy array of shape (480,640), dtype float32
def load_depth(path: str):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    # TODO: astype is not a known attribute of None
    depth_m = image.astype(np.float32) / 5000.0
    depth_m[image == 0] = np.nan
    return depth_m

def load_rgb(path: str):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None: 
        raise FileNotFoundError(path)
    return image

# load_depth("data/rgbd_dataset_freiburg1_room/depth/1305031910.771502.png")

# try to associate each rgb entry with a depth entry, with some leniency for different in their timestamps.
def associate(rgb_entries, depth_entries, max_diff=0.02):
    l = []
    depth_ts = np.array([d[0] for d in depth_entries])
    for rgb_entry in rgb_entries:
        i = np.argmin(np.abs(depth_ts - rgb_entry[0]))
        if abs(depth_ts[i] - rgb_entry[0]) <= max_diff :
            d_ts, d_rest = depth_entries[i]
            l.append((rgb_entry[0], rgb_entry[1][0] , d_ts, d_rest[0]))
    return l

@dataclass 
class Frame:
    timestamp: float
    rgb_path: str
    depth_path: str

# given a data directory, return back a list of frames with the associated rgb/depth pairs from it
def load_frames(data_dir: str):
    rgb = read_txt(f"{data_dir}/rgb.txt")
    depth = read_txt(f"{data_dir}/depth.txt")
    assoc = associate(rgb, depth)
    return [
        Frame(r_ts, os.path.join(data_dir, r_rel), os.path.join(data_dir, d_rel))
        for r_ts, r_rel, _, d_rel in assoc
    ]

def quat_to_rot(qx,qy,qz,qw):
    n = math.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    x,y,z,w = qx/n,qy/n,qz/n,qw/n
    R = [[1 - 2*(y**2 + z**2), 2*(x*y - z*w), 2*(x*z + y*w)],
         [2*(x*y + z*w), 1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
         [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x**2 + y**2)]]
    return R 

def load_groundtruth(data_dir: str): 
    gt = {}
    l = read_txt(f"{data_dir}/groundtruth.txt")
    for entry in l:
        ts, rest = entry
        tx,ty,tz,qx,qy,qz,qw = map(float, rest)
        T = np.zeros((4,4))
        T[:3, :3] = quat_to_rot(qx,qy,qz,qw)
        T[:3, 3] = [tx,ty,tz]
        T[3,3] = 1
        gt[ts] = T
    return gt

# intrinsics 
def K():
    return np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)   
