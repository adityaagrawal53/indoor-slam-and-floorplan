# Take every frame's back-projected point cloud,
# transform into world coords using frame pose
# concat all into one point cloud
from src.io_tum import quat_to_rot, load_rgb, load_depth
from src.utils import backproject
import numpy as np
import open3d as o3d

def load_trajectory(path):
    poses = []
    with open(path) as f: 
        for line in f:
            if line[0] == '#':
                continue
            else:
                # A line in TUM format is usually like [timestamp] [attribute1] [attribute2] ..... 
                # so return back a list of tuples, first elem of tuple being timestamp, and second elem being a list of the attribute after
                ts, tx, ty, tz, qx, qy, qz, qw = map(float, line.split())
                T = np.zeros((4,4))
                T[:3, :3] = quat_to_rot(qx, qy, qz, qw)
                T[:3, 3] = [tx,ty,tz]
                T[3,3] = 1
                poses.append((ts, T))
    return poses

def voxel_downsample(pts, cols, voxel_size):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    return np.asarray(pcd.points), np.asarray(pcd.colors)

def fuse_cloud(frames, poses, K, stride=5, voxel_size=0.01):
    pts = []
    cols = []
    for i in range(0, len(frames), stride):
        depth, rgb = load_depth(frames[i].depth_path) , load_rgb(frames[i].rgb_path) 
        d = depth.copy()
        d[(d < 0.5) | (d > 4.0)] = np.nan
        pts_cam, uv = backproject(d, K)
        T_world = poses[i][1]
        R = T_world[:3, :3]
        t = T_world[:3, 3]
        pt = pts_cam @ R.T + t
        col = rgb[uv[:, 1], uv[:, 0]][:, ::-1] / 255.0

        pts.append(pt)
        cols.append(col)

    pts = np.concatenate(pts, axis=0)
    cols = np.concatenate(cols, axis=0)
    pts, cols = voxel_downsample(pts, cols, voxel_size)
    return pts, cols

