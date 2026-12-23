import open3d as o3d
import numpy as np

def backproject(depth, K):
    H, W = depth.shape
    v,u = np.indices((H,W))
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2] 
    X = (u - cx) * depth / fx
    Y = (v - cy) * depth / fy
    Z = depth

    mask = np.isfinite(depth)
    pts = np.stack([X[mask], Y[mask], Z[mask]], axis=1)
    uv = np.stack([u[mask], v[mask]], axis=1)

    return (pts, uv)

