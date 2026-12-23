# NOTE: Do RGB-D odometry with feature PnP + RANSAC (ORB) 
# Reduce drift a bit (tiny sliding-window refine or a simple pose-graph)
# Output: results/trajectory.txt (TUM format)
import cv2
import numpy as np
import open3d as o3d
from src.utils import backproject
from scipy.spatial.transform import Rotation
from src.io_tum import load_rgb, load_depth

MIN_INLIERS = 50

# takes BGR image, returns (keypoints, descriptors)
def detect_orbs(rgb, nfeatures=2000):
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) # converts image to grayscale, since ORB works best on that.
    orb = cv2.ORB_create(nfeatures=nfeatures) # create an ORB object with our specific params. Can be fine-tuned later.
    kp, desc = orb.detectAndCompute(gray, None) # detect and compute keypionts and descriptions.
    # kp stores an array of locations where ORB detects corners. desc holds a description of the local map in relation to a location in kp.
    return kp, desc

# given a desc1 and desc2, return back pairs that have a strong enough match according to the hamming distance
def match_orbs(desc1, desc2, ratio=0.7):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False) # brute force matcher. compare every descriptor with every other descriptor based on their hamming distance (number of differing bits, essentially).
    matches = bf.knnMatch(desc1, desc2, k=2) # k-nearest neighbours match: for each elem in desc1, find k closest descriptors in desc2 (in this case, 2)
    # returns back a list of length len(desc1). each elem is 2 DMatch objects represeting the pair from b4
    # DMatch has three attribvutes: queryIdx, trainIdx, distance
    # so we're storing the two best matches for each desc in desc1.
    good = []
    for pair in matches: 
        m,n = pair 
        # is the first-best match *significantly* better than the second one? (lowe's ratio test)
        if m.distance < ratio * n.distance:
            # if so, keep the first-best match.
            good.append(m)
    # return the indices back for all the passing matches.
    return [(m.queryIdx, m.trainIdx) for m in good]

def estimate_relative_pose(kp1, kp2, matches, depth1, K):
    # get intrinsics
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    H, W = depth1.shape

    P3d = [] # 3d projection from kp1
    p2d = [] # 2d pixel from kp2
    for i1, i2 in matches:
        u1, v1 = kp1[i1].pt
        u2, v2 = kp2[i2].pt

        ui = min(max(int(round(u1)), 0), W - 1) # clamp pixel values to between 0 and width/height of image, round to int
        vi = min(max(int(round(v1)), 0), H - 1) # ditto
        d = depth1[vi, ui]
        if not np.isfinite(d): # if depth is not finite, we can't backproject. ignore and continue
            continue

        P3d.append([(u1 - cx) * d / fx, (v1 - cy) * d / fy, d]) # backproject, add to P3d
        p2d.append([u2, v2])

    P3d = np.asarray(P3d, dtype=np.float64)
    p2d = np.asarray(p2d, dtype=np.float64)

    # Perspective n-point: given 3d points and where they appear in a new 2d image, where is the camera?
    # effectively you enter in n-3d points of a previous image and their corresponding 2d image projection on a new image. 
    # pnp calculates the R and t matrices in order to solve the question of how the camera has changed position and orientation.
    # PnP RANSAC uses a minimal solver to gen. candidate R&t, calculate projection error, refines solution, and then selects
    # the best solution (using RANSAC to some extent)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(P3d, p2d, K, None, reprojectionError=3.0, iterationsCount=200, confidence=0.999)
    if not ok:
        return None, None, None

    # Rodrigues is just another way to represent the rotation matrix for convenience
    R, _ = cv2.Rodrigues(rvec) # conv. back to rotation matrix
    return R, tvec.ravel(), inliers.ravel()

def run_tracking(frames, K):
    T_world_prev = np.identity(4)
    poses = [(frames[0].timestamp, T_world_prev)]
    kp_prev, desc_prev = detect_orbs(load_rgb(frames[0].rgb_path))

    for i in range(1, len(frames)):
        kp_cur, desc_cur = detect_orbs(load_rgb(frames[i].rgb_path))
        matches = match_orbs(desc_prev, desc_cur)

        depth_prev = load_depth(frames[i - 1].depth_path)

        R, t, inliers = estimate_relative_pose(
            kp_prev, kp_cur, matches, depth_prev, K)

        if R is None or len(inliers) < MIN_INLIERS:
            T_world_cur = T_world_prev
        else:
            T_rel = np.eye(4)
            T_rel[:3, :3] = R
            T_rel[:3, 3] = t
            T_world_cur = T_world_prev @ np.linalg.inv(T_rel)

        poses.append((frames[i].timestamp, T_world_cur))
        kp_prev, desc_prev, T_world_prev = kp_cur, desc_cur, T_world_cur

    return poses

def rot_to_quat(R):
    return Rotation.from_matrix(R).as_quat()

def save_trajectory(poses, path):
    with open(path, "w") as f:
        for ts, T in poses:
            tx, ty, tz = T[:3, 3]
            R = T[:3, :3]
            qx, qy, qz, qw = rot_to_quat(R)
            f.write(f"{ts:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

