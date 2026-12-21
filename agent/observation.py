"""The retained models use path100 (444 values), not paper444 or legacy254.

Inputs must already be in the same coordinate system and units as training.
This module does not estimate position or calibrate a QCar actuator.
"""
import math
import numpy as np


def lidar_bins(angles_rad, distances_m, max_range_m=80.0):
    angles = np.asarray(angles_rad, dtype=np.float64)
    distances = np.asarray(distances_m, dtype=np.float64)
    if angles.ndim != 1 or angles.shape != distances.shape:
        raise ValueError('LiDAR angles and distances must be matching 1-D arrays')
    if not math.isfinite(max_range_m) or max_range_m <= 0:
        raise ValueError('Invalid LiDAR maximum range')
    valid = np.isfinite(angles) & np.isfinite(distances) & (distances > 0) & (distances <= max_range_m)
    indices = (((angles[valid] + math.pi) % (2 * math.pi)) / (2 * math.pi) * 240).astype(int) % 240
    bins = np.ones(240, dtype=np.float32)
    np.minimum.at(bins, indices, distances[valid] / max_range_m)
    return bins, int(valid.sum()) >= 10


def path100(speed_mps, lane_gap_m, road_heading_error_rad, steering_feedback_rad,
            lidar_normalized, local_path_ego_m, steering_full_scale_rad=3.490658504,
            horizon_m=50.0):
    rays = np.asarray(lidar_normalized, dtype=np.float32)
    path = np.asarray(local_path_ego_m, dtype=np.float32)
    scalars = np.asarray([speed_mps, lane_gap_m, road_heading_error_rad,
                          steering_feedback_rad, steering_full_scale_rad, horizon_m])
    if (rays.shape != (240,) or path.shape != (100, 2) or
            not np.isfinite(rays).all() or not np.isfinite(path).all() or
            not np.isfinite(scalars).all() or steering_full_scale_rad <= 0 or horizon_m <= 0):
        raise ValueError('Invalid path100 inputs')
    if np.any(rays < 0) or np.any(rays > 1):
        raise ValueError('LiDAR bins must be normalized to [0, 1]')
    common = [np.clip(speed_mps * 3.6 / 100.0, -1.0, 1.5),
              np.clip(lane_gap_m / 5.0, -2.0, 2.0),
              np.clip(road_heading_error_rad / math.pi, -1.0, 1.0),
              np.clip(steering_feedback_rad / max(steering_full_scale_rad, 1e-6), -1.0, 1.0)]
    # Preserve source float64 division before conversion back to float32.
    return np.concatenate([common, rays, (path / np.asarray([horizon_m, 10.0])).reshape(-1)]).astype(np.float32)
