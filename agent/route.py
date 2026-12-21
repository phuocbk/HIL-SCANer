# Route geometry extracted from collect_hdsac_score_eval.py; annotations removed for Python 3.6.
import math
from pathlib import Path
import numpy as np

class ScenarioPolylineRoute:
    """Piecewise-linear route for curved skill scenarios."""

    def __init__(self, waypoint_text):
        points = []
        for item in waypoint_text.split(';'):
            item = item.strip()
            if not item:
                continue
            values = [value.strip() for value in item.split(',')]
            if len(values) != 2:
                raise ValueError(f'Invalid route waypoint {item!r}; expected x,y pairs separated by semicolons.')
            points.append((float(values[0]), float(values[1])))
        if len(points) < 2:
            raise ValueError('--route-waypoints requires at least two x,y points.')
        self.xy = np.asarray(points, dtype=np.float64)
        self.delta = np.diff(self.xy, axis=0)
        self.segment_length = np.linalg.norm(self.delta, axis=1)
        if np.any(self.segment_length < 0.001):
            raise ValueError('Adjacent --route-waypoints must be distinct.')
        self.tangent = self.delta / self.segment_length[:, None]
        self.cumulative = np.concatenate((np.zeros(1), np.cumsum(self.segment_length)))
        self.length = float(self.cumulative[-1])
        self.path = Path('scenario-route-waypoints')

    @staticmethod
    def _angle_delta(reference, heading):
        return float((reference - heading + math.pi) % (2.0 * math.pi) - math.pi)

    def _point_at(self, distance):
        distance = float(np.clip(distance, 0.0, self.length))
        index = min(int(np.searchsorted(self.cumulative, distance, side='right') - 1), len(self.segment_length) - 1)
        local = (distance - float(self.cumulative[index])) / float(self.segment_length[index])
        return self.xy[index] + local * self.delta[index]

    def live_values(self, x, y, heading):
        position = np.asarray([float(x), float(y)], dtype=np.float64)
        relative = position[None, :] - self.xy[:-1]
        local = np.sum(relative * self.tangent, axis=1)
        local = np.clip(local, 0.0, self.segment_length)
        projection = self.xy[:-1] + local[:, None] * self.tangent
        distance_sq = np.sum((projection - position[None, :]) ** 2, axis=1)
        index = int(np.argmin(distance_sq))
        route_s = float(self.cumulative[index] + local[index])
        tangent_x, tangent_y = map(float, self.tangent[index])
        offset_x, offset_y = position - projection[index]
        lane_gap = tangent_y * float(offset_x) - tangent_x * float(offset_y)
        reference_heading = math.atan2(tangent_y, tangent_x)
        road_angle = self._angle_delta(reference_heading, float(heading))
        route_points = []
        cos_h, sin_h = (math.cos(heading), math.sin(heading))
        for lookahead in (10.0, 20.0, 30.0):
            target_x, target_y = self._point_at(route_s + lookahead)
            dx, dy = (float(target_x) - float(x), float(target_y) - float(y))
            forward = cos_h * dx + sin_h * dy
            left = -sin_h * dx + cos_h * dy
            route_points.append((forward, left))
        return (float(lane_gap), float(lane_gap), float(road_angle), np.asarray(route_points, dtype=np.float32), math.sqrt(float(distance_sq[index])))

    def local_path_points(self, x, y, heading, count, horizon_m):
        position = np.asarray([float(x), float(y)], dtype=np.float64)
        relative = position[None, :] - self.xy[:-1]
        local = np.clip(np.sum(relative * self.tangent, axis=1), 0.0, self.segment_length)
        projection = self.xy[:-1] + local[:, None] * self.tangent
        distance_sq = np.sum((projection - position[None, :]) ** 2, axis=1)
        index = int(np.argmin(distance_sq))
        route_s = float(self.cumulative[index] + local[index])
        cos_h, sin_h = (math.cos(heading), math.sin(heading))
        points = []
        for lookahead in np.linspace(horizon_m / count, horizon_m, count):
            target_x, target_y = self._point_at(route_s + float(lookahead))
            dx, dy = (float(target_x) - float(x), float(target_y) - float(y))
            points.append((cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy))
        return np.asarray(points, dtype=np.float32)
