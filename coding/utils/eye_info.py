import numpy as np
from dataclasses import dataclass

@dataclass
class OcularIndices:
    LEFT_OUTER = [33]
    LEFT_INNER = [133]
    LEFT_DOWN = [7, 163, 144, 145, 153, 154, 155]
    LEFT_UP = [246, 161, 160, 159, 158, 157, 173]
    RIGHT_OUTER = [263]
    RIGHT_INNER = [362]
    RIGHT_DOWN = [249, 390, 373, 374, 380, 381, 382]
    RIGHT_UP = [466, 388, 387, 386, 385, 384, 398]

    LEFT_WIDTH = [33, 133]
    LEFT_HORIZONTAL_0 = [145, 159]
    LEFT_HORIZONTAL_1 = [144, 160]
    LEFT_HORIZONTAL_2 = [153, 158]

    RIGHT_WIDTH = [263, 362]
    RIGHT_HORIZONTAL_0 = [374, 386]
    RIGHT_HORIZONTAL_1 = [373, 387]
    RIGHT_HORIZONTAL_2 = [380, 385]

    LEFT_BALL = [468]
    RIGHT_BALL = [473]

class OcularAttributeProcessor:
    def __init__(self, facial_landmarks):
        self.INDICES = OcularIndices()
        self.landmarks = facial_landmarks

        self.left_width = self._calculate_distance(*self.INDICES.LEFT_WIDTH)
        self.right_width = self._calculate_distance(*self.INDICES.RIGHT_WIDTH)

        self.left_h0 = self._calculate_distance(*self.INDICES.LEFT_HORIZONTAL_0)
        self.left_h1 = self._calculate_distance(*self.INDICES.LEFT_HORIZONTAL_1)
        self.left_h2 = self._calculate_distance(*self.INDICES.LEFT_HORIZONTAL_2)

        self.right_h0 = self._calculate_distance(*self.INDICES.RIGHT_HORIZONTAL_0)
        self.right_h1 = self._calculate_distance(*self.INDICES.RIGHT_HORIZONTAL_1)
        self.right_h2 = self._calculate_distance(*self.INDICES.RIGHT_HORIZONTAL_2)

        self.left_openness = (self.left_h0 + self.left_h1 + self.left_h2) / (self.left_width + 1e-8)
        self.right_openness = (self.right_h0 + self.right_h1 + self.right_h2) / (self.right_width + 1e-8)

        self.left_center = self._calculate_center(*self.INDICES.LEFT_WIDTH)
        self.right_center = self._calculate_center(*self.INDICES.RIGHT_WIDTH)

        self.left_ball = self.landmarks[:, self.INDICES.LEFT_BALL[0]]
        self.right_ball = self.landmarks[:, self.INDICES.RIGHT_BALL[0]]

        self.left_ball_direction = (self.left_ball - self.left_center) / (self.left_width[:, None] + 1e-8)
        self.right_ball_direction = (self.right_ball - self.right_center) / (self.right_width[:, None] + 1e-8)

        self.left_eye_direction = self._calculate_direction(*self.INDICES.LEFT_WIDTH)
        self.right_eye_direction = self._calculate_direction(*self.INDICES.RIGHT_WIDTH)

        self.left_ball_movement_distance = self._compute_distance(self.left_ball, self.left_center)
        self.right_ball_movement_distance = self._compute_distance(self.right_ball, self.right_center)

        self.left_ball_movement_direction = self._compute_direction(self.left_ball,
                                                                    self.left_center) - self.left_eye_direction
        self.right_ball_movement_direction = self._compute_direction(self.right_ball,
                                                                     self.right_center) - self.right_eye_direction

        self.left_ball_movement = self.left_ball_movement_direction * self.left_ball_movement_distance[:, None]
        self.right_ball_movement = self.right_ball_movement_direction * self.right_ball_movement_distance[:, None]

    def get_eye_openness(self):
        openness = np.stack([self.left_openness, self.right_openness], -1)
        return openness

    def get_ball_directions(self):
        directions = np.stack([self.left_ball_direction, self.right_ball_direction], -1)
        return directions

    def get_ball_movements(self):
        movements = np.stack([self.left_ball_movement, self.right_ball_movement], -1)
        return movements

    @staticmethod
    def _compute_distance(point_a, point_b):
        return (((point_a - point_b) ** 2).sum(-1)) ** 0.5

    @staticmethod
    def _compute_center(point_a, point_b):
        return (point_a + point_b) * 0.5

    def _compute_direction(self, point_a, point_b):
        return (point_a - point_b) / (self._compute_distance(point_a, point_b)[:, None] + 1e-8)

    def _calculate_distance(self, index_a, index_b):
        point_a = self.landmarks[:, index_a]
        point_b = self.landmarks[:, index_b]
        distance = self._compute_distance(point_a, point_b)
        return distance

    def _calculate_center(self, index_a, index_b):
        point_a = self.landmarks[:, index_a]
        point_b = self.landmarks[:, index_b]
        center = self._compute_center(point_a, point_b)
        return center

    def _calculate_direction(self, index_a, index_b):
        point_a = self.landmarks[:, index_a]
        point_b = self.landmarks[:, index_b]
        direction = self._compute_direction(point_a, point_b)
        return direction