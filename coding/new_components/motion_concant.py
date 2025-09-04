import copy
import random
import numpy as np
from scipy.special import softmax

from ..models.concat_network import StitchNetwork


def modify_motion_data(x_target_data, **kwargs):
    for kk in ["delta_pitch", "delta_yaw", "delta_roll"]:
        if kk in kwargs:
            k = kk[6:]
            x_target_data[k] = convert_bin_to_angle(x_target_data[k]) + kwargs[kk]

    for kk in ["alpha_pitch", "alpha_yaw", "alpha_roll"]:
        if kk in kwargs:
            k = kk[6:]
            x_target_data[k] = x_target_data[k] * kwargs[kk]

    if "delta_exp" in kwargs:
        k = "exp"
        x_target_data[k] = x_target_data[k] + kwargs["delta_exp"]

    return x_target_data


def blend_values(x_target_data, destination, blend_factor, keys=None):
    if keys is None:
        keys = x_target_data.keys()
    for k in keys:
        if k == 'kp':
            continue
        x_target_data[k] = x_target_data[k] * blend_factor + destination[k] * (1 - blend_factor)
    return x_target_data


def adjust_vocal_activity(x_target_data, destination, blend_factor):
    exp = x_target_data["exp"]
    exp_dst = destination["exp"]

    _lip_indices = [6, 12, 14, 17, 19, 20]
    _blend_matrix = np.zeros((21, 3), dtype=np.float32)
    _blend_matrix[_lip_indices] = blend_factor
    _blend_matrix = _blend_matrix.reshape(1, -1)
    x_target_data["exp"] = exp * blend_factor + exp_dst * (1 - blend_factor)

    return x_target_data


def combine_source_target_data(
        x_source_data,
        x_target_data,
        use_target_keys=("exp", "pitch", "yaw", "roll", "t"),
        base_target=None,
):
    if base_target is not None:
        if isinstance(use_target_keys, dict):
            x_target_data = {
                k: x_source_data[k] + (v - base_target[k]) * use_target_keys.get(k, 1)
                for k, v in x_target_data.items()
            }
        else:
            x_target_data = {k: x_source_data[k] + (v - base_target[k]) for k, v in x_target_data.items()}

    for k, v in x_source_data.items():
        if k not in x_target_data or k not in use_target_keys:
            x_target_data[k] = v

    if isinstance(use_target_keys, dict) and base_target is None:
        for k, alpha in use_target_keys.items():
            x_target_data[k] *= alpha
    return x_target_data


def generate_blink_pattern(N, blink_duration=15, open_duration=-1):
    OPEN_MIN = 60
    OPEN_MAX = 100

    pattern = [0] * N
    if isinstance(open_duration, int):
        if open_duration < 0:
            return pattern
        elif open_duration > 0:
            open_durations = [open_duration]
        else:
            open_durations = []
    elif isinstance(open_duration, list):
        open_durations = open_duration
    else:
        raise ValueError()

    blink_pattern = list(range(blink_duration))

    start_duration = open_durations[0] if open_durations else random.randint(OPEN_MIN, OPEN_MAX)
    end_duration = open_durations[-1] if open_durations else random.randint(OPEN_MIN, OPEN_MAX)
    max_index = N - max(end_duration, blink_duration)
    current_index = start_duration
    current_duration_index = 1
    while current_index < max_index:
        pattern[current_index: current_index + blink_duration] = blink_pattern

        if open_durations:
            current_duration = open_durations[current_duration_index % len(open_durations)]
            current_duration_index += 1
        else:
            current_duration = random.randint(OPEN_MIN, OPEN_MAX)

        current_index = current_index + blink_duration + current_duration

    return pattern


def adjust_expression_features(x_target_data, x_source_data, eye_adjustment=None, control_eyes=True):
    _eye_indices = [11, 13, 15, 16, 18]
    _lip_indices = [6, 12, 14, 17, 19, 20]
    blend_matrix = np.zeros((21, 3), dtype=x_target_data["exp"].dtype)
    blend_matrix[_lip_indices] = 1
    if eye_adjustment is None and control_eyes:
        blend_matrix[_eye_indices] = 1
    blend_matrix = blend_matrix.reshape(1, -1)
    x_target_data["exp"] = x_target_data["exp"] * blend_matrix + x_source_data["exp"] * (1 - blend_matrix)

    if eye_adjustment is not None and control_eyes:
        blend_matrix = np.zeros((21, 3), dtype=x_target_data["exp"].dtype)
        blend_matrix[_eye_indices] = 1
        blend_matrix = blend_matrix.reshape(1, -1)
        x_target_data["exp"] = (eye_adjustment + x_source_data["exp"]) * blend_matrix + x_target_data["exp"] * (
                1 - blend_matrix
        )

    return x_target_data


def adjust_expression_features_v2(x_target_data, x_source_data, eye_adjustment, blend_a, blend_b, blend_c):
    x_target_data["exp"] = x_target_data["exp"] * blend_a + x_source_data["exp"] * blend_b + eye_adjustment * blend_c
    return x_target_data


def convert_bin_to_angle(prediction):
    if prediction.ndim > 1 and prediction.shape[1] == 66:
        indices = np.arange(66).astype(np.float32)
        prediction = softmax(prediction, axis=1)
        angle = np.sum(prediction * indices, axis=1) * 3 - 97.5
        return angle
    return prediction


def adjust_eye_position(expression, dx=0, dy=0):
    if dx > 0:
        expression[0, 33] += dx * 0.0007
        expression[0, 45] += dx * 0.001
    else:
        expression[0, 33] += dx * 0.001
        expression[0, 45] += dx * 0.0007

    expression[0, 34] += dy * -0.001
    expression[0, 46] += dy * -0.001
    return expression


def correct_gaze_direction(source_pose, x_target_data):
    x_ratio = 0.26
    y_ratio = 0.28

    yaw_source, pitch_source = source_pose
    yaw_target = convert_bin_to_angle(x_target_data['yaw']).item()
    pitch_target = convert_bin_to_angle(x_target_data['pitch']).item()

    delta_yaw = yaw_target - yaw_source
    delta_pitch = pitch_target - pitch_source

    dx = delta_yaw * x_ratio
    dy = delta_pitch * y_ratio

    x_target_data['exp'] = adjust_eye_position(x_target_data['exp'], dx, dy)
    return x_target_data


def compute_rotation_matrix(pitch_, yaw_, roll_):
    pitch = pitch_ / 180 * np.pi
    yaw = yaw_ / 180 * np.pi
    roll = roll_ / 180 * np.pi

    if pitch.ndim == 1:
        pitch = pitch[:, None]
    if yaw.ndim == 1:
        yaw = yaw[:, None]
    if roll.ndim == 1:
        roll = roll[:, None]

    batch_size = pitch.shape[0]
    ones = np.ones((batch_size, 1), dtype=np.float32)
    zeros = np.zeros((batch_size, 1), dtype=np.float32)
    x, y, z = pitch, yaw, roll

    rotation_x = np.concatenate([
        ones, zeros, zeros,
        zeros, np.cos(x), -np.sin(x),
        zeros, np.sin(x), np.cos(x)
    ], axis=1).reshape(batch_size, 3, 3)

    rotation_y = np.concatenate([
        np.cos(y), zeros, np.sin(y),
        zeros, ones, zeros,
        -np.sin(y), zeros, np.cos(y)
    ], axis=1).reshape(batch_size, 3, 3)

    rotation_z = np.concatenate([
        np.cos(z), -np.sin(z), zeros,
        np.sin(z), np.cos(z), zeros,
        zeros, zeros, ones
    ], axis=1).reshape(batch_size, 3, 3)

    rotation = np.matmul(np.matmul(rotation_z, rotation_y), rotation_x)
    return np.transpose(rotation, (0, 2, 1))


def transform_keypoints(keypoint_info: dict):
    kp = keypoint_info['kp']
    pitch, yaw, roll = keypoint_info['pitch'], keypoint_info['yaw'], keypoint_info['roll']

    translation, expression = keypoint_info['t'], keypoint_info['exp']
    scale = keypoint_info['scale']

    pitch = convert_bin_to_angle(pitch)
    yaw = convert_bin_to_angle(yaw)
    roll = convert_bin_to_angle(roll)

    batch_size = kp.shape[0]
    if kp.ndim == 2:
        num_keypoints = kp.shape[1] // 3
    else:
        num_keypoints = kp.shape[1]

    rotation_matrix = compute_rotation_matrix(pitch, yaw, roll)

    transformed_keypoints = np.matmul(kp.reshape(batch_size, num_keypoints, 3), rotation_matrix) + expression.reshape(
        batch_size, num_keypoints, 3)
    transformed_keypoints *= scale[..., None]
    transformed_keypoints[:, :, 0:2] += translation[:, None, 0:2]

    return transformed_keypoints


class MotionBlender:
    def __init__(
            self,
            stitch_network_config,
    ):
        self.stitch_net = StitchNetwork(**stitch_network_config)

    def set_target_length(self, target_length=-1):
        if target_length == self.target_length:
            return

        self.target_length = target_length
        if self.control_eyes and self.eye_adjustment_array is not None:
            N = 3000 if self.target_length == -1 else self.target_length
            self.eye_adjustment_index_list = generate_blink_pattern(
                N, len(self.eye_adjustment_array), self.eye_open_duration
            )

    def configure(
            self,
            target_length=-1,
            use_target_keys=None,
            relative_target=True,
            control_eyes=None,
            eye_adjustment_array=None,
            eye_open_duration=-1,
            fade_out_keys=("exp",),
            fade_mode="",
            enable_stitching=True,
            is_image_mode=True,
            x_source_data=None,
            base_target=None,
            channel_info=None,
            global_control_info=None,
    ):
        self.is_image_mode = is_image_mode
        if use_target_keys is None:
            if self.is_image_mode:
                self.use_target_keys = ("exp", "pitch", "yaw", "roll", "t")
            else:
                self.use_target_keys = ("exp",)
        else:
            self.use_target_keys = use_target_keys

        if control_eyes is None:
            if self.is_image_mode:
                self.control_eyes = True
            else:
                self.control_eyes = False
        else:
            self.control_eyes = control_eyes

        self.target_length = target_length
        self.relative_target = relative_target
        self.eye_adjustment_array = eye_adjustment_array
        self.eye_open_duration = eye_open_duration
        self.fade_out_keys = fade_out_keys
        self.fade_mode = fade_mode
        self.enable_stitching = enable_stitching

        _eye_indices = [11, 13, 15, 16, 18]
        _lip_indices = [6, 12, 14, 17, 19, 20]
        _blend_a = np.zeros((21, 3), dtype=np.float32)
        _blend_a[_lip_indices] = 1
        _blend_b = 0
        if self.control_eyes:
            if self.eye_adjustment_array is None:
                _blend_a[_eye_indices] = 1
            else:
                _blend_b = np.zeros((21, 3), dtype=np.float32)
                _blend_b[_eye_indices] = 1
                _blend_b = _blend_b.reshape(1, -1)
        _blend_a = _blend_a.reshape(1, -1)

        self.expression_blend_a = _blend_a * (1 - _blend_b)
        self.expression_blend_b = (1 - _blend_a) + _blend_a * _blend_b
        self.expression_blend_c = _blend_b

        if self.control_eyes and self.eye_adjustment_array is not None:
            N = 3000 if self.target_length == -1 else self.target_length
            self.eye_adjustment_index_list = generate_blink_pattern(
                N, len(self.eye_adjustment_array), self.eye_open_duration
            )

        self.source_pose = None
        self.x_source = None
        self.fade_destination = None
        if self.is_image_mode and x_source_data is not None:
            yaw_source = convert_bin_to_angle(x_source_data['yaw']).item()
            pitch_source = convert_bin_to_angle(x_source_data['pitch']).item()
            self.source_pose = [yaw_source, pitch_source]
            self.x_source = transform_keypoints(x_source_data)

            if self.fade_mode == "s":
                self.fade_destination = copy.deepcopy(x_source_data)

        if channel_info is not None:
            self.scale_source = channel_info['x_s_info_lst'][0]['scale'].item()
            if x_source_data is not None:
                self.scale_target = x_source_data['scale'].item()
                self.scale_factor = self.scale_source / self.scale_target
                self._update_scale_factor(self.scale_factor)
            else:
                self.scale_factor = None
        else:
            self.scale_factor = 1

        self.global_control_info = global_control_info

        self.base_target = base_target
        self.current_index = 0

    def _update_scale_factor(self, scale_factor=1):
        if scale_factor == 1:
            return
        if isinstance(self.use_target_keys, dict):
            self.use_target_keys = {k: v * (scale_factor if k in {"exp", "pitch", "yaw", "roll"} else 1) for k, v in
                                    self.use_target_keys.items()}
        else:
            self.use_target_keys = {k: scale_factor if k in {"exp", "pitch", "yaw", "roll"} else 1 for k in
                                    self.use_target_keys}

    @staticmethod
    def _combine_parameters(default_params, runtime_params):
        if default_params is None:
            return runtime_params

        for k, v in default_params.items():
            if k not in runtime_params:
                runtime_params[k] = v
        return runtime_params

    def __call__(self, x_source_data, x_target_data, **kwargs):
        kwargs = self._combine_parameters(self.global_control_info, kwargs)

        if self.scale_factor is None:
            self.scale_target = x_source_data['scale'].item()
            self.scale_factor = self.scale_source / self.scale_target
            self._update_scale_factor(self.scale_factor)

        if self.relative_target and self.base_target is None:
            self.base_target = copy.deepcopy(x_target_data)

        x_target_data = combine_source_target_data(
            x_source_data,
            x_target_data,
            self.use_target_keys,
            self.base_target,
        )

        eye_adjustment = 0
        if self.control_eyes and self.eye_adjustment_array is not None:
            eye_adjustment = self.eye_adjustment_array[
                self.eye_adjustment_index_list[self.current_index % len(self.eye_adjustment_index_list)]
            ][None]
        x_target_data = adjust_expression_features_v2(
            x_target_data,
            x_source_data,
            eye_adjustment,
            self.expression_blend_a,
            self.expression_blend_b,
            self.expression_blend_c,
        )

        if kwargs.get("vad_alpha", 1) < 1:
            x_target_data = adjust_vocal_activity(x_target_data, x_source_data, kwargs.get("vad_alpha", 1))

        x_target_data = modify_motion_data(x_target_data, **kwargs)

        if self.fade_mode == "d0" and self.fade_destination is None:
            self.fade_destination = copy.deepcopy(x_target_data)

        if "fade_alpha" in kwargs and self.fade_mode in ["d0", "s"]:
            fade_alpha = kwargs["fade_alpha"]
            fade_keys = kwargs.get("fade_out_keys", self.fade_out_keys)
            if self.fade_mode == "d0":
                fade_dst = self.fade_destination
            elif self.fade_mode == "s":
                if self.fade_destination is not None:
                    fade_dst = self.fade_destination
                else:
                    fade_dst = copy.deepcopy(x_source_data)
                    if self.is_image_mode:
                        self.fade_destination = fade_dst
            x_target_data = blend_values(x_target_data, fade_dst, fade_alpha, fade_keys)

        if self.control_eyes:
            if self.source_pose is None:
                yaw_source = convert_bin_to_angle(x_source_data['yaw']).item()
                pitch_source = convert_bin_to_angle(x_source_data['pitch']).item()
                self.source_pose = [yaw_source, pitch_source]
            x_target_data = correct_gaze_direction(self.source_pose, x_target_data)

        if self.x_source is not None:
            x_s = self.x_source
        else:
            x_s = transform_keypoints(x_source_data)
            if self.is_image_mode:
                self.x_source = x_s

        x_d = transform_keypoints(x_target_data)

        if self.enable_stitching:
            x_d = self.stitch_net(x_s, x_d)

        self.current_index += 1

        return x_s, x_d