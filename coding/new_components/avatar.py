####################################################

import numpy as np
from .loader import load_source_frames
from .img_feature import Source2Info


def _apply_mean_filter(data_array, kernel_size):
    num_elements = data_array.shape[0]
    half_kernel = kernel_size // 2
    filtered_result = []
    for index in range(num_elements):
        start_index = max(0, index - half_kernel)
        end_index = min(num_elements, index + half_kernel + 1)
        filtered_result.append(data_array[start_index:end_index].mean(0))
    filtered_result = np.stack(filtered_result, 0)
    return filtered_result


def smooth_source_data(source_info_list, exclude_keys=(), smoothing_kernel=13):
    data_keys = source_info_list[0].keys()
    num_frames = len(source_info_list)
    smoothed_data = {}
    for key in data_keys:
        value_list = [source_info_list[i][key] for i in range(num_frames)]
        if key not in exclude_keys:
            value_list = np.stack(value_list, 0)
            smoothed_values = _apply_mean_filter(value_list, smoothing_kernel)
        else:
            smoothed_values = value_list
        smoothed_data[key] = smoothed_values

    smoothed_result = []
    for frame_index in range(num_frames):
        frame_info = {key: smoothed_data[key][frame_index] for key in data_keys}
        smoothed_result.append(frame_info)
    return smoothed_result


class AvatarProcessor:
    def __init__(
            self,
            face_detection_config,
            landmark_106_config,
            landmark_203_config,
            landmark_478_config,
            appearance_extractor_config,
            motion_extractor_config,
    ):
        self.source_converter = Source2Info(
            face_detection_config,
            landmark_106_config,
            landmark_203_config,
            landmark_478_config,
            appearance_extractor_config,
            motion_extractor_config,
        )

    def process_source(
            self,
            source_path,
            max_dimension=1920,
            frame_count=-1,
            **processing_params,
    ):
        rgb_frames, is_image = load_source_frames(source_path, max_dim=max_dimension, n_frames=frame_count)
        processed_info = {
            "source_info_list": [],
            "feature_3d_list": [],
            "transform_matrix_list": [],
            "eye_open_list": [],
            "eye_ball_list": [],
        }
        info_keys = ["x_s_info", "f_s", "M_c2o", "eye_open", "eye_ball"]
        previous_landmark = None
        for rgb_frame in rgb_frames:
            frame_data = self.source_converter(rgb_frame, previous_landmark, **processing_params)
            for key in info_keys:
                processed_info[f"{key}_list"].append(frame_data[key])

            previous_landmark = frame_data["lmk203"]

        style_code = processed_info['source_info_list'][0]['kp'].flatten()

        processed_info["style_code"] = style_code
        processed_info["is_image"] = is_image
        processed_info["image_rgb_list"] = rgb_frames

        return processed_info

    def __call__(self, *args, **kwargs):
        return self.process_source(*args, **kwargs)


