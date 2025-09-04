
import numpy as np
from ..models.face_ld import LMDM


def _convert_motion_format(input_data, conversion_mode, excluded_keys=()):
    key_shape_mapping = [
        ['scale', (1, 1), 1],
        ['pitch', (1, 66), 66],
        ['yaw', (1, 66), 66],
        ['roll', (1, 66), 66],
        ['t', (1, 3), 3],
        ['exp', (1, 63), 63],
        ['kp', (1, 63), 63],
    ]

    def _dictionary_to_array(data_dict):
        result_array = []
        for key, _, dimension_size in key_shape_mapping:
            if key not in data_dict or key in excluded_keys:
                continue
            value = data_dict[key].reshape(dimension_size)
            if key == 'scale':
                value = value - 1
            result_array.append(value)
        result_array = np.concatenate(result_array, -1)
        return result_array

    def _array_to_dictionary(data_array):
        result_dict = {}
        start_index = 0
        for key, dimension_shape, segment_size in key_shape_mapping:
            if key in excluded_keys:
                continue
            value = data_array[start_index:start_index + segment_size].reshape(dimension_shape)
            if key == 'scale':
                value = value + 1
            result_dict[key] = value
            start_index += segment_size
            if start_index >= len(data_array):
                break
        return result_dict

    if conversion_mode == 'dictionary_to_array':
        assert isinstance(input_data, dict)
        return _dictionary_to_array(input_data)
    elif conversion_mode == 'array_to_dictionary':
        assert input_data.shape[0] >= 265, f"{input_data.shape}"
        return _array_to_dictionary(input_data)
    else:
        raise ValueError()


class AudioMotionGenerator:
    def __init__(
            self,
            model_config,
    ):
        self.motion_model = LMDM(**model_config)

    def initialize(
            self,
            source_info,
            overlap_frames=10,
            fixed_keypoint_condition=0,
            fixed_keypoint_dimension=None,
            sampling_steps=50,
            realtime_mode=False,
            value_clip_range=None,
            smoothing_kernel=3,
    ):
        self.smoothing_kernel = smoothing_kernel
        self.overlap_frames = overlap_frames
        self.sequence_length = self.motion_model.seq_frames
        self.valid_segment_length = self.sequence_length - self.overlap_frames

        self.realtime_mode = realtime_mode
        if self.realtime_mode:
            self.fusion_length = min(self.overlap_frames, self.valid_segment_length)
        else:
            self.fusion_length = self.overlap_frames
        self.fusion_alpha = np.arange(self.fusion_length, dtype=np.float32).reshape(1, -1, 1) / self.fusion_length

        self.fixed_keypoint_condition = fixed_keypoint_condition
        self.fixed_keypoint_dimension = fixed_keypoint_dimension
        self.sampling_steps = sampling_steps

        self.value_clip_range = value_clip_range
        if self.value_clip_range is not None:
            self.value_min = self.value_clip_range[0][None]
            self.value_max = self.value_clip_range[1][None]

        source_keypoints = \
        _convert_motion_format(source_info, conversion_mode='dictionary_to_array', excluded_keys={'kp'})[None]
        self.source_keypoint_condition = source_keypoints.copy().reshape(1, -1)
        self.current_keypoint_condition = self.source_keypoint_condition.copy()

        self.motion_model.initialize(sampling_steps)

        self.clip_counter = 0

    def _blend_sequences(self, existing_sequence, predicted_sequence):
        blend_start_1 = existing_sequence.shape[1] - self.fusion_length
        blend_end_1 = existing_sequence.shape[1]
        blend_start_2 = self.sequence_length - self.valid_segment_length - self.fusion_length
        blend_end_2 = self.sequence_length - self.valid_segment_length

        segment_1 = existing_sequence[:, blend_start_1:blend_end_1]
        segment_2 = predicted_sequence[:, blend_start_2: blend_end_2]
        blended_segment = segment_1 * (1 - self.fusion_alpha) + segment_2 * self.fusion_alpha

        existing_sequence[:, blend_start_1:blend_end_1] = blended_segment
        existing_sequence = np.concatenate([existing_sequence, predicted_sequence[:, blend_end_2:]], 1)

        return existing_sequence

    def _update_keypoint_condition(self, keypoint_sequence, index):
        if self.fixed_keypoint_condition == 0:
            self.current_keypoint_condition = keypoint_sequence[:, index - 1]
        elif self.fixed_keypoint_condition > 0:
            if self.clip_counter % self.fixed_keypoint_condition == 0:
                self.current_keypoint_condition = self.source_keypoint_condition.copy()
                if self.fixed_keypoint_dimension is not None:
                    start_dim, end_dim = self.fixed_keypoint_dimension
                    self.current_keypoint_condition[:, start_dim:end_dim] = keypoint_sequence[:, index - 1,
                                                                            start_dim:end_dim]
            else:
                self.current_keypoint_condition = keypoint_sequence[:, index - 1]

    def _apply_smoothing(self, keypoint_sequence, start_index, end_index):
        if self.smoothing_kernel <= 1:
            return keypoint_sequence
        smoothed_sequence = keypoint_sequence.copy()
        sequence_length = keypoint_sequence.shape[1]
        half_kernel = self.smoothing_kernel // 2
        for i in range(start_index, end_index):
            window_start = max(0, i - half_kernel)
            window_end = min(sequence_length, i + half_kernel + 1)
            keypoint_sequence[:, i, :202] = np.mean(smoothed_sequence[:, window_start:window_end, :202], axis=1)
        return keypoint_sequence

    def __call__(self, audio_condition, existing_keypoint_sequence=None):
        predicted_sequence = self.motion_model(self.current_keypoint_condition, audio_condition, self.sampling_steps)
        if existing_keypoint_sequence is None:
            existing_keypoint_sequence = predicted_sequence
            existing_keypoint_sequence = self._apply_smoothing(existing_keypoint_sequence, 0,
                                                               existing_keypoint_sequence.shape[1])
        else:
            existing_keypoint_sequence = self._blend_sequences(existing_keypoint_sequence, predicted_sequence)
            existing_keypoint_sequence = self._apply_smoothing(existing_keypoint_sequence,
                                                               existing_keypoint_sequence.shape[
                                                                   1] - self.valid_segment_length - self.fusion_length,
                                                               existing_keypoint_sequence.shape[
                                                                   1] - self.valid_segment_length + 1)

        self.clip_counter += 1

        update_index = existing_keypoint_sequence.shape[1] - self.overlap_frames
        self._update_keypoint_condition(existing_keypoint_sequence, update_index)

        return existing_keypoint_sequence

    def convert_format(self, keypoint_sequence):
        if self.value_clip_range is not None:
            processed_sequence = np.clip(keypoint_sequence[0], self.value_min, self.value_max)
        else:
            processed_sequence = keypoint_sequence[0]

        output_info_list = []
        for i in range(processed_sequence.shape[0]):
            motion_info = _convert_motion_format(processed_sequence[i], 'array_to_dictionary')
            output_info_list.append(motion_info)
        return output_info_list
