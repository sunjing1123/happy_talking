
import numpy as np
from scipy.special import softmax
import copy


def _generate_emotion_weights(emotion_idx=3):
    emotion_weights = np.zeros(8, dtype=np.float32)
    if isinstance(emotion_idx, (list, tuple)):
        for idx in emotion_idx:
            emotion_weights[idx] = 20
    else:
        emotion_weights[emotion_idx] = 20

    emotion_weights = softmax(emotion_weights)
    return emotion_weights


def _circular_index(position, sequence_length):
    cycle_count = position // sequence_length
    remainder = position % sequence_length
    if cycle_count % 2 == 0:
        return remainder
    else:
        return sequence_length - remainder - 1


class ExpressionController:
    def __init__(
            self,
            use_expression=True,
            use_style_code=True,
            use_eye_open=True,
            use_eye_ball=True,
            sequence_frames=80,
    ):
        self.use_expression = True
        self.use_style_code = True
        self.use_eye_open = True
        self.use_eye_ball = True
        self.sequence_length = 80

    def initialize(self, source_data, emotion_config, eye_follow_mode=False, additional_info=None):
        if additional_info is None:
            processed_info = copy.deepcopy(source_data)
        else:
            processed_info = additional_info

        self.eye_follow_mode = eye_follow_mode
        self.first_frame_info = processed_info['source_info_list'][0]

        if self.use_style_code:
            self.style_code = processed_info["style_code"]
            self.style_sequence = np.stack([self.style_code] * self.sequence_length, 0)

        if self.use_eye_open:
            self.eye_open_data = np.concatenate(processed_info["eye_open_list"], 0)
            self.eye_open_count = len(self.eye_open_data)

            if self.eye_open_count == 1 or self.eye_follow_mode:
                self.eye_open_sequence = np.stack([self.eye_open_data[0]] * self.sequence_length, 0)
            else:
                self.eye_open_sequence = None

        if self.use_eye_ball:
            self.eye_ball_data = np.concatenate(processed_info["eye_ball_list"], 0)
            self.eye_ball_count = len(self.eye_ball_data)

            if self.eye_ball_count == 1 or self.eye_follow_mode:
                self.eye_ball_sequence = np.stack([self.eye_ball_data[0]] * self.sequence_length, 0)
            else:
                self.eye_ball_sequence = None

        if self.use_expression:
            self.emotion_data = self._process_emotion_config(emotion_config)
            self.emotion_count = len(self.emotion_data)

            if self.emotion_count == 1:
                self.emotion_sequence = np.concatenate([self.emotion_data] * self.sequence_length, 0)
            else:
                self.emotion_sequence = [0]

    @staticmethod
    def _process_emotion_config(emotion_config, target_length=-1):
        if isinstance(emotion_config, np.ndarray) and emotion_config.ndim == 2 and emotion_config.shape[1] == 8:
            emotion_sequence = emotion_config
        elif isinstance(emotion_config, int) and 0 <= emotion_config < 8:
            emotion_sequence = _generate_emotion_weights(emotion_config).reshape(1, 8)
        elif isinstance(emotion_config, (list, tuple)) and 0 < len(emotion_config) < 8 and isinstance(emotion_config[0],
                                                                                                      int):
            emotion_sequence = _generate_emotion_weights(emotion_config).reshape(1, 8)
        elif isinstance(emotion_config, list) and emotion_config and isinstance(emotion_config[0], (list, tuple)):
            emotion_sequence = np.stack([_generate_emotion_weights(idx) for idx in emotion_config], 0)
        else:
            raise ValueError(f"Unsupported emotion config type: {emotion_config}")

        if target_length > 0:
            if len(emotion_sequence) == target_length:
                return emotion_sequence
            elif len(emotion_sequence) == 1:
                return np.concatenate([emotion_sequence] * target_length, 0)
            elif len(emotion_sequence) > target_length:
                return emotion_sequence[:target_length]
            else:
                raise ValueError(
                    f"Emotion sequence length {len(emotion_sequence)} cannot match target length ({target_length})")
        else:
            return emotion_sequence

    def __call__(self, audio_features, start_index, emotion_override=None):
        frame_count = len(audio_features)
        condition_components = [audio_features]

        if self.use_expression:
            if emotion_override is not None:
                emotion_sequence = self._process_emotion_config(emotion_override, frame_count)
            elif self.emotion_sequence is not None and len(self.emotion_sequence) == frame_count:
                emotion_sequence = self.emotion_sequence
            else:
                emotion_indices = [max(i, 0) % self.emotion_count for i in
                                   range(start_index, start_index + frame_count)]
                emotion_sequence = self.emotion_data[emotion_indices]
            condition_components.append(emotion_sequence)

        if self.use_eye_open:
            if self.eye_open_sequence is not None and len(self.eye_open_sequence) == frame_count:
                eye_open_sequence = self.eye_open_sequence
            else:
                if self.eye_follow_mode:
                    eye_indices = [0] * frame_count
                else:
                    eye_indices = [_circular_index(max(i, 0), self.eye_open_count) for i in
                                   range(start_index, start_index + frame_count)]
                eye_open_sequence = self.eye_open_data[eye_indices]
            condition_components.append(eye_open_sequence)

        if self.use_eye_ball:
            if self.eye_ball_sequence is not None and len(self.eye_ball_sequence) == frame_count:
                eye_ball_sequence = self.eye_ball_sequence
            else:
                if self.eye_follow_mode:
                    eye_indices = [0] * frame_count
                else:
                    eye_indices = [_circular_index(max(i, 0), self.eye_ball_count) for i in
                                   range(start_index, start_index + frame_count)]
                eye_ball_sequence = self.eye_ball_data[eye_indices]
            condition_components.append(eye_ball_sequence)

        if self.use_style_code:
            if len(self.style_sequence) == frame_count:
                style_sequence = self.style_sequence
            else:
                style_sequence = np.stack([self.style_code] * frame_count, 0)
            condition_components.append(style_sequence)

        if len(condition_components) > 1:
            condition_sequence = np.concatenate(condition_components, -1)
        else:
            condition_sequence = audio_features

        return condition_sequence
