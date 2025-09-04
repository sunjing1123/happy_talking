import librosa
import numpy as np
import math

from ..uv_base.audio_feature import HubertStreaming


class AudioFeatureExtractor:
    def __init__(self, feature_config, extractor_type="hubert"):
        self.extractor_type = extractor_type.lower()
        if self.extractor_type == "hubert":
            self.feature_extractor = HubertFeatureProcessor(hubert_config=feature_config)
            self.feature_dimension = 1024
            self.supports_streaming = True
        else:
            raise ValueError(f"Unsupported extractor_type: {extractor_type}")

    def __call__(
            self,
            audio_data,
            sample_rate=16000,
            normalization_params=None,
            chunk_configuration=(3, 5, 2),
    ):
        if self.extractor_type == "hubert":
            features = self.feature_extractor(audio_data, chunk_config=chunk_configuration)
        else:
            raise ValueError(f"Unsupported extractor_type: {self.extractor_type}")
        return features

    def audio_to_features(
            self,
            audio_data,
            sample_rate=16000,
            normalization_params=None,
            chunk_configuration=(3, 5, 2),
    ):
        if self.extractor_type == "hubert":
            features = self.feature_extractor.process_audio(audio_data, sample_rate=sample_rate,
                                                            chunk_config=chunk_configuration)
        else:
            raise ValueError(f"Unsupported extractor_type: {self.extractor_type}")
        return features


class HubertFeatureProcessor:
    def __init__(
            self,
            hubert_config,
    ):
        self.hubert_processor = HubertStreaming(**hubert_config)

    def __call__(self, audio_segment, chunk_config=(3, 5, 2)):
        valid_feature_start = - sum(chunk_config[1:]) * 2
        valid_feature_end = - chunk_config[2] * 2

        encoded_chunk = self.hubert_processor(audio_segment)
        valid_encoding = encoded_chunk[valid_feature_start:valid_feature_end]
        valid_features = valid_encoding.reshape(chunk_config[1], 2, 1024).mean(1)
        return valid_features

    def process_audio(self, audio_data, sample_rate, chunk_config=(3, 5, 2)):
        if sample_rate != 16000:
            resampled_audio = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
        else:
            resampled_audio = audio_data

        feature_count = math.ceil(len(resampled_audio) / 16000 * 25)
        segment_length = int(sum(chunk_config) * 0.04 * 16000) + 80

        padded_audio = np.concatenate([
            np.zeros((segment_length - int(sum(chunk_config[1:]) * 0.04 * 16000),), dtype=resampled_audio.dtype),
            resampled_audio,
            np.zeros((segment_length,), dtype=resampled_audio.dtype),
        ], 0)

        current_index = 0
        result_list = []
        while current_index < feature_count:
            start_pos = int(current_index * 0.04 * 16000)
            end_pos = start_pos + segment_length
            audio_chunk = padded_audio[start_pos:end_pos]
            valid_features = self.__call__(audio_chunk, chunk_config)
            result_list.append(valid_features)
            current_index += chunk_config[1]

        result_array = np.concatenate(result_list, 0)
        result_array = result_array[:feature_count]
        return result_array