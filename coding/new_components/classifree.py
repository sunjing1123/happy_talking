import os
import pickle
import numpy as np


def load_serialized_data(file_path):
    with open(file_path, "rb") as file:
        return pickle.load(file)


def parse_configuration(config_file, data_directory, override_config=None):
    def _validate_file_path(path):
        if os.path.isfile(path):
            return path
        else:
            return os.path.join(data_directory, path)

    configuration = load_serialized_data(config_file)

    if isinstance(override_config, dict):
        for key, value in override_config.items():
            if not isinstance(value, dict):
                continue
            for sub_key, sub_value in value.items():
                configuration[key][sub_key] = sub_value

    base_config = configuration["base_cfg"]
    audio_motion_config = configuration["audio2motion_cfg"]
    default_parameters = configuration["default_kwargs"]

    for key in base_config:
        if key == "landmark478_cfg":
            for sub_key in ["task_path", "blaze_face_model_path", "face_mesh_model_path"]:
                if sub_key in base_config[key] and base_config[key][sub_key]:
                    base_config[key][sub_key] = _validate_file_path(base_config[key][sub_key])
        else:
            base_config[key]["model_path"] = _validate_file_path(base_config[key]["model_path"])

    audio_motion_config["model_path"] = _validate_file_path(audio_motion_config["model_path"])

    avatar_processor_config = {
        key: base_config[key]
        for key in [
            "insightface_det_cfg",
            "landmark106_cfg",
            "landmark203_cfg",
            "landmark478_cfg",
            "appearance_extractor_cfg",
            "motion_extractor_cfg",
        ]
    }

    motion_blend_config = base_config["stitch_network_cfg"]
    warp_network_config = base_config["warp_network_cfg"]
    decoder_config = base_config["decoder_cfg"]

    expression_controller_config = {
        key: audio_motion_config[key]
        for key in [
            "use_emo",
            "use_sc",
            "use_eye_open",
            "use_eye_ball",
            "seq_frames",
        ]
    }

    audio_motion_generator_config = {
        key: audio_motion_config[key]
        for key in [
            "model_path",
            "device",
            "motion_feat_dim",
            "audio_feat_dim",
            "seq_frames",
        ]
    }

    feature_extractor_type = audio_motion_config["w2f_type"]
    audio_feature_config = {
        "w2f_cfg": base_config["hubert_cfg"] if feature_extractor_type == "hubert" else base_config["wavlm_cfg"],
        "w2f_type": feature_extractor_type,
    }

    return [
        avatar_processor_config,
        expression_controller_config,
        audio_motion_generator_config,
        motion_blend_config,
        warp_network_config,
        decoder_config,
        audio_feature_config,
        default_parameters,
    ]


def display_config(**kwargs):
    for key, value in kwargs.items():
        if key == "ch_info":
            print(key, type(value))
        elif key == "ctrl_info":
            print(key, type(value), len(value))
        else:
            if isinstance(value, np.ndarray):
                print(key, type(value), value.shape)
            else:
                print(key, type(value), value)