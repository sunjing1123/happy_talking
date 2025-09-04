
import librosa
import math
import os
import numpy as np
import random
import torch
import pickle
from realtime_MI import StreamEngine

def load_pickle_file(pickle_file):
    with open(pickle_file, "rb") as file:
        return pickle.load(file)


def execute_pipeline(engine: StreamEngine, audio_input: str, source_input: str, output_result: str,
                     additional_parameters: str | dict = {}):
    if isinstance(additional_parameters, str):
        additional_parameters = load_pickle_file(additional_parameters)
    setup_parameters = additional_parameters.get("setup_kwargs", {})
    runtime_parameters = additional_parameters.get("run_kwargs", {})
    engine.initialize_pipeline(source_input, output_result, **setup_parameters)
    audio_data, sample_rate = librosa.core.load(audio_input, sr=16000)
    total_frames = math.ceil(len(audio_data) / 16000 * 25)
    fade_in_frames = runtime_parameters.get("fade_in", -1)
    fade_out_frames = runtime_parameters.get("fade_out", -1)
    control_configuration = {
        "fade_alpha": 0.5,
        "fade_out_keys": ["exp"],
        "delta_pitch": 0.9,
        "delta_yaw": -0.9,
        "delta_roll": 0.5,
        "exp_weights": [0.9, 0.9, 0.9, 0.1],
        "blend_shape": "smile",
    }

    engine.configure_frame_count(total_frames=total_frames, fade_in=fade_in_frames,
                                 fade_out=fade_out_frames, control_data=control_configuration)


    chunk_configuration = runtime_parameters.get("chunksize", (3, 5, 2))
    audio_data = np.concatenate([np.zeros((chunk_configuration[0] * 640,), dtype=np.float32), audio_data], 0)
    chunk_length = int(sum(chunk_configuration) * 0.04 * 16000) + 80
    print("chunk_length...: ", chunk_length)
    for i in range(0, len(audio_data), chunk_configuration[1] * 640):
        audio_chunk = audio_data[i:i + chunk_length]
        if len(audio_chunk) < chunk_length:
            audio_chunk = np.pad(audio_chunk, (0, chunk_length - len(audio_chunk)), mode="constant")
        engine.process_audio_chunk(audio_chunk, chunk_configuration)

    engine.shutdown()
    out = (engine.temp_output_path, audio_input)
    return out


def set_random_seed(seed_value):
    os.environ["PYTHONHASHSEED"] = str(seed_value)
    os.environ["PL_GLOBAL_SEED"] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)

if __name__ == "__main__":
    model_directory = "./models/happy_tensorrt_Mi"
    config_file = "./models/happy_cfg/tensorrt_realtime.pkl"
    engine = StreamEngine(config_file, model_directory)

    audio_input = ".female_en_2.wav"
    img_input = "./1.jpg"
    output_result = "./demo_1_pluz.mp4"

    execute_pipeline(engine, audio_input, img_input, output_result)
