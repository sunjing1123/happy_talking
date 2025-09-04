import threading
import queue
import numpy as np
import traceback
from tqdm import tqdm

from coding.new_components.avatar import AvatarProcessor, smooth_source_data
from coding.new_components.condition import ExpressionController, _circular_index
from coding.new_components.make_motion import AudioMotionGenerator
from coding.new_components.motion_concant import MotionBlender
from coding.new_components.face_warp import SpatialTransformer3D
from coding.new_components.generetor_3d import FeatureRenderer3D
from coding.new_components.vernuz import ImageCompositor
from coding.new_components.nisat import MediaOutputHandler
from coding.new_components.audio2feat import AudioFeatureExtractor
from coding.new_components.classifree import load_serialized_data, display_config


class StreamEngine:
    def __init__(self, config_file, model_directory, **kwargs):
        [
            avatar_processor_config,
            expression_controller_config,
            audio_motion_config,
            motion_blend_config,
            warp_network_config,
            decoder_config,
            audio_feature_config,
            default_parameters,
        ] = load_serialized_data(config_file, model_directory, kwargs)

        self.default_parameters = default_parameters

        self.avatar_processor = AvatarProcessor(**avatar_processor_config)
        self.expression_controller = ExpressionController(**expression_controller_config)
        self.audio_motion_generator = AudioMotionGenerator(audio_motion_config)
        self.motion_blender = MotionBlender(motion_blend_config)
        self.feature_warper_3d = SpatialTransformer3D(warp_network_config)
        self.feature_decoder_3d = FeatureRenderer3D(decoder_config)
        self.background_compositor = ImageCompositor()

        self.audio_feature_extractor = AudioFeatureExtractor(**audio_feature_config)

    def _combine_parameters(self, default_params, runtime_params):
        for key, value in default_params.items():
            if key not in runtime_params:
                runtime_params[key] = value
        return runtime_params

    def configure_frame_count(self, total_frames, fade_in=-1, fade_out=-1, control_data=None):
        self.motion_blender.set_total_frames(total_frames)

        if control_data is None:
            control_data = self.control_data

        if fade_in > 0:
            for frame_index in range(fade_in):
                alpha_value = frame_index / fade_in
                frame_data = control_data.get(frame_index, {})
                frame_data["fade_alpha"] = alpha_value
                control_data[frame_index] = frame_data

        if fade_out > 0:
            start_frame = total_frames - fade_out - 1
            end_frame = total_frames - 1
            for frame_index in range(start_frame, total_frames):
                alpha_value = max((end_frame - frame_index) / (end_frame - start_frame), 0)
                frame_data = control_data.get(frame_index, {})
                frame_data["fade_alpha"] = alpha_value
                control_data[frame_index] = frame_data

        self.control_data = control_data

    def initialize_pipeline(self, source_input, output_destination, **kwargs):
        kwargs = self._combine_parameters(self.default_parameters, kwargs)
        print("=" * 20, "setup kwargs", "=" * 20)
        display_config(**kwargs)
        print("=" * 50)

        self.max_dimension = kwargs.get("max_size", 1920)
        self.template_frame_count = kwargs.get("template_n_frames", -1)

        self.crop_factor = kwargs.get("crop_scale", 2.3)
        self.crop_horizontal_ratio = kwargs.get("crop_vx_ratio", 0)
        self.crop_vertical_ratio = kwargs.get("crop_vy_ratio", -0.125)
        self.enable_rotation = kwargs.get("crop_flag_do_rot", True)

        self.source_smoothing_kernel = kwargs.get('smo_k_s', 13)

        self.expression_value = kwargs.get("emo", 0)
        self.eye_follow_mode = kwargs.get("eye_f0_mode", True)
        self.control_additional_info = kwargs.get("ch_info", None)

        self.overlap_frames = kwargs.get("overlap_v2", 10)
        self.fixed_keypoint_condition = kwargs.get("fix_kp_cond", 0)
        self.fixed_keypoint_dimension = kwargs.get("fix_kp_cond_dim", None)
        self.sampling_steps = kwargs.get("sampling_timesteps", 50)
        self.realtime_mode = kwargs.get("online_mode", False)
        self.value_clip_range = kwargs.get('v_min_max_for_clip', None)
        self.drive_smoothing_kernel = kwargs.get("smo_k_d", 3)

        self.drive_frame_count = kwargs.get("N_d", -1)
        self.used_drive_keys = kwargs.get("use_d_keys", None)
        self.relative_drive = kwargs.get("relative_d", True)
        self.eye_drive_control = kwargs.get("drive_eye", None)
        self.eye_movement_offset = kwargs.get("delta_eye_arr", None)
        self.eye_open_offset = kwargs.get("delta_eye_open_n", 0)
        self.fade_effect_type = kwargs.get("fade_type", "")
        self.fade_out_affected_keys = kwargs.get("fade_out_keys", ("exp",))
        self.enable_blending = kwargs.get("flag_stitching", True)

        self.control_data = kwargs.get("ctrl_info", dict())
        self.global_control_info = kwargs.get("overall_ctrl_info", dict())

        assert self.audio_feature_extractor.supports_streaming or not self.realtime_mode

        crop_parameters = {
            "crop_scale": self.crop_factor,
            "crop_vx_ratio": self.crop_horizontal_ratio,
            "crop_vy_ratio": self.crop_vertical_ratio,
            "crop_flag_do_rot": self.enable_rotation,
        }
        frame_count = self.template_frame_count if self.template_frame_count > 0 else self.drive_frame_count
        source_data = self.avatar_processor(
            source_input,
            max_dim=self.max_dimension,
            n_frames=frame_count,
            **crop_parameters,
        )

        if len(source_data["source_info_list"]) > 1 and self.source_smoothing_kernel > 1:
            source_data["source_info_list"] = smooth_source_data(source_data["source_info_list"],
                                                                 smoothing_kernel=self.source_smoothing_kernel)

        self.source_data = source_data
        self.source_frame_count = len(source_data["source_info_list"])

        self.expression_controller.initialize(source_data, self.expression_value, eye_follow_mode=self.eye_follow_mode,
                                              additional_info=self.control_additional_info)

        first_frame_info = self.expression_controller.first_frame_info
        self.audio_motion_generator.initialize(
            first_frame_info,
            overlap_frames=self.overlap_frames,
            fixed_keypoint_condition=self.fixed_keypoint_condition,
            fixed_keypoint_dimension=self.fixed_keypoint_dimension,
            sampling_steps=self.sampling_steps,
            realtime_mode=self.realtime_mode,
            value_clip_range=self.value_clip_range,
            drive_smoothing_kernel=self.drive_smoothing_kernel,
        )

        is_image = source_data["is_image"]
        first_source_info = source_data['source_info_list'][0]
        self.motion_blender.initialize(
            total_frames=self.drive_frame_count,
            used_drive_keys=self.used_drive_keys,
            relative_drive=self.relative_drive,
            eye_drive_control=self.eye_drive_control,
            eye_movement_offset=self.eye_movement_offset,
            eye_open_offset=self.eye_open_offset,
            fade_out_affected_keys=self.fade_out_affected_keys,
            fade_effect_type=self.fade_effect_type,
            enable_blending=self.enable_blending,
            is_image=is_image,
            source_info=first_source_info,
            initial_drive=None,
            additional_info=self.control_additional_info,
            global_control_info=self.global_control_info,
        )

        self.output_destination = output_destination
        self.temp_output_path = output_destination + ".temp.mp4"
        self.video_writer = MediaOutputHandler(self.temp_output_path)
        self.writer_progress = tqdm(desc="writer")

        if self.realtime_mode:
            self.audio_features = self.audio_feature_extractor.audio_to_features(
                np.zeros((self.overlap_frames * 640,), dtype=np.float32), sample_rate=16000)
            assert len(self.audio_features) == self.overlap_frames, f"{len(self.audio_features)}"
        else:
            self.audio_features = np.zeros((0, self.audio_feature_extractor.feature_dimension), dtype=np.float32)
        self.condition_start_index = 0 - len(self.audio_features)

        MAX_QUEUE_SIZE = 100
        self.worker_error = None
        self.stop_signal = threading.Event()

        self.audio_to_motion_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.motion_blend_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.warp_3d_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.decode_3d_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.compositor_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.writer_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)

        self.worker_threads = [
            threading.Thread(target=self.audio_to_motion_worker),
            threading.Thread(target=self.motion_blend_worker),
            threading.Thread(target=self.warp_3d_worker),
            threading.Thread(target=self.decode_3d_worker),
            threading.Thread(target=self.compositor_worker),
            threading.Thread(target=self.writer_worker),
        ]

        for thread in self.worker_threads:
            thread.start()

    def _get_control_parameters(self, frame_id):
        try:
            if isinstance(self.control_data, dict):
                return self.control_data.get(frame_id, {})
            elif isinstance(self.control_data, list):
                return self.control_data[frame_id]
            else:
                return {}
        except Exception as e:
            traceback.print_exc()
            return {}

    def writer_worker(self):
        try:
            self._writer_worker()
        except Exception as e:
            self.worker_error = e
            self.stop_signal.set()

    def _writer_worker(self):
        while not self.stop_signal.is_set():
            try:
                frame_data = self.writer_queue.get(timeout=1)
            except queue.Empty:
                continue

            if frame_data is None:
                break
            result_frame = frame_data
            self.video_writer(result_frame, format="rgb")
            self.writer_progress.update()

    def compositor_worker(self):
        try:
            self._compositor_worker()
        except Exception as e:
            self.worker_error = e
            self.stop_signal.set()

    def _compositor_worker(self):
        while not self.stop_signal.is_set():
            try:
                item = self.compositor_queue.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                self.writer_queue.put(None)
                break
            frame_index, rendered_image = item
            background_frame = self.source_data["image_rgb_list"][frame_index]
            transformation_matrix = self.source_data["transform_matrix_list"][frame_index]
            composed_frame = self.background_compositor(background_frame, rendered_image, transformation_matrix)
            self.writer_queue.put(composed_frame)

    def decode_3d_worker(self):
        try:
            self._decode_3d_worker()
        except Exception as e:
            self.worker_error = e
            self.stop_signal.set()

    def _decode_3d_worker(self):
        while not self.stop_signal.is_set():
            try:
                item = self.decode_3d_queue.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                self.compositor_queue.put(None)
                break
            frame_index, features_3d = item
            rendered_image = self.feature_decoder_3d(features_3d)
            self.compositor_queue.put([frame_index, rendered_image])

    def warp_3d_worker(self):
        try:
            self._warp_3d_worker()
        except Exception as e:
            self.worker_error = e
            self.stop_signal.set()

    def _warp_3d_worker(self):
        while not self.stop_signal.is_set():
            try:
                item = self.warp_3d_queue.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                self.decode_3d_queue.put(None)
                break
            frame_index, source_features, drive_features = item
            source_3d_features = self.source_data["source_3d_features_list"][frame_index]
            warped_features = self.feature_warper_3d(source_3d_features, source_features, drive_features)
            self.decode_3d_queue.put([frame_index, warped_features])

    def motion_blend_worker(self):
        try:
            self._motion_blend_worker()
        except Exception as e:
            self.worker_error = e
            self.stop_signal.set()

    def _motion_blend_worker(self):
        while not self.stop_signal.is_set():
            try:
                item = self.motion_blend_queue.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                self.warp_3d_queue.put(None)
                break

            frame_index, drive_info, control_parameters = item

            source_info = self.source_data["source_info_list"][frame_index]

            blended_source, blended_drive = self.motion_blender(source_info, drive_info, **control_parameters)

            self.warp_3d_queue.put([frame_index, blended_source, blended_drive])

    def audio_to_motion_worker(self):
        try:
            self._audio_to_motion_worker()
        except Exception as e:
            self.worker_error = e
            self.stop_signal.set()

    def _audio_to_motion_worker(self):
        is_completed = False
        sequence_frames = self.audio_motion_generator.sequence_length
        valid_segment_length = self.audio_motion_generator.valid_segment_length
        audio_feature_dim = self.audio_feature_extractor.feature_dimension
        feature_buffer = np.zeros((0, audio_feature_dim), dtype=np.float32)

        result_keypoint_sequence = None
        valid_start_index = None if self.realtime_mode else 0

        global_index = 0
        local_index = 0
        generated_frame_index = 0

        while not self.stop_signal.is_set():
            try:
                audio_data = self.audio_to_motion_queue.get(timeout=1)
            except queue.Empty:
                continue
            if audio_data is None:
                is_completed = True
            else:
                feature_buffer = np.concatenate([feature_buffer, audio_data], 0)

            if not is_completed and feature_buffer.shape[0] < valid_segment_length:
                continue
            else:
                self.audio_features = np.concatenate([self.audio_features, feature_buffer], 0)
                feature_buffer = np.zeros((0, audio_feature_dim), dtype=np.float32)

            while True:
                audio_features_chunk = self.audio_features[local_index: local_index + sequence_frames]
                actual_valid_length = valid_segment_length

                if len(audio_features_chunk) == 0:
                    break
                elif len(audio_features_chunk) < sequence_frames:
                    if not is_completed:
                        break
                    else:
                        actual_valid_length = len(audio_features_chunk)
                        padding = np.stack([audio_features_chunk[-1]] * (sequence_frames - len(audio_features_chunk)),
                                           0)
                        audio_features_chunk = np.concatenate([audio_features_chunk, padding], 0)

                audio_condition = self.expression_controller(audio_features_chunk, global_index + self.condition_start_index)[None]

                result_keypoint_sequence = self.audio_motion_generator(audio_condition, result_keypoint_sequence)

                if valid_start_index is None:
                    valid_start_index = result_keypoint_sequence.shape[1] - self.audio_motion_generator.fusion_length
                    initial_drive = self.audio_motion_generator.convert_format(result_keypoint_sequence[0:1])[0]
                    self.motion_blender.initial_drive = initial_drive

                    local_index += actual_valid_length
                    global_index += actual_valid_length
                    continue
                else:
                    valid_keypoint_sequence = result_keypoint_sequence[:, valid_start_index: valid_start_index + actual_valid_length]
                    drive_info_list = self.audio_motion_generator.convert_format(valid_keypoint_sequence)

                    for drive_info in drive_info_list:
                        frame_index = _circular_index(generated_frame_index, self.source_frame_count)
                        control_parameters = self._get_control_parameters(generated_frame_index)

                        while not self.stop_signal.is_set():
                            try:
                                self.motion_blend_queue.put([frame_index, drive_info, control_parameters], timeout=1)
                                break
                            except queue.Full:
                                continue

                        generated_frame_index += 1

                    valid_start_index += actual_valid_length
                    local_index += actual_valid_length
                    global_index += actual_valid_length

                sequence_length = result_keypoint_sequence.shape[1]
                if sequence_length > sequence_frames * 2:
                    cut_length = sequence_length - sequence_frames * 2
                    result_keypoint_sequence = result_keypoint_sequence[:, cut_length:]
                    valid_start_index -= cut_length

                if local_index >= len(self.audio_features):
                    break

            feature_length = len(self.audio_features)
            if feature_length > sequence_frames * 2:
                cut_length = feature_length - sequence_frames * 2
                self.audio_features = self.audio_features[cut_length:]
                local_index -= cut_length

            if is_completed:
                break

        self.motion_blend_queue.put(None)

    def shutdown(self):
        self.audio_to_motion_queue.put(None)
        for thread in self.worker_threads:
            thread.join()

        try:
            self.video_writer.close()
            self.writer_progress.close()
        except:
            traceback.print_exc()

        if self.worker_error is not None:
            raise self.worker_error

    def process_audio_chunk(self, audio_chunk, chunk_config=(3, 5, 2)):
        audio_features = self.audio_feature_extractor(audio_chunk, chunk_config=chunk_config)
        while not self.stop_signal.is_set():
            try:
                self.audio_to_motion_queue.put(audio_features, timeout=1)
                break
            except queue.Full:
                continue
