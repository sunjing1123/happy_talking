import imageio
import os


class MediaOutputHandler:
    def __init__(self, output_path, frame_rate=25, **kwargs):
        video_format = kwargs.get("format", "mp4")
        encoding_codec = kwargs.get("vcodec", "libx264")
        output_quality = kwargs.get("quality")
        pixel_format = kwargs.get("pixelformat", "yuv420p")
        block_size = kwargs.get("macro_block_size", 2)
        encoding_params = ["-crf", str(kwargs.get("crf", 18))]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        output_writer = imageio.get_writer(
            output_path,
            fps=frame_rate,
            format=video_format,
            codec=encoding_codec,
            quality=output_quality,
            ffmpeg_params=encoding_params,
            pixelformat=pixel_format,
            macro_block_size=block_size,
        )
        self.output_writer = output_writer

    def __call__(self, image_data, color_format="bgr"):
        if color_format == "bgr":
            processed_frame = image_data[..., ::-1]
        else:
            processed_frame = image_data
        self.output_writer.append_data(processed_frame)

    def close(self):
        self.output_writer.close()