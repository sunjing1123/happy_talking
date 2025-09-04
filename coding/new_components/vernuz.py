import cv2
import numpy as np
from ..utils.mix import blend_images_cy
from ..utils.get_mask import get_mask


class ImageCompositorNumpy:
    def __init__(
            self,
            mask_template_path=None,
    ):
        if mask_template_path is None:
            alpha_mask = get_mask(512, 512, 0.9, 0.9)
            self.alpha_channel = np.concatenate([alpha_mask] * 3, 2)
        else:
            alpha_mask = cv2.imread(mask_template_path, cv2.IMREAD_COLOR)
            self.alpha_channel = alpha_mask.astype(np.float32) / 255.0

    def __call__(self, background_frame, foreground_image, transformation_matrix):
        height, width = background_frame.shape[:2]
        warped_alpha = cv2.warpAffine(
            self.alpha_channel, transformation_matrix[:2, :], dsize=(width, height), flags=cv2.INTER_LINEAR
        ).clip(0, 1)
        warped_foreground = cv2.warpAffine(
            foreground_image, transformation_matrix[:2, :], dsize=(width, height), flags=cv2.INTER_LINEAR
        )
        composite_result = warped_alpha * warped_foreground + (1 - warped_alpha) * background_frame
        composite_result = np.clip(composite_result, 0, 255)
        composite_result = composite_result.astype(np.uint8)
        return composite_result


class ImageCompositor:
    def __init__(
            self,
            mask_template_path=None,
    ):
        if mask_template_path is None:
            alpha_mask = get_mask(512, 512, 0.9, 0.9)
            alpha_mask = np.concatenate([alpha_mask] * 3, 2)
        else:
            alpha_mask = cv2.imread(mask_template_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0

        self.alpha_channel = np.ascontiguousarray(alpha_mask)[:, :, 0]
        self.output_buffer = None

    def __call__(self, background_frame, foreground_image, transformation_matrix):
        height, width = background_frame.shape[:2]
        warped_alpha = cv2.warpAffine(
            self.alpha_channel, transformation_matrix[:2, :], dsize=(width, height), flags=cv2.INTER_LINEAR
        ).clip(0, 1)
        warped_foreground = cv2.warpAffine(
            foreground_image, transformation_matrix[:2, :], dsize=(width, height), flags=cv2.INTER_LINEAR
        )
        self.output_buffer = np.empty((height, width, 3), dtype=np.uint8)

        blend_images_cy(warped_alpha, warped_foreground, background_frame, self.output_buffer)

        return self.output_buffer