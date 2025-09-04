# coding: utf-8

import numpy as np
import os.path as osp
from math import sin, cos, acos, degrees
import cv2

DATA_TYPE = np.float32
INTERPOLATION_METHOD = cv2.INTER_LINEAR

def _apply_image_transform(image, transformation_matrix, output_size, interpolation=INTERPOLATION_METHOD, border_mode=None):
    if isinstance(output_size, tuple) or isinstance(output_size, list):
        target_size = tuple(output_size)
    else:
        target_size = (output_size, output_size)

    if border_mode is not None:
        return cv2.warpAffine(
            image,
            transformation_matrix[:2, :],
            dsize=target_size,
            flags=interpolation,
            borderMode=border_mode,
            borderValue=(0, 0, 0),
        )
    else:
        return cv2.warpAffine(image, transformation_matrix[:2, :], dsize=target_size, flags=interpolation)

def _transform_coordinates(points, transformation_matrix):
    return points @ transformation_matrix[:2, :2].T + transformation_matrix[:2, 2]

def _extract_key_points_101(landmark_101, include_lip=True):
    left_eye_center = np.mean(landmark_101[[39, 42, 45, 48]], axis=0)
    right_eye_center = np.mean(landmark_101[[51, 54, 57, 60]], axis=0)

    if include_lip:
        eye_midpoint = (left_eye_center + right_eye_center) / 2
        lip_midpoint = (landmark_101[75] + landmark_101[81]) / 2
        key_points = np.stack([eye_midpoint, lip_midpoint], axis=0)
    else:
        key_points = np.stack([left_eye_center, right_eye_center], axis=0)
    return key_points

def _extract_key_points_106(landmark_106, include_lip=True):
    left_eye_center = np.mean(landmark_106[[33, 35, 40, 39]], axis=0)
    right_eye_center = np.mean(landmark_106[[87, 89, 94, 93]], axis=0)

    if include_lip:
        eye_midpoint = (left_eye_center + right_eye_center) / 2
        lip_midpoint = (landmark_106[52] + landmark_106[61]) / 2
        key_points = np.stack([eye_midpoint, lip_midpoint], axis=0)
    else:
        key_points = np.stack([left_eye_center, right_eye_center], axis=0)
    return key_points

def _extract_key_points_203(landmark_203, include_lip=True):
    left_eye_center = np.mean(landmark_203[[0, 6, 12, 18]], axis=0)
    right_eye_center = np.mean(landmark_203[[24, 30, 36, 42]], axis=0)
    if include_lip:
        eye_midpoint = (left_eye_center + right_eye_center) / 2
        lip_midpoint = (landmark_203[48] + landmark_203[66]) / 2
        key_points = np.stack([eye_midpoint, lip_midpoint], axis=0)
    else:
        key_points = np.stack([left_eye_center, right_eye_center], axis=0)
    return key_points

def _extract_key_points_68(landmark_68, include_lip=True):
    landmark_indices = np.array([31, 37, 40, 43, 46, 49, 55], dtype=np.int32) - 1
    if include_lip:
        five_points = np.stack(
            [
                np.mean(landmark_68[landmark_indices[[1, 2]], :], 0),
                np.mean(landmark_68[landmark_indices[[3, 4]], :], 0),
                landmark_68[landmark_indices[0], :],
                landmark_68[landmark_indices[5], :],
                landmark_68[landmark_indices[6], :],
            ],
            axis=0,
        )
        key_points = np.stack([(five_points[0] + five_points[1]) / 2, (five_points[3] + five_points[4]) / 2], axis=0)
    else:
        key_points = np.stack(
            [
                np.mean(landmark_68[landmark_indices[[1, 2]], :], 0),
                np.mean(landmark_68[landmark_indices[[3, 4]], :], 0),
            ],
            axis=0,
        )
    return key_points

def _extract_key_points_5(five_points, include_lip=True):
    if include_lip:
        key_points = np.stack([(five_points[0] + five_points[1]) / 2, (five_points[3] + five_points[4]) / 2], axis=0)
    else:
        key_points = np.stack([five_points[0], five_points[1]], axis=0)
    return key_points

def _extract_key_points_9(nine_points, include_lip=True):
    if include_lip:
        processed_points = np.stack(
            [
                (nine_points[2] + nine_points[3]) / 2,
                (nine_points[0] + nine_points[1]) / 2,
                nine_points[4],
                (nine_points[5] + nine_points[6]) / 2,
            ],
            axis=0,
        )
        key_points = np.stack([(processed_points[0] + processed_points[1]) / 2, processed_points[3]], axis=0)
    else:
        key_points = np.stack(
            [
                (nine_points[2] + nine_points[3]) / 2,
                (nine_points[0] + nine_points[1]) / 2,
            ],
            axis=0,
        )
    return key_points

def _extract_reference_points(landmarks, include_lip=True):
    if landmarks.shape[0] == 101:
        key_points = _extract_key_points_101(landmarks, include_lip=include_lip)
    elif landmarks.shape[0] == 106:
        key_points = _extract_key_points_106(landmarks, include_lip=include_lip)
    elif landmarks.shape[0] == 68:
        key_points = _extract_key_points_68(landmarks, include_lip=include_lip)
    elif landmarks.shape[0] == 5:
        key_points = _extract_key_points_5(landmarks, include_lip=include_lip)
    elif landmarks.shape[0] == 203:
        key_points = _extract_key_points_203(landmarks, include_lip=include_lip)
    elif landmarks.shape[0] > 101:
        key_points = _extract_key_points_101(landmarks[:101], include_lip=include_lip)
    elif landmarks.shape[0] == 9:
        key_points = _extract_key_points_9(landmarks, include_lip=include_lip)
    else:
        raise Exception(f"Unknown landmark shape: {landmarks.shape}")

    if not include_lip:
        vector = key_points[1] - key_points[0]
        key_points[1, 0] = key_points[0, 0] - vector[1]
        key_points[1, 1] = key_points[0, 1] + vector[0]

    return key_points

def _calculate_region_parameters(
    landmarks,
    scaling_factor=1.5,
    square_format=True,
    horizontal_offset=0,
    vertical_offset=0,
    use_degrees=False,
    **kwargs,
):
    key_points = _extract_reference_points(landmarks, use_lip=kwargs.get("use_lip", True))

    vertical_vector = key_points[1] - key_points[0]
    magnitude = np.linalg.norm(vertical_vector)
    if magnitude <= 1e-3:
        vertical_vector = np.array([0, 1], dtype=DATA_TYPE)
    else:
        vertical_vector /= magnitude
    horizontal_vector = np.array((vertical_vector[1], -vertical_vector[0]), dtype=DATA_TYPE)

    rotation_angle = acos(horizontal_vector[0])
    if horizontal_vector[1] < 0:
        rotation_angle = -rotation_angle

    rotation_matrix = np.array([horizontal_vector, vertical_vector])

    centroid = np.mean(landmarks, axis=0)
    rotated_points = (landmarks - centroid) @ rotation_matrix.T
    min_point = np.min(rotated_points, axis=0)
    max_point = np.max(rotated_points, axis=0)
    rotated_centroid = (min_point + max_point) / 2

    dimensions = max_point - min_point
    if square_format:
        max_dimension = max(dimensions[0], dimensions[1])
        dimensions[0] = max_dimension
        dimensions[1] = max_dimension

    dimensions *= scaling_factor
    center_point = centroid + horizontal_vector * rotated_centroid[0] + vertical_vector * rotated_centroid[1]
    center_point = center_point + horizontal_vector * (horizontal_offset * dimensions) + vertical_vector * (vertical_offset * dimensions)

    if use_degrees:
        rotation_angle = degrees(rotation_angle)

    return center_point, dimensions, rotation_angle

def _calculate_bounding_box(landmarks, **kwargs):
    center, dimensions, angle = _calculate_region_parameters(landmarks, **kwargs)
    center_x, center_y = center
    width, height = dimensions

    bounding_box = np.array(
        [
            [center_x - width / 2, center_y - height / 2],
            [center_x + width / 2, center_y - height / 2],
            [center_x + width / 2, center_y + height / 2],
            [center_x - width / 2, center_y + height / 2],
        ],
        dtype=DATA_TYPE,
    )

    rotated_bounding_box = bounding_box.copy()
    rotation_matrix = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=DATA_TYPE
    )

    rotated_bounding_box = (rotated_bounding_box - center) @ rotation_matrix.T + center

    return {
        "center": center,
        "dimensions": dimensions,
        "angle": angle,
        "bounding_box": bounding_box,
        "rotated_bounding_box": rotated_bounding_box,
    }

def _crop_image_with_bounding_box(
    image, bounding_box, landmarks=None, output_size=512, rotation_angle=None, apply_rotation=False, **kwargs
):
    left, top, right, bottom = bounding_box
    if int(right - left) != int(bottom - top):
        print(f"Width {right-left} != Height {bottom-top}")
    size = right - left

    source_center = np.array([(left + right) / 2, (top + bottom) / 2], dtype=DATA_TYPE)
    target_center = np.array([output_size / 2, output_size / 2], dtype=DATA_TYPE)

    scale_factor = output_size / size
    if apply_rotation and rotation_angle is not None:
        cos_theta, sin_theta = cos(rotation_angle), sin(rotation_angle)
        src_x, src_y = source_center[0], source_center[1]
        tgt_x, tgt_y = target_center[0], target_center[1]
        transformation_matrix = np.array(
            [
                [scale_factor * cos_theta, scale_factor * sin_theta, tgt_x - scale_factor * (cos_theta * src_x + sin_theta * src_y)],
                [
                    -scale_factor * sin_theta,
                    scale_factor * cos_theta,
                    tgt_y - scale_factor * (-sin_theta * src_x + cos_theta * src_y),
                ],
            ],
            dtype=DATA_TYPE,
        )
    else:
        transformation_matrix = np.array(
            [
                [scale_factor, 0, target_center[0] - scale_factor * source_center[0]],
                [0, scale_factor, target_center[1] - scale_factor * source_center[1]],
            ],
            dtype=DATA_TYPE,
        )

    cropped_image = _apply_image_transform(
        image, transformation_matrix, output_size=output_size, border_mode=kwargs.get("borderMode", None)
    )
    cropped_landmarks = _transform_coordinates(landmarks, transformation_matrix) if landmarks is not None else None

    transformation_matrix_3x3 = np.vstack([transformation_matrix, np.array([0, 0, 1], dtype=DATA_TYPE)])
    inverse_transformation = np.linalg.inv(transformation_matrix_3x3)

    return {
        "cropped_image": cropped_image,
        "cropped_landmarks": cropped_landmarks,
        "forward_transform": transformation_matrix_3x3,
        "inverse_transform": inverse_transformation,
    }

def _estimate_transformation_matrix(
    landmarks, output_size, scaling_factor=1.5, horizontal_offset=0, vertical_offset=-0.1, apply_rotation=True, **kwargs
):
    center, dimensions, angle = _calculate_region_parameters(
        landmarks,
        scaling_factor=scaling_factor,
        horizontal_offset=horizontal_offset,
        vertical_offset=vertical_offset,
        use_lip=kwargs.get("use_lip", True),
    )

    scale_factor = output_size / dimensions[0]
    target_center = np.array([output_size / 2, output_size / 2], dtype=DATA_TYPE)

    if apply_rotation:
        cos_theta, sin_theta = cos(angle), sin(angle)
        center_x, center_y = center[0], center[1]
        tgt_x, tgt_y = target_center[0], target_center[1]
        transformation_matrix = np.array(
            [
                [scale_factor * cos_theta, scale_factor * sin_theta, tgt_x - scale_factor * (cos_theta * center_x + sin_theta * center_y)],
                [
                    -scale_factor * sin_theta,
                    scale_factor * cos_theta,
                    tgt_y - scale_factor * (-sin_theta * center_x + cos_theta * center_y),
                ],
            ],
            dtype=DATA_TYPE,
        )
    else:
        transformation_matrix = np.array(
            [
                [scale_factor, 0, target_center[0] - scale_factor * center[0]],
                [0, scale_factor, target_center[1] - scale_factor * center[1]],
            ],
            dtype=DATA_TYPE,
        )

    transformation_matrix_3x3 = np.vstack([transformation_matrix, np.array([0, 0, 1])])
    inverse_matrix = np.linalg.inv(transformation_matrix_3x3)

    return transformation_matrix, inverse_matrix[:2, ...]

def crop_image_region(image, landmarks: np.ndarray, **kwargs):
    output_size = kwargs.get("output_size", 224)
    scaling_factor = kwargs.get("scaling_factor", 1.5)
    vertical_offset = kwargs.get("vertical_offset", -0.1)

    transform_landmarks = kwargs.get("transform_landmarks", True)

    transformation_matrix, _ = _estimate_transformation_matrix(
        landmarks,
        output_size=output_size,
        scaling_factor=scaling_factor,
        vertical_offset=vertical_offset,
        apply_rotation=kwargs.get("apply_rotation", True),
    )

    cropped_image = _apply_image_transform(image, transformation_matrix, output_size)
    if transform_landmarks:
        transformed_landmarks = _transform_coordinates(landmarks, transformation_matrix)
    else:
        transformed_landmarks = None

    forward_transform = np.vstack([transformation_matrix, np.array([0, 0, 1], dtype=DATA_TYPE)])
    inverse_transform = np.linalg.inv(forward_transform)

    return {
        "forward_transform": forward_transform,
        "inverse_transform": inverse_transform,
        "cropped_image": cropped_image,
        "transformed_landmarks": transformed_landmarks,
    }

def compute_average_bounding_box(bounding_box_list):
    if len(bounding_box_list) == 0:
        return None
    bounding_box_array = np.array(bounding_box_list)
    return np.mean(bounding_box_array, axis=0).tolist()

def prepare_compositing_mask(mask_image, inverse_transform, output_size):
    original_mask = _apply_image_transform(mask_image, inverse_transform, output_size)
    original_mask = original_mask.astype(np.float32) / 255.0
    return original_mask

def composite_images(cropped_image, inverse_transform, original_image, mask_image):
    output_size = (original_image.shape[1], original_image.shape[0])
    warped_image = _apply_image_transform(cropped_image, inverse_transform, output_size=output_size)
    result = np.clip(mask_image * warped_image + (1 - mask_image) * original_image, 0, 255).astype(
        np.uint8
    )
    return result