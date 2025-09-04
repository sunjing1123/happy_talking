import numpy as np


def generate_alpha_mask(width, height, width_ratio=0.9, height_ratio=0.9):
    inner_width = int(width * width_ratio)
    inner_height = int(height * height_ratio)

    x_start = (width - inner_width) // 2
    x_end = x_start + inner_width

    y_start = (height - inner_height) // 2
    y_end = y_start + inner_height

    alpha_channel = np.ones((height, width), dtype=np.float32)

    horizontal_line = np.linspace(0, 0, inner_width)[None, :]
    vertical_gradient = np.linspace(0, 1, y_start)[:, None]
    top_gradient = np.sqrt(horizontal_line ** 2 + vertical_gradient ** 2).astype(np.float32)
    alpha_channel[0:y_start, x_start:x_end] = top_gradient

    horizontal_line = np.linspace(0, 0, inner_width)[None, :]
    vertical_gradient = np.linspace(1, 0, height - y_end)[:, None]
    bottom_gradient = np.sqrt(horizontal_line ** 2 + vertical_gradient ** 2).astype(np.float32)
    alpha_channel[y_end:height, x_start:x_end] = bottom_gradient

    horizontal_gradient = np.linspace(0, 1, x_start)[None, :]
    vertical_line = np.linspace(0, 0, inner_height)[:, None]
    left_gradient = np.sqrt(horizontal_gradient ** 2 + vertical_line ** 2).astype(np.float32)
    alpha_channel[y_start:y_end, 0:x_start] = left_gradient

    # Right edge
    horizontal_gradient = np.linspace(1, 0, width - x_end)[None, :]
    vertical_line = np.linspace(0, 0, inner_height)[:, None]
    right_gradient = np.sqrt(horizontal_gradient ** 2 + vertical_line ** 2).astype(np.float32)
    alpha_channel[y_start:y_end, x_end:width] = right_gradient

    # Top-left corner
    horizontal_gradient = np.linspace(1, 0, x_start)[None, :]
    vertical_gradient = np.linspace(1, 0, y_start)[:, None]
    top_left_gradient = np.sqrt(horizontal_gradient ** 2 + vertical_gradient ** 2).astype(np.float32)
    top_left_gradient = 1 - np.clip(top_left_gradient, 0, 1)
    alpha_channel[0:y_start, 0:x_start] = top_left_gradient

    # Top-right corner
    horizontal_gradient = np.linspace(0, 1, width - x_end)[None, :]
    vertical_gradient = np.linspace(1, 0, y_start)[:, None]
    top_right_gradient = np.sqrt(horizontal_gradient ** 2 + vertical_gradient ** 2).astype(np.float32)
    top_right_gradient = 1 - np.clip(top_right_gradient, 0, 1)
    alpha_channel[0:y_start, x_end:width] = top_right_gradient

    # Bottom-left corner
    horizontal_gradient = np.linspace(1, 0, x_start)[None, :]
    vertical_gradient = np.linspace(0, 1, height - y_end)[:, None]
    bottom_left_gradient = np.sqrt(horizontal_gradient ** 2 + vertical_gradient ** 2).astype(np.float32)
    bottom_left_gradient = 1 - np.clip(bottom_left_gradient, 0, 1)
    alpha_channel[y_end:height, 0:x_start] = bottom_left_gradient

    # Bottom-right corner
    horizontal_gradient = np.linspace(0, 1, width - x_end)[None, :]
    vertical_gradient = np.linspace(0, 1, height - y_end)[:, None]
    bottom_right_gradient = np.sqrt(horizontal_gradient ** 2 + vertical_gradient ** 2).astype(np.float32)
    bottom_right_gradient = 1 - np.clip(bottom_right_gradient, 0, 1)
    alpha_channel[y_end:height, x_end:width] = bottom_right_gradient

    return alpha_channel[:, :, None]