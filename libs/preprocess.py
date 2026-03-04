import cv2
import numpy as np

def letterbox(img, new_shape=(640, 640), colour=(114, 114, 114), auto=False, 
              scaleFill=False, scaleup=True, stride=32):
    """
    Resize and pad image while meeting stride-multiple constraints. 
    By default, this function will scale to 640 x 640.
    Change the input shape in MODEL_SETTINGS['input_size'].

    Args:
        img (np.ndarray): Input image to be resized.
        new_shape (tuple[int, int]): Target shape (height, width) for the image.
        colour (tuple[int, int, int]): Colour of the padding.
        auto (bool): Whether to automatically resize the image to the nearest multiple of the stride.
        scaleFill (bool): Whether to scale the image to fill the new shape.
        scaleup (bool): Whether to scale up the image if the new shape is larger than the original shape.
        stride (int): The stride to use for the image.

    Returns: 
        img (np.ndarray): Resized and padded image.
        r (float): Scale ratio.
        pad (tuple[int, int]): Padding values (dw, dh) applied to the image.
    """
    shape = img.shape[:2]

    if isinstance(new_shape, (tuple, list)):
        if len(new_shape) == 2:
            new_shape = tuple(new_shape)
        else:
            new_shape = (new_shape[0], new_shape[0])
    else:
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up
        r = min(r, 1.0) # if the new_shape is larger than the original shape, scale down to the original shape

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))  # [width, height] for cv2.resize
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    

    # 0.1 buffer is for avoiding floating point errors, but you can consider removing it
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=colour)
    
    return img, r, (dw, dh)


def preprocess_image(img, input_size=640):
    """Preprocess image for ONNX model input."""
    # Letterbox resize
    img_resized, ratio, (dw, dh) = letterbox(img, new_shape=(input_size, input_size), auto=False)
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1] and transpose to CHW format
    img_normalised = img_rgb.astype(np.float32) / 255.0
    img_transposed = img_normalised.transpose(2, 0, 1)  # HWC to CHW
    
    # Add batch dimension
    img_input = np.expand_dims(img_transposed, axis=0)  # Shape: (1, 3, 640, 640)
    
    return img_input, ratio, (dw, dh)
