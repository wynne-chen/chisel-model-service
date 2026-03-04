import cv2
import numpy as np
from typing import List, Tuple, Optional


def xywh2xyxy(x):
    """Convert bounding box format from [x_center, y_center, width, height] to [x1, y1, x2, y2]."""
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # x1
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # y1
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # x2
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # y2
    return y

def nms(boxes, scores, iou_threshold=0.45):
    """Apply Non-Maximum Suppression."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep

def process_masks(mask_coeffs, protos, original_shape, input_shape, ratio, pad, boxes_xyxy_input=None, use_bbox_cropping=False):
    """
    Process prototype masks with mask coefficients to generate instance segmentation masks.

    1. Linear combination of prototypes using coefficients
    2. Sigmoid activation
    3. Upsample from prototype resolution to input resolution
    4. Remove letterbox padding using scale_image logic
    5. Optionally crop to bounding boxes at input resolution (soft crop, matching crop_mask) if use_bbox_cropping=True
    6. Resize to original image dimensions
    
    Args:
        mask_coeffs: Mask coefficients, shape (N, 32)
        protos: Prototype masks, shape (32, H, W) - e.g., (32, 320, 320)
        original_shape: Original image shape (height, width)
        input_shape: Model input shape (height, width) - e.g., (1280, 1280)
        ratio: Resize ratio from letterbox (gain)
        pad: Padding (dw, dh) applied during letterbox (already divided by 2)
        boxes_xyxy_input: Bounding boxes in input space (x1, y1, x2, y2), shape (N, 4)
                         If None, masks are not cropped to bounding boxes
        use_bbox_cropping: If True, crop masks to bounding boxes (default: False).
                          Note: Bbox cropping can cause straight edge artifacts.
                          Set to False to use full masks.
    
    Returns:
        Masks in original image space, shape (N, height, width)
    """
    
    c, mh, mw = protos.shape  # e.g., (32, 320, 320)
    
    # step 1: Linear combination of prototypes
    # (N, 32) @ (32, mh*mw) -> (N, mh*mw) -> (N, mh, mw)
    masks = np.matmul(mask_coeffs, protos.reshape(c, -1)).reshape(-1, mh, mw)
    
    # step 2: Sigmoid activation to normalise to [0, 1]
    masks = 1 / (1 + np.exp(-masks))
    
    # step 3: Upsample to input size (e.g., 320x320 -> 1280x1280)
    # cv2.resize expects (width, height), so we use (input_shape[1], input_shape[0])
    masks_upsampled = []
    for mask in masks:
        mask_resized = cv2.resize(mask, (input_shape[1], input_shape[0]), 
                                  interpolation=cv2.INTER_LINEAR)
        masks_upsampled.append(mask_resized)
    masks_upsampled = np.array(masks_upsampled)  # Shape: (N, input_h, input_w)
    
    # Zero out padding regions to remove noise/interpolation artifacts
    # Calculate padding coordinates for zeroing
    dw, dh = pad
    top_padding = int(round(dh - 0.1))
    bottom_padding = int(round(dh + 0.1))
    left_padding = int(round(dw - 0.1))
    right_padding = int(round(dw + 0.1))
    
    # Calculate unpadded region
    unpadded_height = int(round(original_shape[0] * ratio))
    unpadded_width = int(round(original_shape[1] * ratio))
    
    # Zero out padding regions (top, bottom, left, right)
    for i in range(len(masks_upsampled)):
        # Zero top padding
        if top_padding > 0:
            masks_upsampled[i, :top_padding, :] = 0
        # Zero bottom padding
        if bottom_padding > 0:
            masks_upsampled[i, input_shape[0] - bottom_padding:, :] = 0
        # Zero left padding
        if left_padding > 0:
            masks_upsampled[i, :, :left_padding] = 0
        # Zero right padding
        if right_padding > 0:
            masks_upsampled[i, :, input_shape[1] - right_padding:] = 0
    
    # Step 4: Remove letterbox padding 
    # The unpadded size is: original_shape * ratio (matching letterbox's new_unpad calculation)
    
    # The unpadded region starts at (top_padding, left_padding) and has size (unpadded_height, unpadded_width)
    top = top_padding
    left = left_padding
    bottom = top + unpadded_height
    right = left + unpadded_width
    
    # bounds checking to ensure the unpadded region is within the input shape
    top = max(0, top)
    left = max(0, left)
    bottom = min(input_shape[0], bottom)
    right = min(input_shape[1], right)
    
    # Extract unpadded region (remove letterbox padding)
    masks_unpadded = masks_upsampled[:, top:bottom, left:right]
    
    # Step 4b: Crop to bounding boxes at unpadded input resolution if use_bbox_cropping is True
   
    if use_bbox_cropping and boxes_xyxy_input is not None:
        
        unpadded_height, unpadded_width = masks_unpadded.shape[1], masks_unpadded.shape[2]
        
        # Convert boxes from input space (with padding) to unpadded space
        # Boxes are in input space (1280x1280), need to convert to unpadded space
        boxes_unpadded = boxes_xyxy_input.copy()
        boxes_unpadded[:, [0, 2]] = boxes_unpadded[:, [0, 2]] - left  # Subtract left padding
        boxes_unpadded[:, [1, 3]] = boxes_unpadded[:, [1, 3]] - top   # Subtract top padding
        
        # Clip boxes to unpadded region bounds
        boxes_unpadded[:, [0, 2]] = np.clip(boxes_unpadded[:, [0, 2]], 0, unpadded_width)
        boxes_unpadded[:, [1, 3]] = np.clip(boxes_unpadded[:, [1, 3]], 0, unpadded_height)
        
        
        # Apply soft crop (matching crop_mask from ops.py)
        # Create coordinate grids
        masks_cropped = []
        for (mask, box) in (zip(masks_unpadded, boxes_unpadded)):
            x1, y1, x2, y2 = box
            h, w = mask.shape
            
            # Create coordinate grids (matching crop_mask logic)
            r = np.arange(w, dtype=np.float32)[None, None, :]  # (1, 1, w)
            c = np.arange(h, dtype=np.float32)[None, :, None]  # (1, h, 1)
            
            # Create soft crop mask: 1 inside bbox, 0 outside (matching crop_mask)
            crop_mask = ((r >= x1) & (r < x2) & (c >= y1) & (c < y2)).astype(np.float32)
            crop_mask = crop_mask.squeeze()  # (h, w)
            
            # Apply soft crop (multiplication, not hard cut)
            mask_cropped = mask * crop_mask
            masks_cropped.append(mask_cropped)
            
        
        masks_cropped = np.array(masks_cropped)
        
    else:
        masks_cropped = masks_unpadded
    
    # Step 5: Resize to original image dimensions
    masks_original = []
    for mask in masks_cropped:
        if mask.size > 0:
            mask_resized = cv2.resize(mask, (original_shape[1], original_shape[0]), 
                                      interpolation=cv2.INTER_LINEAR)
        else:
            # Fallback: create empty mask if cropping failed
            mask_resized = np.zeros((original_shape[0], original_shape[1]), dtype=np.float32)
        masks_original.append(mask_resized)
    
    masks_original = np.array(masks_original)

    return masks_original



def postprocess_output(output0, output1, img_shape, input_shape, ratio, pad, 
                       confidence=0.25, iou_threshold=0.45, use_bbox_cropping=False):
    """
    Post-process ONNX model outputs for YOLOv11-seg with dynamic shapes.
   
    -------------------------
    output0: Shape (1, 37, x) - Detection output
        - 1 = batch size
        - 37 = features per detection: [x, y, w, h, class_conf, 32 mask_coefficients]
          * x, y, w, h = bounding box (center x, center y, width, height)
          * class_conf = confidence score for the class (single class in your case)
          * 32 mask_coefficients = coefficients to combine prototype masks
        - x = number of anchor points/detections (varies with input size)
          * For 1280x1280 input: typically 80*80*5.25 = 33600 anchor points
          * Each anchor point is a potential detection
    
    output1: Shape (1, 32, y, y) - Prototype masks
        - 1 = batch size
        - 32 = number of prototype masks (shared across all detections)
        - y, y = spatial dimensions of prototype masks (1/4 of NxN input, e.g., 320x320 for 1280x1280 input)
    -------------------------
    
    Args:
        output0: Detection output
        output1: Prototype masks
        img_shape: Original image shape (height, width)
        input_shape: Model input shape (e.g., (640, 640))
        ratio: Resize ratio
        pad: Padding (dw, dh)
        confidence: Confidence threshold
        iou_threshold: IoU threshold for NMS
        use_bbox_cropping: If True, crop masks to bounding boxes (default: False)
    
    Returns:
        masks: Binary masks (one per detected instance)
        boxes: Bounding boxes
        confidences: Confidence scores
    """
    # Remove batch dimension
    predictions = output0[0]  # Shape: (37, 33600)
    protos = output1[0]  # Shape: (32, 320, 320) or similar
    
    # Transpose to (x, 37)
    predictions = predictions.T
    
    # Extract components for single-class model
    # Format: [x, y, w, h, class_conf, 32 mask_coefficients]
    boxes_xywh = predictions[:, :4]
    class_confidences = predictions[:, 4:5]  # Single class confidence
    mask_coeffs = predictions[:, 5:37]  # 32 mask coefficients
    
    # Filter by confidence
    mask = class_confidences.squeeze() >= confidence
    
    if not mask.any():
        return np.array([]), np.array([]), np.array([])
    
    boxes_xywh = boxes_xywh[mask]
    confidences = class_confidences[mask].squeeze()
    mask_coeffs = mask_coeffs[mask]
    
    # Convert boxes to xyxy format (still in model input space)
    boxes_xyxy = xywh2xyxy(boxes_xywh)
    
    # Apply NMS in model space
    keep_indices = nms(boxes_xyxy, confidences, iou_threshold)
    
    if len(keep_indices) == 0:
        return np.array([]), np.array([]), np.array([])
    
    boxes_xyxy = boxes_xyxy[keep_indices]
    confidences = confidences[keep_indices]
    mask_coeffs = mask_coeffs[keep_indices]
    
    # Keep boxes in input space for mask cropping (will scale to original later)
    boxes_xyxy_input = boxes_xyxy.copy()
    
    # Scale boxes to original image coordinates (for return value)
    dw, dh = pad

    left_padding = int(round(dw - 0.1))
    top_padding = int(round(dh - 0.1))
    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - left_padding) / ratio
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - top_padding) / ratio
    
    # Clip boxes to image boundaries
    boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, img_shape[1])
    boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, img_shape[0])
    
    # Process masks (pass boxes in input space for cropping)
    masks = process_masks(mask_coeffs, protos, img_shape, input_shape, ratio, pad, boxes_xyxy_input, use_bbox_cropping=use_bbox_cropping)
    
    return masks, boxes_xyxy, confidences

def postprocess_yolo_masks(
    outputs: List[np.ndarray], 
    original_shape: Tuple[int, int], 
    ratio: float, 
    pad: Tuple[float, float],
    input_size: int = 640,
    conf_threshold: float = 0.1,
    use_bbox_cropping: bool = False
) -> Optional[np.ndarray]:
    """
    Postprocess YOLO-based ONNX model outputs to get binary masks.
    
    Wrapper function that uses postprocess_output to handle YOLOv11-seg format.
    Combines multiple instance masks into a single binary mask.
    """
    if not outputs or len(outputs) == 0:
        return None
    
    output0 = outputs[0]  # Detection output
    output1 = outputs[1]  # Prototype masks
    
    if output0.size == 0 or output1.size == 0:
        return None
    

    masks, boxes, confidences = postprocess_output(
        output0, output1, original_shape, (input_size, input_size),
        ratio, pad, confidence=conf_threshold, iou_threshold=0.45, use_bbox_cropping=use_bbox_cropping
    )
    
    if len(masks) == 0:
        # No detections - return empty mask
        return np.zeros(original_shape, dtype=np.uint8)
    
    # Combine all masks with confidence weighting (matching reference approach)
    if len(masks) > 1:
        # Weight masks by confidence and combine using max
        conf_tensor = masks * confidences[:, None, None]
        result_mask = np.max(conf_tensor, axis=0)
    else:
        result_mask = masks[0] * confidences[0]
    
    # Convert to binary mask with threshold
    binary_mask = (result_mask > conf_threshold).astype(np.uint8) * 255
    
    return binary_mask

