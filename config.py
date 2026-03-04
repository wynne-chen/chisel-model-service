import os
import onnxruntime as ort

# constants

COLOUR_DICTIONARY = {
    "building": (255, 0, 255),  # building - magenta
    "vegetation": (0, 255, 0),  # vegetation - green
    "water": (255, 165, 0),     # water - blue
    "road": (30, 145, 255),     # road - orange
}

CATEGORY_TO_ID = {"building": 1, "vegetation": 2, "water": 3, "road": 4}


# model-specific settings 

MODEL_SETTINGS = {
    "vegetation": {
        "confidence": 0.25,
        "input_size": 1280,
        "use_bbox_cropping": False
    },
    "building": {
        "confidence": 0.35,
        "input_size": 1280,
        "use_bbox_cropping": False
    },
    "water": {
        "confidence": 0.02,
        "input_size": 1280,
        "use_bbox_cropping": True
    },
    "road": {
        "confidence": 0.15,
        "input_size": 1280,
        "use_bbox_cropping": False
    }
}


# threading configuration

cpu_count = os.cpu_count() or 1
gpu_available = 'CUDAExecutionProvider' in ort.get_available_providers()

PREFER_GPU = True # set to False to force CPU-only mode even if GPU is available

if gpu_available and PREFER_GPU:
    # TODO: adjust this according to load testing and performance monitoring
    # current value is 2 * number of models to allow for 2-3 concurrent requests
    # if CPU usage is high with no performance gain, decrease this value and allow GPU to handle
    THREAD_POOL_SIZE = 2 * len(MODEL_SETTINGS)
else:
    THREAD_POOL_SIZE = cpu_count # increase if CPU is the bottleneck

MODEL_TIMEOUT = 30






