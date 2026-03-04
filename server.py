import os
import time
import logging
import concurrent.futures
import base64
import cv2
import litserve as ls
import numpy as np
from io import BytesIO
from PIL import Image
import onnxruntime as ort
from fastapi import HTTPException
from dotenv import load_dotenv
from typing import List, Optional, Tuple
import gc
import threading

from libs.mask_processor import MaskProcessor
from libs.preprocess import preprocess_image
from libs.postprocess import postprocess_yolo_masks

from config import MODEL_SETTINGS, CATEGORY_TO_ID, THREAD_POOL_SIZE, MODEL_TIMEOUT, COLOUR_DICTIONARY
from logging_config import setup_logging


class ONNXModelWrapper:
    """
    Thread-safe ONNX model wrapper with optimised session settings
    """
    
    def __init__(self, model_path: str, category_name: str):
        self.model_path = model_path
        self.category_name = category_name
        self.session = None
        self._lock = threading.Lock()
        self.logger = logging.getLogger(__name__)
        self._setup_session()

    
    def _setup_session(self):
        """
        Setup ONNX Runtime session with optimisation
        """

        try:
            # Optimised session options
            sess_options = ort.SessionOptions()
            sess_options.enable_mem_pattern = True
            sess_options.enable_cpu_mem_arena = False
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
            
            # Threading configuration for ONNX Runtime
            sess_options.intra_op_num_threads = 2  # Threads per model
            sess_options.inter_op_num_threads = 1  # Sequential ops
            
            # Use available providers
            providers = ['CPUExecutionProvider']
            available = ort.get_available_providers()
            if 'CUDAExecutionProvider' in available:
                providers.insert(0, 'CUDAExecutionProvider')
            
            self.session = ort.InferenceSession(
                self.model_path, 
                sess_options=sess_options,
                providers=providers
            )
            
            self.logger.info(f"Loaded {self.category_name} model with providers: {self.session.get_providers()}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_path}: {e}")
            raise
    
    def predict(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        """
        Thread-safe prediction
        """

        with self._lock:
            try:
                input_name = self.session.get_inputs()[0].name
                output_names = [output.name for output in self.session.get_outputs()]
                outputs = self.session.run(output_names, {input_name: input_tensor})
                
                # print output shapes for debugging
                if len(outputs) > 0:
                    self.logger.debug(f"{self.category_name} model outputs: {[out.shape for out in outputs]}")
                
                return outputs
            except Exception as e:
                self.logger.error(f"Prediction failed for {self.category_name}: {e}")
                return []



class ChiselAPI(ls.LitAPI):
    def __init__(self, models_dir="./models"):
        super().__init__()
        self.models_dir = models_dir
        self.models = {}
        self.executor = None
        self.logger = logging.getLogger(__name__)
        self.thread_pool_size = THREAD_POOL_SIZE
        self.timeout = MODEL_TIMEOUT
        
    def setup(self, device):
        """Setup all 4 ONNX models"""
        self.logger.info(f"Setting up models on device: {device}")
        
        setup_start_time = time.time()
        
        # initialise thread pool for concurrent processing
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.thread_pool_size)
        
        # Load all 4 models
        model_files = {
            "building": "building.onnx",
            "vegetation": "vegetation.onnx", 
            "water": "water.onnx",
            "road": "road.onnx"
        }
        
        for category_name, filename in model_files.items():
            model_path = os.path.join(self.models_dir, filename)
            if not os.path.exists(model_path):
                self.logger.error(f"Model file not found: {model_path}")
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            try:
                self.models[category_name] = ONNXModelWrapper(model_path, category_name)
                self.logger.info(f"Successfully loaded {category_name} model")
            except Exception as e:
                self.logger.error(f"Failed to load {category_name} model: {e}")
                raise Exception(f"Failed to load {category_name} model: {e}")
        
        setup_end_time = time.time()
        setup_duration = setup_end_time - setup_start_time
        self.logger.info(f"Model setup completed in {setup_duration:.2f} seconds", extra={"setup_duration": setup_duration})


    def decode_request(self, request):
        """Decode incoming request"""
        map_segment = request.get("map_segment_image")
        total_area = request.get("total_area")

        if map_segment is None or total_area is None:
            self.logger.warning("Missing required fields", extra={"map_segment": map_segment is not None, "total_area": total_area is not None})
            raise HTTPException(status_code=400, detail="Missing required fields")

        try:
            decoded_bytes = base64.b64decode(map_segment)
            buffer = BytesIO(decoded_bytes)
            image = Image.open(buffer)
            image.load()
            buffer.close()
            del decoded_bytes
            return image, total_area
        except Exception as e:
            self.logger.error(f"Failed to decode image: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=400, detail=f"Failed to decode image: {str(e)}"
            )

    def _predict_single_model(self, model_name: str, input_tensor: np.ndarray, 
                             original_shape: Tuple[int, int], ratio: float, 
                             pad: Tuple[float, float], input_size: int,
                             confidence: float, use_bbox_cropping: bool) -> Tuple[str, Optional[np.ndarray]]:
        """Predict using a single model with model-specific settings"""
        try:
            model = self.models[model_name]
            outputs = model.predict(input_tensor)
            
            if not outputs:
                return model_name, None
            
            mask = postprocess_yolo_masks(
                outputs, original_shape, ratio, pad, 
                input_size=input_size,
                conf_threshold=confidence,
                use_bbox_cropping=use_bbox_cropping
            )
            return model_name, mask
            
        except Exception as e:
            self.logger.error(f"Error in {model_name} prediction: {e}", exc_info=True)
            return model_name, None

    def predict(self, inputs):
        """
        Main prediction function with concurrent processing
        """
        try:
            map_segment_image, total_area = inputs
            
            # Convert to RGBA if needed
            if map_segment_image.mode != "RGBA":
                map_segment_image = map_segment_image.convert("RGBA")
            
            map_segment_numpy = np.array(map_segment_image)
            map_segment_image.close()

            original_alpha = map_segment_numpy[:, :, 3]
            original_shape = map_segment_numpy.shape[:2]
            
            visible_area = (original_alpha > 0).astype(np.uint8) * 255

            # Convert to BGR for preprocessing
            bgr_image = cv2.cvtColor(map_segment_numpy[:, :, :3], cv2.COLOR_RGB2BGR)
            
            # Get input size from model settings 
            # assuming all models use the same input size for preprocessing,
            # use the first model's input_size as the common preprocessing size
            first_model_name = list(self.models.keys())[0] if self.models else "building"
            default_settings = MODEL_SETTINGS.get(first_model_name, {
                "confidence": 0.1,
                "input_size": 1280,
                "use_bbox_cropping": False
            })
            input_size = default_settings["input_size"]
            
            # Preprocess for YOLO using the input size from model settings
            input_tensor, ratio, pad = preprocess_image(bgr_image, input_size=input_size)
            
            # Run all models concurrently with model-specific settings
            futures = {}
            for model_name in self.models:
                # Get model-specific settings
                settings = MODEL_SETTINGS[model_name]
                
                future = self.executor.submit(
                    self._predict_single_model, 
                    model_name, input_tensor, original_shape, ratio, pad,
                    settings["input_size"], settings["confidence"], settings["use_bbox_cropping"]
                )
                futures[model_name] = future
            
            # Collect results
            masks_dict = {}
            for model_name, future in futures.items():
                try:
                    _, mask = future.result(timeout=self.timeout)  # 30 second timeout per model
                    if mask is not None:
                        # Apply alpha mask to limit segmentation to visible areas
                        masks_dict[model_name] = cv2.bitwise_and(
                            mask, mask, mask=visible_area
                            )
                    else:
                        # Create empty mask
                        masks_dict[model_name] = np.zeros(original_shape, dtype=np.uint8)
                except concurrent.futures.TimeoutError:
                    self.logger.warning(f"Timeout for model {model_name}")
                    masks_dict[model_name] = np.zeros(original_shape, dtype=np.uint8)
                except Exception as e:
                    self.logger.error(f"Error processing {model_name}: {e}", exc_info=True)
                    masks_dict[model_name] = np.zeros(original_shape, dtype=np.uint8)
            
            del input_tensor
            del bgr_image
            del map_segment_numpy
            del original_alpha
            del visible_area
            
            # Generate labeled mask using generate_labeled_mask
            labeled_masks_dict = MaskProcessor.generate_labeled_masks(masks_dict)
            
            # remove masks_dict because labeled version exists now
            del masks_dict

            coloured_masks_dict = MaskProcessor.create_coloured_masks(
                labeled_masks_dict, COLOUR_DICTIONARY
            )

            # Process results
            results = []
            for category in labeled_masks_dict:
                mask = labeled_masks_dict[category]
                area = MaskProcessor.mask_area(mask, total_area)

                mask_bgra = coloured_masks_dict[category]
                
                darker_mask = mask_bgra // 2 # dim the mask by 50% 

                # Encode mask to base64
                try:
                    success, buffer = cv2.imencode(".png", darker_mask)
                    if not success:
                        self.logger.error(f"Failed to encode {category} mask", exc_info=True)
                        raise HTTPException(status_code=500, detail=f"Failed to encode {category} mask")
                    
                    results.append({
                        "category": category,
                        "area": float(area),
                        "mask_image": base64.b64encode(buffer).decode("utf-8"),
                    })
                    
                except Exception as e:
                    self.logger.error(f"Error encoding mask for {category}: {e}", exc_info=True)
                    # Return empty mask on encoding error
                    empty_mask = np.zeros((1, 1, 4), dtype=np.uint8)
                    _, empty_buffer = cv2.imencode(".png", empty_mask)
                    
                    results.append({
                        "category": category,
                        "area": 0.0,
                        "mask_image": base64.b64encode(empty_buffer).decode("utf-8"),
                    }
                )
            # free up memory before return
            del labeled_masks_dict, coloured_masks_dict

            return results
            
        except Exception as e:
            self.logger.error(f"Error during prediction: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            # Cleanup
            self._cleanup_memory()

    def encode_response(self, response):
        """Encode response"""
        return {"result": response}

    def _cleanup_memory(self):
        """Aggressive memory cleanup"""
        self.logger.debug("Running memory cleanup...")
        try:
            gc.collect()
        except Exception:
            pass

    def cleanup(self):
        """Cleanup resources"""
        if self.executor:
            self.executor.shutdown(wait=True)
        self._cleanup_memory()


if __name__ == "__main__":
    load_dotenv()
    
    setup_logging()
    logger = logging.getLogger(__name__)
 
    models_dir = os.getenv("MODELS_DIR", "./models")
    
    server = ls.LitServer(
        ChiselAPI(models_dir=models_dir),
        accelerator="auto",
        devices="auto", 
        workers_per_device=1,
        timeout=120,  # 2 minutes timeout
    )
    
    # Add health endpoint for Docker health checks
    @server.app.get("/health")
    def health_check():
        return {"status": "healthy"}
    
    try:
        logger.info("Starting server...")
        server.run(port=3000)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received, server shutting down...")
    finally:
        # Cleanup
        logger.info("Cleaning up resources...")
        gc.collect()