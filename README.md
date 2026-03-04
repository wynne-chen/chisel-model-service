# Chisel JPE Model Service

## Overview

This service provides semantic segmentation capabilities using four optimised ONNX models running in parallel. At present it makes use of four YOLOv11 segmentation models, but future updates may involve changing the model architecture. These will require adaptations to the pre-processing and post-processing functions in server.py. 

## Architecture

- **4 single-class ONNX models** (building, vegetation, water, road) run in parallel via a thread pool. Each model has its own `ONNXModelWrapper` (thread-safe session).
- **Request**: `map_segment_image` (base64), `total_area`.
- **Flow**: Decode image → preprocess (BGR, resize/pad per `config.MODEL_SETTINGS`) → concurrent inference (ThreadPoolExecutor) → YOLO postprocess per model → `MaskProcessor` (labeled masks, overlap resolution, coloured masks, area) → JSON response with one result per category.
- **Stack**: LitServe, ONNX Runtime (CPU/CUDA), OpenCV, Pillow, NumPy. Python 3.12. Container: UBI9 Minimal.

## Prerequisites

- **Python**: 3.12
- **Poetry**: For dependency management
- **Model Files**: 4 ONNX model files (`.onnx` format)
- **Docker**: Optional, for containerised deployment

## Installation

### Local Development

1. **Clone the repository** 

2. **Install dependencies using Poetry:**
   ```bash
   cd chisel-jpe-model
   poetry install
   ```

3. **Generate poetry.lock**:
   ```bash
   poetry lock
   ```

4. **Prepare model files:**
   - Place your 4 ONNX model files in a directory
   - Default location: `./models/`
   - Required files:
     - `building.onnx`
     - `vegetation.onnx`
     - `water.onnx`
     - `road.onnx`

5. **Configure environment:**
   ```bash
   cp .env.example .env  
   # Edit .env and set MODELS_DIR
   ```

6. **Run the service:**
   ```bash
   poetry run python server.py
   ```

The service will start on `http://localhost:3000`

### Docker Deployment

1. **Build the Docker image:**
   ```bash
   docker build -t chisel-jpe-model .
   ```

2. **Run with volume mount for models:**
   ```bash
   docker run -d -p 3000:3000 \
     -v /path/to/models:/opt/app-root/models \
     chisel-jpe-model
   ```

3. **Or override model directory via environment variable:**
   ```bash
   docker run -d -p 3000:3000 \
     -e MODELS_DIR=/custom/path \
     -v /path/to/models:/custom/path \
     chisel-jpe-model
   ```

4. **Or use .env file:**
   ```bash
   docker run -d -p 3000:3000 \
     --env-file .env \
     -v /path/to/models:/opt/app-root/models \
     chisel-jpe-model
   ```

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Model directory path (required)
MODELS_DIR=/path/to/models
```

**MODELS_DIR Options:**
- **Local development**: Absolute path to models directory
  ```env
  MODELS_DIR=/path/to/models
  ```
- **Docker**: Path inside container (use volume mount)
  ```env
  MODELS_DIR=/opt/app-root/models
  ```

### Model Files

The service expects 4 ONNX model files in the `MODELS_DIR`:

```
models/
├── building.onnx
├── vegetation.onnx
├── water.onnx
└── road.onnx
```

Each model should:
- Accept input: `[1, 3, 640, 640]` (batch, channels, height, width)
- Output: Segmentation mask probabilities
- Be optimised for ONNX Runtime

## Usage

### API Endpoints

#### Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy"
}
```

#### Segmentation Prediction
```bash
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "map_segment_image": "base64_encoded_image_string",
  "total_area": 100.5
}
```

**Response:**
```json
{
  "result": [
    {
      "category": "building",
      "area": 50.2,
      "mask_image": "base64_encoded_mask_image"
    },
    {
      "category": "vegetation",
      "area": 30.1,
      "mask_image": "base64_encoded_mask_image"
    },
    {
      "category": "water",
      "area": 15.3,
      "mask_image": "base64_encoded_mask_image"
    },
    {
      "category": "road",
      "area": 4.9,
      "mask_image": "base64_encoded_mask_image"
    }
  ]
}
```

### Example Usage

**Using curl:**
```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "map_segment_image": "iVBORw0KGgoAAAANSUhEUgAA...",
    "total_area": 100.0
  }'
```

**Using Python:**
```python
import requests
import base64

# Read and encode image
with open("image.png", "rb") as f:
    image_base64 = base64.b64encode(f.read()).decode("utf-8")

# Make request
response = requests.post(
    "http://localhost:3000/predict",
    json={
        "map_segment_image": image_base64,
        "total_area": 100.0
    }
)

result = response.json()
for mask_result in result["result"]:
    print(f"{mask_result['category']}: {mask_result['area']} sq units")
```

## Performance

### Benchmarks (CPU)

| Metric | Value |
|--------|-------|
| **Inference Time** | 50-100ms (all 4 models) |
| **Memory Usage** | 800MB-1.2GB |
| **Throughput** | 10-20 requests/second |
| **Startup Time** | 5-10 seconds |

### Benchmarks (GPU)

| Metric | Value |
|--------|-------|
| **Inference Time** | 20-50ms (all 4 models) |
| **Memory Usage** | 1-1.5GB |
| **Throughput** | 20-50 requests/second |

### Performance Optimisations

- **Concurrent Execution**: All 4 models run in parallel using ThreadPoolExecutor
- **ONNX Runtime Optimisations**: Graph optimisation, memory patterns enabled
- **Thread-Safe Design**: Each model has its own lock for safe concurrent access
- **Memory Management**: Aggressive cleanup after each request

## Development

### Project Structure

```
chisel-jpe-model/
├── server.py              # LitServe app: ChiselAPI, ONNXModelWrapper, /health, /predict
├── config.py              # MODEL_SETTINGS, CATEGORY_TO_ID, COLOUR_DICTIONARY, THREAD_POOL_SIZE, MODEL_TIMEOUT
├── libs/
│   ├── preprocess.py      # preprocess_image() — resize, pad, normalize for YOLO
│   ├── postprocess.py     # postprocess_yolo_masks() — mask extraction, resizing
│   └── mask_processor.py  # MaskProcessor: mask_area, generate_labeled_masks, create_coloured_masks
├── logging_config.py      # Logging setup
├── logging.json           # Logging config
├── client.py              # Example client
├── pyproject.toml         # Poetry dependencies
├── Dockerfile             # UBI9 minimal container
├── .env / .env.example    # MODELS_DIR
├── build-scripts/         # Docker build scripts
└── README.md
```

### Code Structure

- **`ChiselAPI`** (LitServe): `setup()` loads 4 ONNX models and thread pool; `decode_request()` / `predict()` / `encode_response()` handle the request pipeline. `predict()` runs all models concurrently with per-model settings from `config.MODEL_SETTINGS`, then uses `MaskProcessor` for labeled/coloured masks and areas.
- **`ONNXModelWrapper`**: Thread-safe ONNX session (CPU or CUDA); single lock per model.
- **`config.py`**: `MODEL_SETTINGS` (confidence, input_size, use_bbox_cropping per category), `COLOUR_DICTIONARY`, `THREAD_POOL_SIZE`, `MODEL_TIMEOUT`.

### Running Tests

```bash
# Install dev dependencies
poetry install --with dev

# Run tests (if available)
poetry run pytest
```

### Code Style

Follow Python naming conventions:
- `module_name`, `function_name`, `var_name` (snake_case)
- `ClassName` (PascalCase)
- `GLOBAL_CONSTANT` (UPPER_SNAKE_CASE)

## Troubleshooting

### Model Files Not Found

**Error:** `FileNotFoundError: Model file not found: ./models/building.onnx`

**Solutions:**
1. Verify `MODELS_DIR` in `.env` points to correct directory
2. Check that all 4 model files exist:
   ```bash
   ls -la $MODELS_DIR/*.onnx
   ```
3. For Docker: Ensure volume mount is correct:
   ```bash
   docker run -v /host/models:/opt/app-root/models ...
   ```

### Port Already in Use

**Error:** Port 3000 is already in use

**Solutions:**
1. Stop the existing service:
   ```bash
   # Find process
   lsof -i :3000
   # Kill process
   kill <PID>
   ```
2. Or change port in `server.py`:
   ```python
   server.run(port=3001)  # Change to different port
   ```

### Memory Issues

**Error:** Out of memory errors

**Solutions:**
1. Reduce number of concurrent requests
2. Adjust ONNX Runtime threading:
   ```python
   sess_options.intra_op_num_threads = 1  # Reduce from 2
   ```
3. Increase container memory limits (Docker)

### Slow Inference

**Solutions:**
1. **Use GPU** (if available):
   - Install `onnxruntime-gpu` instead of `onnxruntime`
   - Ensure CUDA is available in base image
2. **Optimise models**: Use ONNX optimisers before deployment
3. **Reduce input size**: If models support smaller inputs

### Health Check Failing

**Error:** Docker health check fails

**Solutions:**
1. Verify service is running:
   ```bash
   curl http://localhost:3000/health
   ```
2. Check container logs:
   ```bash
   docker logs <container-id>
   ```
3. Ensure service has fully started (60s start period)

## Production Deployment

### Docker Build for Production

1. **Use specific base image hash** (for security scanning):
   ```dockerfile
   FROM registry.access.redhat.com/ubi9-minimal@sha256:<SHA256_HASH> AS base
   ```

2. **Build with security scanning:**
   ```bash
   docker build -t chisel-jpe-model .
   trivy image chisel-jpe-model
   ```

3. **Deploy with proper resource limits:**
   ```bash
   docker run -d \
     --name chisel-jpe-model \
     --memory="2g" \
     --cpus="2" \
     -p 3000:3000 \
     -v /path/to/models:/opt/app-root/models \
     chisel-jpe-model
   ```

## Authors

- wynne <chen.wynne@gmail.com>

## Support

For issues and questions:
1. Check this README and related documentation
2. Review troubleshooting section
3. Check service logs: `docker logs <container-id>` or service output

## Version History

- **v0.1.0** - Initial release with 4 ONNX models
  - Concurrent model execution
  - Health check endpoint
  - Production-ready optimisations
  - Memory cleanup

