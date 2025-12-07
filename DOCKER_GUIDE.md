# Docker Guide for VibeMesh

This guide explains how to use Docker to run VibeMesh for 3D human mesh inference on videos.

## 📦 Docker Images

Two Docker images are available:

1. **vibemesh-cpu**: CPU-only inference (slower but works everywhere)
2. **vibemesh-gpu**: GPU/CUDA-enabled inference (faster, requires NVIDIA GPU)

## 🚀 Quick Start

### Option 1: Using Docker Compose (Recommended)

#### CPU Inference

```bash
# Build and start CPU container
docker-compose up -d vibemesh-cpu

# Execute commands in the container
docker-compose exec vibemesh-cpu bash

# Inside the container, run VIBE inference
python demo.py --vid_file /app/input/video.mp4 --output_folder /app/output/vibe_results --no_render

# Generate mesh overlay
python overlay_mesh_on_video.py \
    --vibe_output /app/output/vibe_results/video/vibe_output.pkl \
    --video /app/input/video.mp4 \
    --output /app/output/mesh_overlay.mp4 \
    --interpolate
```

#### GPU Inference

```bash
# Build and start GPU container (requires nvidia-docker)
docker-compose up -d vibemesh-gpu

# Execute commands in the container
docker-compose exec vibemesh-gpu bash

# Inside the container, run VIBE inference (will use GPU automatically)
python demo.py --vid_file /app/input/video.mp4 --output_folder /app/output/vibe_results --no_render
```

### Option 2: Using Docker Directly

#### Build Images

**CPU Image:**
```bash
./build-docker.sh --cpu --tag latest
# or
docker build -f Dockerfile.cpu -t vibemesh-cpu:latest .
```

**GPU Image:**
```bash
./build-docker.sh --gpu --tag latest
# or
docker build -f Dockerfile.gpu -t vibemesh-gpu:latest .
```

#### Run Container

**CPU:**
```bash
docker run --rm -it \
    -v $(pwd)/input:/app/input \
    -v $(pwd)/output:/app/output \
    -v $(pwd)/data:/app/data \
    vibemesh-cpu:latest bash
```

**GPU (requires nvidia-docker):**
```bash
docker run --rm -it \
    --gpus all \
    -v $(pwd)/input:/app/input \
    -v $(pwd)/output:/app/output \
    -v $(pwd)/data:/app/data \
    vibemesh-gpu:latest bash
```

## 📁 Directory Structure

Create the following directory structure on your host machine:

```
.
├── input/           # Place your input videos here
│   └── video.mp4
├── output/          # Outputs will be saved here
│   ├── vibe_results/
│   └── mesh_overlays/
└── data/            # Model files (auto-downloaded)
    └── vibe_data/
```

## 🔧 Usage Examples

### Complete Workflow in Docker

```bash
# 1. Start the container (CPU example)
docker-compose up -d vibemesh-cpu
docker-compose exec vibemesh-cpu bash

# 2. Inside container - Run VIBE inference
python demo.py \
    --vid_file /app/input/video.mp4 \
    --output_folder /app/output/vibe_results \
    --no_render \
    --vibe_batch_size 32 \
    --tracker_batch_size 4

# 3. Generate mesh overlay
python overlay_mesh_on_video.py \
    --vibe_output /app/output/vibe_results/video/vibe_output.pkl \
    --video /app/input/video.mp4 \
    --output /app/output/mesh_overlay.mp4 \
    --interpolate \
    --interpolation_method cubic \
    --smoothing_window 5

# 4. Exit container
exit

# 5. Find outputs on host machine
ls -lh output/mesh_overlays/
```

### One-liner Execution (CPU)

```bash
docker run --rm \
    -v $(pwd)/input:/app/input \
    -v $(pwd)/output:/app/output \
    -v $(pwd)/data:/app/data \
    vibemesh-cpu:latest \
    python demo.py --vid_file /app/input/video.mp4 --output_folder /app/output/vibe_results --no_render
```

### One-liner Execution (GPU)

```bash
docker run --rm \
    --gpus all \
    -v $(pwd)/input:/app/input \
    -v $(pwd)/output:/app/output \
    -v $(pwd)/data:/app/data \
    vibemesh-gpu:latest \
    python demo.py --vid_file /app/input/video.mp4 --output_folder /app/output/vibe_results --no_render
```

## 🎯 Build Script Options

The `build-docker.sh` script provides convenient options:

```bash
# Build CPU image
./build-docker.sh --cpu

# Build GPU image
./build-docker.sh --gpu

# Build with custom tag
./build-docker.sh --cpu --tag=v1.0

# Build and push to registry
./build-docker.sh --gpu --tag=v1.0 --registry=ghcr.io/hemchande --push
```

## ⚙️ GPU Requirements

For GPU inference, you need:

1. **NVIDIA GPU** with CUDA support
2. **NVIDIA Docker Runtime** installed
   ```bash
   # Install nvidia-container-toolkit
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```

3. **Verify GPU access:**
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
   ```

## 🐛 Troubleshooting

### Issue: "nvidia-smi: command not found" in GPU container

**Solution**: This is normal if the container isn't running with `--gpus all`. Verify GPU access:
```bash
docker run --rm --gpus all vibemesh-gpu:latest nvidia-smi
```

### Issue: CUDA not available in GPU container

**Solution**: 
1. Ensure you're using `--gpus all` flag
2. Check NVIDIA Docker runtime is installed
3. Verify GPU is accessible: `nvidia-smi` on host

### Issue: Permission denied when accessing mounted volumes

**Solution**: The container runs as root by default. If you need specific permissions:
```bash
docker run --rm -it \
    --user $(id -u):$(id -g) \
    -v $(pwd):/app/data \
    vibemesh-cpu:latest bash
```

### Issue: OpenGL/rendering errors

**Solution**: The Dockerfiles set `PYOPENGL_PLATFORM=osmesa` for headless rendering. If issues persist:
```bash
docker run --rm -it \
    -e PYOPENGL_PLATFORM=osmesa \
    -e DISPLAY=:99 \
    vibemesh-cpu:latest bash
```

### Issue: Out of memory (GPU)

**Solution**: Reduce batch sizes:
```bash
python demo.py \
    --vid_file /app/input/video.mp4 \
    --output_folder /app/output/vibe_results \
    --vibe_batch_size 16 \
    --tracker_batch_size 2
```

## 📊 Performance Comparison

| Configuration | Inference Time (1 min video) | Memory Usage |
|--------------|------------------------------|--------------|
| CPU (CPU-only) | ~15-20 minutes | ~4-6 GB |
| GPU (CUDA) | ~2-3 minutes | ~6-8 GB |

*Times are approximate and depend on video resolution and hardware.*

## 🔗 Integration with Cloud Services

### Google Cloud Run (CPU)

```bash
# Build and push
docker build -f Dockerfile.cpu -t gcr.io/PROJECT_ID/vibemesh-cpu:latest .
docker push gcr.io/PROJECT_ID/vibemesh-cpu:latest

# Deploy
gcloud run deploy vibemesh-cpu \
    --image gcr.io/PROJECT_ID/vibemesh-cpu:latest \
    --platform managed \
    --memory 8Gi \
    --cpu 4
```

### AWS ECS with GPU

```bash
# Build and push to ECR
docker build -f Dockerfile.gpu -t vibemesh-gpu:latest .
docker tag vibemesh-gpu:latest ACCOUNT.dkr.ecr.REGION.amazonaws.com/vibemesh-gpu:latest
docker push ACCOUNT.dkr.ecr.REGION.amazonaws.com/vibemesh-gpu:latest
```

## 📝 Notes

- **Model Files**: SMPL model files will be downloaded automatically on first run inside the container
- **Persistence**: Mount `data/` directory to persist downloaded models between container runs
- **Outputs**: Always mount output directories to preserve results after container stops

## 🙏 Acknowledgments

Docker images are based on:
- **CPU**: `python:3.11-slim`
- **GPU**: `nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04`

---

**Last Updated**: December 2025

