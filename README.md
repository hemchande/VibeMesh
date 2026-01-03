# VibeMesh - 3D Human Mesh Overlay on Video

A comprehensive tool for running VIBE (Video Inference for Human Body Pose and Shape Estimation) mesh inference on videos and overlaying 3D SMPL meshes on the original video frames.

Video Demo: https://youtu.be/BXYagq2uPwo

## 🎯 Overview

VibeMesh processes video files to:
1. **Track people** in the video using multi-person tracking
2. **Estimate 3D human pose and shape** using VIBE (SMPL parameters)
3. **Overlay 3D mesh** on the original video with smooth interpolation and temporal smoothing

## 📋 Prerequisites

- **Python 3.7+** (Python 3.11 recommended)
- **PyTorch** (CPU or CUDA-enabled)
- **OpenCV** for video processing
- **SMPL model files** (will be downloaded automatically)

### System Requirements

- **macOS**: Uses `osmesa` for OpenGL rendering
- **Linux**: Uses `egl` for headless rendering
- **Windows**: May require additional setup for OpenGL

## 🐳 Docker Installation (Recommended)

Using Docker is the easiest way to get started with VibeMesh, as it handles all dependencies automatically.

### Quick Start with Docker

**CPU Version:**
```bash
# Build CPU image
./build-docker.sh --cpu

# Run with docker-compose
docker-compose up -d vibemesh-cpu
docker-compose exec vibemesh-cpu bash

# Or run directly
docker run --rm -it \
    -v $(pwd)/input:/app/input \
    -v $(pwd)/output:/app/output \
    -v $(pwd)/data:/app/data \
    vibemesh-cpu:latest bash
```

**GPU Version (requires NVIDIA Docker):**
```bash
# Build GPU image
./build-docker.sh --gpu

# Run with docker-compose
docker-compose up -d vibemesh-gpu
docker-compose exec vibemesh-gpu bash

# Or run directly
docker run --rm -it \
    --gpus all \
    -v $(pwd)/input:/app/input \
    -v $(pwd)/output:/app/output \
    -v $(pwd)/data:/app/data \
    vibemesh-gpu:latest bash
```

For detailed Docker instructions, see [DOCKER_GUIDE.md](DOCKER_GUIDE.md).

## 🚀 Manual Installation

### 1. Clone the Repository

```bash
git clone https://github.com/hemchande/VibeMesh.git
cd VibeMesh
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: Some dependencies may require specific versions. If you encounter issues:

- **TensorFlow 1.15.4**: Required for certain utilities (legacy version)
- **PyTorch**: Install appropriate version for your system:
  ```bash
  # For CPU
  pip install torch torchvision
  
  # For CUDA 11.8
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```

### 4. Download SMPL Model

The SMPL model files will be downloaded automatically on first run. Alternatively, you can download manually:

```bash
# Create data directory
mkdir -p data/vibe_data

# Download SMPL model (if needed)
# The download_ckpt function in demo.py will handle this automatically
```

## 📖 Usage

### Quick Start: Run Mesh Inference on a Video

The workflow consists of **two steps**:

1. **Run VIBE inference** to extract pose and shape parameters
2. **Generate mesh overlay** video with 3D SMPL mesh rendered on the original video

#### Step 1: Run VIBE Inference

```bash
python demo.py \
    --vid_file path/to/your/video.mp4 \
    --output_folder output/vibe_results \
    --no_render \
    --vibe_batch_size 32 \
    --tracker_batch_size 4
```

**Parameters**:
- `--vid_file`: Path to input video file (`.mp4`, `.mov`, `.avi`, etc.)
- `--output_folder`: Directory to save VIBE output
- `--no_render`: Skip rendering (faster, recommended for inference)
- `--vibe_batch_size`: Batch size for VIBE model (default: 32)
- `--tracker_batch_size`: Batch size for person tracker (default: 4)
- `--tracking_method`: `'bbox'` (default) or `'pose'`
- `--detector`: Person detector type (default: `'yolo'`)

**Output**: Creates a `vibe_output.pkl` file containing:
- SMPL pose parameters (θ)
- Shape parameters (β)
- Camera parameters
- 2D/3D keypoints
- Tracked person IDs and frame ranges

#### Step 2: Generate Mesh Overlay

```bash
python overlay_mesh_on_video.py \
    --vibe_output output/vibe_results/video_name/vibe_output.pkl \
    --video path/to/your/video.mp4 \
    --output output/mesh_overlay.mp4 \
    --interpolate \
    --interpolation_method cubic \
    --smoothing_window 5
```

**Parameters**:
- `--vibe_output`: Path to `vibe_output.pkl` from Step 1
- `--video`: Path to original video file
- `--output`: Path to output video file (`.mp4`)
- `--interpolate`: Enable frame interpolation for missing poses (default: True)
- `--no_interpolate`: Disable interpolation (only show mesh on tracked frames)
- `--interpolation_method`: `'linear'`, `'quadratic'`, or `'cubic'` (default: `'cubic'`)
- `--smoothing_window`: Temporal smoothing window size (default: 5, range: 3-7)
- `--no_smoothing`: Disable temporal smoothing
- `--frame_start`: Start frame number (optional)
- `--frame_end`: End frame number (optional)
- `--person_id`: Specific person ID to visualize (optional, auto-selects if not provided)

### Complete Example Script

Create a script `run_mesh_inference.sh`:

```bash
#!/bin/bash
# Run complete mesh inference pipeline

set -e

VIDEO_PATH="path/to/your/video.mp4"
OUTPUT_DIR="output"
VIBE_OUTPUT_DIR="$OUTPUT_DIR/vibe_results"
MESH_OUTPUT_DIR="$OUTPUT_DIR/mesh_overlays"

# Extract video name (without extension)
VIDEO_NAME=$(basename "$VIDEO_PATH" | sed 's/\.[^.]*$//')
VIBE_OUTPUT_FILE="$VIBE_OUTPUT_DIR/$VIDEO_NAME/vibe_output.pkl"
MESH_OUTPUT_FILE="$MESH_OUTPUT_DIR/${VIDEO_NAME}_mesh_overlay.mp4"

echo "🎬 Running VIBE Mesh Inference"
echo "==============================="
echo "Video: $VIDEO_PATH"
echo ""

# Step 1: Run VIBE if output doesn't exist
if [ ! -f "$VIBE_OUTPUT_FILE" ]; then
    echo "📹 Step 1: Running VIBE on video..."
    mkdir -p "$VIBE_OUTPUT_DIR"
    
    python demo.py \
        --vid_file "$VIDEO_PATH" \
        --output_folder "$VIBE_OUTPUT_DIR" \
        --no_render \
        --vibe_batch_size 32 \
        --tracker_batch_size 4
    
    if [ ! -f "$VIBE_OUTPUT_FILE" ]; then
        echo "❌ VIBE output not found. Check the output directory structure."
        exit 1
    fi
    
    echo "✅ VIBE processing complete!"
else
    echo "✅ VIBE output already exists: $VIBE_OUTPUT_FILE"
fi

echo ""
echo "📊 Step 2: Generating mesh overlay..."

mkdir -p "$MESH_OUTPUT_DIR"

python overlay_mesh_on_video.py \
    --vibe_output "$VIBE_OUTPUT_FILE" \
    --video "$VIDEO_PATH" \
    --output "$MESH_OUTPUT_FILE" \
    --interpolate \
    --interpolation_method cubic \
    --smoothing_window 5

if [ -f "$MESH_OUTPUT_FILE" ]; then
    echo ""
    echo "✅ Mesh overlay complete!"
    echo "   Output: $MESH_OUTPUT_FILE"
    ls -lh "$MESH_OUTPUT_FILE"
else
    echo "❌ Mesh overlay failed - output file not found"
    exit 1
fi
```

Make it executable and run:

```bash
chmod +x run_mesh_inference.sh
./run_mesh_inference.sh
```

## 🎨 Advanced Options

### Custom Frame Range

Process only a specific range of frames:

```bash
python overlay_mesh_on_video.py \
    --vibe_output output/vibe_output.pkl \
    --video input.mp4 \
    --output output.mp4 \
    --frame_start 100 \
    --frame_end 500 \
    --interpolate
```

### Multiple People

If multiple people are detected, specify which person to overlay:

```bash
python overlay_mesh_on_video.py \
    --vibe_output output/vibe_output.pkl \
    --video input.mp4 \
    --output output.mp4 \
    --person_id 0 \
    --interpolate
```

### Reduce Jitter (Faster Motion)

Increase smoothing window for smoother results:

```bash
python overlay_mesh_on_video.py \
    --vibe_output output/vibe_output.pkl \
    --video input.mp4 \
    --output output.mp4 \
    --smoothing_window 7 \
    --interpolation_method cubic
```

### Faster Processing (Less Smoothing)

```bash
python overlay_mesh_on_video.py \
    --vibe_output output/vibe_output.pkl \
    --video input.mp4 \
    --output output.mp4 \
    --smoothing_window 3 \
    --interpolation_method linear
```

## 📁 Output Structure

After running the complete pipeline:

```
output/
├── vibe_results/
│   └── video_name/
│       ├── vibe_output.pkl          # VIBE inference results
│       ├── images/                   # Extracted frames (if saved)
│       └── ...
└── mesh_overlays/
    └── video_name_mesh_overlay.mp4   # Final output video
```

## 🔧 Troubleshooting

### Issue: "No module named 'HRNET'" or "No module named 'SimpleHRNet'"

**Solution**: HRNet validation is optional. The mesh overlay will work without it. If you want HRNet validation, install separately:

```bash
# HRNet is optional and not included in requirements.txt
# The overlay will work fine without it
```

### Issue: OpenGL/rendering errors on macOS

**Solution**: The code automatically uses `osmesa` for macOS. If issues persist:

```bash
export PYOPENGL_PLATFORM=osmesa
python overlay_mesh_on_video.py ...
```

### Issue: CUDA out of memory

**Solution**: Reduce batch sizes:

```bash
python demo.py \
    --vid_file video.mp4 \
    --output_folder output \
    --vibe_batch_size 16 \
    --tracker_batch_size 2
```

### Issue: Missing frames in overlay

**Solution**: Ensure interpolation is enabled:

```bash
python overlay_mesh_on_video.py \
    --vibe_output output.pkl \
    --video input.mp4 \
    --output output.mp4 \
    --interpolate \
    --interpolation_method cubic
```

### Issue: Jittery mesh overlay

**Solution**: Increase smoothing window:

```bash
python overlay_mesh_on_video.py \
    ... \
    --smoothing_window 7 \
    --interpolation_method cubic
```

## 📊 Performance Tips

1. **Batch Size**: Larger batch sizes = faster processing but more memory
   - GPU: `--vibe_batch_size 32` (default)
   - CPU: `--vibe_batch_size 16` or lower

2. **Interpolation**: Cubic interpolation is slower but more accurate for fast motions

3. **Smoothing**: Higher smoothing windows reduce jitter but may blur fast motions
   - Fast motion (gymnastics): `--smoothing_window 5`
   - Slow motion: `--smoothing_window 3`

4. **Skip Rendering**: Always use `--no_render` in `demo.py` if you're only generating mesh overlays

## 📝 File Format

### VIBE Output (`vibe_output.pkl`)

A dictionary containing:
```python
{
    person_id: {
        'frame_ids': np.array([0, 1, 2, ...]),  # Frame numbers
        'pose': np.array([...]),  # SMPL pose parameters (θ)
        'betas': np.array([...]), # SMPL shape parameters (β)
        'cam': np.array([...]),   # Camera parameters
        'verts': np.array([...]), # 3D mesh vertices
        'kp_2d': np.array([...]), # 2D keypoints
        'kp_3d': np.array([...]), # 3D keypoints
        ...
    }
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is based on [VIBE](https://github.com/mkocabas/VIBE) by [mkocabas](https://github.com/mkocabas).

**Original VIBE License**:
- Copyright©2019 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG)
- See [LICENSE](LICENSE) file for details

## 🙏 Acknowledgments

- **VIBE**: Video Inference for Human Body Pose and Shape Estimation ([paper](https://arxiv.org/abs/1912.05656))
- **SMPL**: Skinned Multi-Person Linear Model
- **Multi-Person Tracker**: For person detection and tracking

## 📧 Support

For issues, questions, or contributions, please open an issue on [GitHub](https://github.com/hemchande/VibeMesh/issues).

---

**Last Updated**: December 2025

