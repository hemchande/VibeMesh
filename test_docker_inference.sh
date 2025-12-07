#!/bin/bash

# Test script for Docker inference
set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}🧪 Testing VibeMesh Docker CPU Inference${NC}"
echo "================================================"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}❌ Docker is not installed or not in PATH${NC}"
    echo "Please install Docker: https://docs.docker.com/get-docker/"
    exit 1
fi

# Check if Docker daemon is running
if ! docker info &> /dev/null; then
    echo -e "${RED}❌ Docker daemon is not running${NC}"
    echo "Please start Docker Desktop or Docker daemon"
    exit 1
fi

echo -e "${GREEN}✅ Docker is available${NC}"
echo ""

# Configuration
VIDEO_PATH="${1:-../Practice1/BB_Back_Handspring_1.mov}"
VIDEO_NAME=$(basename "$VIDEO_PATH" | sed 's/\.[^.]*$//')
OUTPUT_DIR="./docker_test_output"
INPUT_DIR="./docker_test_input"
DATA_DIR="./docker_test_data"

# Create directories
mkdir -p "$INPUT_DIR" "$OUTPUT_DIR/vibe_results" "$OUTPUT_DIR/mesh_overlays" "$DATA_DIR"

echo -e "${YELLOW}📁 Setup:${NC}"
echo "  Input video: $VIDEO_PATH"
echo "  Output directory: $OUTPUT_DIR"
echo ""

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo -e "${RED}❌ Video not found: $VIDEO_PATH${NC}"
    echo "Usage: $0 <path_to_video>"
    exit 1
fi

# Copy video to input directory
echo -e "${YELLOW}📋 Copying video to input directory...${NC}"
cp "$VIDEO_PATH" "$INPUT_DIR/"
echo -e "${GREEN}✅ Video copied${NC}"
echo ""

# Build Docker image if it doesn't exist
if ! docker images | grep -q "vibemesh-cpu.*latest"; then
    echo -e "${YELLOW}📦 Building Docker image (this may take 5-10 minutes)...${NC}"
    ./build-docker.sh --cpu
    echo ""
else
    echo -e "${GREEN}✅ Docker image already exists${NC}"
    echo ""
fi

# Step 1: Run VIBE inference
echo -e "${BLUE}📹 Step 1: Running VIBE inference...${NC}"
echo "This may take several minutes (CPU inference is slower)..."
echo ""

docker run --rm \
    -v "$(pwd)/$INPUT_DIR:/app/input:ro" \
    -v "$(pwd)/$OUTPUT_DIR:/app/output" \
    -v "$(pwd)/$DATA_DIR:/app/data" \
    vibemesh-cpu:latest \
    python demo.py \
        --vid_file "/app/input/$(basename "$VIDEO_PATH")" \
        --output_folder "/app/output/vibe_results" \
        --no_render \
        --vibe_batch_size 16 \
        --tracker_batch_size 2

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ VIBE inference completed${NC}"
else
    echo -e "${RED}❌ VIBE inference failed${NC}"
    exit 1
fi

echo ""

# Find the vibe_output.pkl file
VIBE_OUTPUT=$(find "$OUTPUT_DIR/vibe_results" -name "vibe_output.pkl" | head -1)

if [ -z "$VIBE_OUTPUT" ]; then
    echo -e "${RED}❌ VIBE output file not found${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Found VIBE output: $VIBE_OUTPUT${NC}"
echo ""

# Step 2: Generate mesh overlay
echo -e "${BLUE}📊 Step 2: Generating mesh overlay...${NC}"
echo "This may take a few minutes..."
echo ""

docker run --rm \
    -v "$(pwd)/$INPUT_DIR:/app/input:ro" \
    -v "$(pwd)/$OUTPUT_DIR:/app/output" \
    -v "$(pwd)/$DATA_DIR:/app/data" \
    vibemesh-cpu:latest \
    python overlay_mesh_on_video.py \
        --vibe_output "/app/output/vibe_results/$VIDEO_NAME/$(basename "$VIDEO_PATH")/vibe_output.pkl" \
        --video "/app/input/$(basename "$VIDEO_PATH")" \
        --output "/app/output/mesh_overlays/${VIDEO_NAME}_mesh_overlay.mp4" \
        --interpolate \
        --interpolation_method cubic \
        --smoothing_window 5

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Mesh overlay generation completed${NC}"
else
    echo -e "${YELLOW}⚠️ Mesh overlay generation had issues (check paths)${NC}"
    # Try alternative path structure
    VIBE_OUTPUT_REL="/app/output/vibe_results/$(find "$OUTPUT_DIR/vibe_results" -name "vibe_output.pkl" | head -1 | sed "s|$OUTPUT_DIR/vibe_results||")"
    echo "Trying alternative path: $VIBE_OUTPUT_REL"
fi

echo ""

# Check for output
MESH_OUTPUT="$OUTPUT_DIR/mesh_overlays/${VIDEO_NAME}_mesh_overlay.mp4"
if [ -f "$MESH_OUTPUT" ]; then
    echo -e "${GREEN}✅ Test completed successfully!${NC}"
    echo ""
    echo -e "${BLUE}📊 Results:${NC}"
    echo "  VIBE output: $VIBE_OUTPUT"
    echo "  Mesh overlay: $MESH_OUTPUT"
    echo "  File size: $(ls -lh "$MESH_OUTPUT" | awk '{print $5}')"
    echo ""
else
    echo -e "${YELLOW}⚠️ Output file not found at expected location${NC}"
    echo "Checking for any output files..."
    find "$OUTPUT_DIR" -name "*.mp4" -o -name "*.pkl" | head -5
fi

echo ""
echo -e "${BLUE}🎉 Docker inference test complete!${NC}"

