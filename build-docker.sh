#!/bin/bash

# Build script for VibeMesh Docker images
set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
GPU_BUILD=false
PUSH_IMAGE=false
IMAGE_TAG="latest"
REGISTRY=""
IMAGE_NAME="vibemesh"

# Parse arguments
for arg in "$@"; do
  case $arg in
    --gpu)
      GPU_BUILD=true
      shift
      ;;
    --cpu)
      GPU_BUILD=false
      shift
      ;;
    --push)
      PUSH_IMAGE=true
      shift
      ;;
    --tag=*)
      IMAGE_TAG="${arg#*=}"
      shift
      ;;
    --registry=*)
      REGISTRY="${arg#*=}"
      shift
      ;;
    *)
      # Unknown option
      shift
      ;;
  esac
done

# Determine Dockerfile and image name
if $GPU_BUILD; then
  DOCKERFILE="Dockerfile.gpu"
  IMAGE_NAME_FULL="vibemesh-gpu"
  echo -e "${BLUE}🔨 Building GPU-enabled Docker image...${NC}"
else
  DOCKERFILE="Dockerfile.cpu"
  IMAGE_NAME_FULL="vibemesh-cpu"
  echo -e "${BLUE}🔨 Building CPU-only Docker image...${NC}"
fi

FULL_IMAGE_NAME="$IMAGE_NAME_FULL:$IMAGE_TAG"
if [ -n "$REGISTRY" ]; then
  FULL_IMAGE_NAME="$REGISTRY/$FULL_IMAGE_NAME"
fi

# Build the Docker image
echo -e "${YELLOW}Building image: $FULL_IMAGE_NAME from $DOCKERFILE${NC}"
docker build -f "$DOCKERFILE" -t "$FULL_IMAGE_NAME" .

if [ $? -eq 0 ]; then
  echo -e "${GREEN}✅ Docker image built successfully: $FULL_IMAGE_NAME${NC}"
else
  echo -e "${RED}❌ Docker build failed${NC}"
  exit 1
fi

# Push the image if requested
if $PUSH_IMAGE; then
  if [ -z "$REGISTRY" ]; then
    echo -e "${RED}❌ Error: --push requires --registry to be specified.${NC}"
    exit 1
  fi
  echo -e "${YELLOW}🚀 Pushing image to registry: $FULL_IMAGE_NAME${NC}"
  docker push "$FULL_IMAGE_NAME"
  echo -e "${GREEN}✅ Docker image pushed: $FULL_IMAGE_NAME${NC}"
fi

echo -e "${BLUE}🎉 Build process complete!${NC}"
echo -e "${YELLOW}Usage:${NC}"
echo -e "  CPU:  docker run --rm -v \$(pwd):/app/data $FULL_IMAGE_NAME"
echo -e "  GPU:  docker run --rm --gpus all -v \$(pwd):/app/data $FULL_IMAGE_NAME"

