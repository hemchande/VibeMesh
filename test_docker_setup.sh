#!/bin/bash
# Quick validation script for Docker setup

echo "🧪 Validating Docker Setup for VibeMesh"
echo "========================================"
echo ""

# Check Docker
if command -v docker &> /dev/null; then
    echo "✅ Docker is installed"
    docker --version
    echo ""
    
    if docker info &> /dev/null; then
        echo "✅ Docker daemon is running"
        echo ""
        
        # Check if image exists
        if docker images | grep -q "vibemesh-cpu"; then
            echo "✅ vibemesh-cpu image exists"
            docker images | grep vibemesh-cpu
        else
            echo "ℹ️  vibemesh-cpu image not built yet"
            echo "   Run: ./build-docker.sh --cpu"
        fi
    else
        echo "❌ Docker daemon is not running"
        echo "   Please start Docker Desktop"
    fi
else
    echo "❌ Docker is not installed"
    echo "   Install from: https://docs.docker.com/get-docker/"
fi

echo ""
echo "📋 Test files:"
echo "  - Dockerfile.cpu: $([ -f Dockerfile.cpu ] && echo '✅' || echo '❌')"
echo "  - Dockerfile.gpu: $([ -f Dockerfile.gpu ] && echo '✅' || echo '❌')"
echo "  - docker-compose.yml: $([ -f docker-compose.yml ] && echo '✅' || echo '❌')"
echo "  - build-docker.sh: $([ -f build-docker.sh ] && echo '✅' || echo '❌')"
echo "  - test_docker_inference.sh: $([ -f test_docker_inference.sh ] && echo '✅' || echo '❌')"
