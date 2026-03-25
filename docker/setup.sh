#!/bin/bash
# Docker 배포를 위한 모델 파일 설정 스크립트

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "==================================="
echo "Liveness Detection Docker Setup"
echo "==================================="

# models 디렉토리 생성
mkdir -p "$SCRIPT_DIR/models"

# ONNX 모델 복사
if [ -f "$PROJECT_DIR/model_stage3.onnx" ]; then
    echo "Copying ONNX model..."
    cp "$PROJECT_DIR/model_stage3.onnx" "$SCRIPT_DIR/models/"
    echo "  ✓ model_stage3.onnx"
else
    echo "  ✗ model_stage3.onnx not found!"
    echo "    Run: python export_onnx_dft.py first"
    exit 1
fi

# MediaPipe 모델 복사
if [ -f "$PROJECT_DIR/models/face_landmarker.task" ]; then
    echo "Copying MediaPipe model..."
    cp "$PROJECT_DIR/models/face_landmarker.task" "$SCRIPT_DIR/models/"
    echo "  ✓ face_landmarker.task"
else
    echo "  ✗ face_landmarker.task not found!"
    echo "    Download from: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

    # 자동 다운로드 시도
    echo "    Attempting automatic download..."
    curl -L -o "$SCRIPT_DIR/models/face_landmarker.task" \
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

    if [ -f "$SCRIPT_DIR/models/face_landmarker.task" ]; then
        echo "  ✓ face_landmarker.task (downloaded)"
    else
        echo "  ✗ Download failed"
        exit 1
    fi
fi

echo ""
echo "==================================="
echo "Setup complete!"
echo "==================================="
echo ""
echo "Models directory:"
ls -lh "$SCRIPT_DIR/models/"
echo ""
echo "Next steps:"
echo "  1. cd $SCRIPT_DIR"
echo "  2. docker-compose build"
echo "  3. docker-compose up -d"
echo "  4. curl http://localhost:8000/health"
