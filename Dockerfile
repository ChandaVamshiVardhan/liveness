# -----------------------------------------------------------
# Base image: NVIDIA CUDA with Ubuntu 22.04
# -----------------------------------------------------------
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

WORKDIR /app

# Install Python and dependencies
RUN apt-get update && apt-get install -y \
    python3.10 python3-pip python3.10-dev build-essential git \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m pip install --upgrade pip

RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    opencv-python-headless \
    numpy \
    pandas \
    joblib \
    mediapipe \
    scikit-learn \
    scikit-image \
    --extra-index-url https://pypi.nvidia.com cuml-cu11==23.10.0

COPY app_ssim.py .
COPY lbp_ssim_module_b.py .
COPY lbp_gpu_model_fold_22.pkl .

EXPOSE 7500

CMD ["uvicorn", "app_ssim:app", "--host", "0.0.0.0", "--port", "7500"]
