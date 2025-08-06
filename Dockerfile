
# -----------------------------------------------------------
# ✅ RAPIDS.AI Base Image with CUDA 12.5 & Python 3.10
# -----------------------------------------------------------
FROM rapidsai/rapidsai-core:25.06-cuda12.5-py3.10

# Set working directory
WORKDIR /app

# Update and install system packages
RUN apt-get update && apt-get install -y \
    python3-pip python3-dev build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip

# Install required Python dependencies
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    opencv-python-headless \
    pandas \
    joblib \
    mediapipe \
    scikit-learn \
    scikit-image

# Copy application files
COPY app_ssim.py .
COPY lbp_ssim_module_b.py .
COPY lbp_gpu_model_fold_22.pkl .

# Expose API port
EXPOSE 7500

# Start FastAPI server
CMD ["uvicorn", "app_ssim:app", "--host", "0.0.0.0", "--port", "7500"]
