# 1- Define the Python/PyTorch environment
FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime

# 2- Install system dependencies
# libgl1 and libglib2.0-0 are sometimes required by OpenCV even for the headless version in minimal environments
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 3- Install Python dependencies
WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# 4- Copy the project into the container
COPY . /app

# 5- Configure the ML runtime environment
ENV PYTHONUNBUFFERED=1
ENV PYTORCH_ENABLE_MPS_FALLBACK=1

# Default command
CMD ["/bin/bash"]
