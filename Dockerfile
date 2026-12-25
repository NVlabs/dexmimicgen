# DexMimicGen (ICRA 2025): replay of the released demonstrations in the released
# simulation environments. CPU only, no display needed.
#
#   docker build -t dexmimicgen:demo .
#   mkdir -p data results && chmod 777 data results
#   # once: the demos without their images, by HTTP ranges (add "--n 100" for the full test)
#   docker run --rm -v "$PWD/data:/data" dexmimicgen:demo python docker/fetch_data.py /data
#   docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/results:/results" dexmimicgen:demo
#   # full test: 100 demos for each task
#   docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/results:/results" dexmimicgen:demo \
#       python docker/run_demo.py /data --n 100
#
# No data are included. Their licence is CC BY-NC-SA 4.0 according to their Hugging Face
# page (CC BY 4.0 according to the README); the code is under the NVIDIA licence.
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        git gcc libc6-dev linux-libc-dev libosmesa6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The datasets were recorded with robosuite 1.5.1 (env_version in their metadata), and
# MuJoCo 3.2.3 to 3.2.7 replay them exactly. numpy, numba, h5py, imageio and setuptools as
# in requirements.txt.
ARG MUJOCO_VERSION=3.2.6
RUN pip install --no-cache-dir setuptools==69.5.1 numpy==1.23.3 numba==0.56.4 h5py==3.12.1 \
        scipy==1.10.1 mujoco==${MUJOCO_VERSION} mink==0.0.5 "qpsolvers[quadprog]==4.4.0" \
        opencv-python-headless==4.10.0.84 Pillow==11.1.0 imageio==2.36.1 imageio-ffmpeg==0.6.0 \
        termcolor==2.5.0 huggingface_hub==0.29.1 requests==2.32.3 pynput==1.7.7

# From source, as in the README (the wheel on PyPI has no robosuite.examples, which holds
# the whole-body IK controller of the GR-1 humanoid).
RUN git clone --depth 1 -b v1.5.1 https://github.com/ARISE-Initiative/robosuite /opt/robosuite \
    && pip install --no-cache-dir --no-deps -e /opt/robosuite

WORKDIR /opt/dexmimicgen
COPY . .
# Two environments write a temporary XML next to their assets, so these stay writable.
RUN pip install --no-cache-dir --no-deps -e . \
    && find dexmimicgen/models/assets/objects -type d -exec chmod a+rwx {} + \
    && useradd --create-home demo && mkdir -p /data /results && chown demo /data /results

# The same numerical kernels on every computer. On CPUs with AVX-512, numpy and OpenBLAS
# would choose others, with other rounding, and the replay would no longer be exact.
ENV OPENBLAS_CORETYPE=Haswell \
    NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=/home/demo/.numba OUTPUT_DIR=/results
USER demo
CMD ["python", "docker/run_demo.py", "/data"]
