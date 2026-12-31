# Build from repo root: docker build -f nas-icon-mcp/Dockerfile .
# Bookworm base: trixie removed intel-opencl-icd entirely.
# Bookworm main ships intel-opencl-icd 22.43 (Gen9.5 + Gen12 era NEO).
# On N100 (Gen12) verify clinfo/OpenVINO GPU; upgrade NEO from Intel
# releases if the distro runtime is too old for the specific iGPU.
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
      intel-opencl-icd ocl-icd-libopencl1 clinfo libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY nas-icon-mcp/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY src/backend/openvino/ov_flux3_image_klein_pipeline.py /app/src/backend/openvino/ov_flux3_image_klein_pipeline.py
RUN touch /app/src/__init__.py /app/src/backend/__init__.py /app/src/backend/openvino/__init__.py
COPY nas-icon-mcp/server.py nas-icon-mcp/entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh && chmod -R a+rX /app && chown -R 1000:1000 /app
ENV DEVICE=GPU MODEL_ID=rupeshs/flux3-image-klein-int4-ov STEPS=2 SIZE=512 \
    HF_HOME=/data/hf RESULTS_DIR=/data/results FASTSD_SRC=/app/src \
    PUBLIC_BASE_URL=http://127.0.0.1:8010 PYTHONUNBUFFERED=1
EXPOSE 8010
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "/app/server.py"]
