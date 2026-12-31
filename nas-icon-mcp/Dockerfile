FROM python:3.11-slim-trixie
# Intel OpenCL (NEO) for UHD Graphics 600 iGPU + OpenVINO GPU plugin runtime deps.
# NOTE: Gemini Lake is maintenance-only in current NEO; if GPU compile fails,
# health endpoint reports it and ALLOW_CPU_FALLBACK keeps the experiment honest.
RUN apt-get update && apt-get install -y --no-install-recommends \
      intel-opencl-icd ocl-icd-libopencl1 clinfo libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY nas-icon-mcp/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY src/backend/openvino/ov_flux3_image_klein_pipeline.py /app/src/backend/openvino/ov_flux3_image_klein_pipeline.py
RUN touch /app/src/__init__.py /app/src/backend/__init__.py /app/src/backend/openvino/__init__.py
COPY nas-icon-mcp/server.py nas-icon-mcp/entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh
ENV DEVICE=GPU MODEL_ID=rupeshs/flux3-image-klein-int4-ov STEPS=2 SIZE=512 \
    HF_HOME=/data/hf RESULTS_DIR=/data/results FASTSD_SRC=/app/src \
    PUBLIC_BASE_URL=http://10.156.1.228:8010 PYTHONUNBUFFERED=1
EXPOSE 8010
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "/app/server.py"]
