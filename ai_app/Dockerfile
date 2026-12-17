# CCTV clip recorder (DeepStream 7.0 + pyds).
# Base image = deepstream-samples/dockers/ds70_dev.Dockerfile (DS 7.0 + pyds 1.1.11),
# pushed as quaden/cctv:ds70_img. Override with --build-arg BASE_IMAGE=... if needed.
ARG BASE_IMAGE=quaden/cctv:ds70_img
FROM ${BASE_IMAGE}

RUN python3 -m pip install --no-cache-dir pyyaml

WORKDIR /app
COPY parsers/ parsers/
RUN for d in parsers/*/; do make -C "$d" CUDA_VER=12.2 || exit 1; done

COPY configs/ configs/
COPY app/ app/
# models/ is expected to be mounted (ONNX + generated TensorRT engine are large
# and the engine is GPU-specific), see Readme.md.

ENTRYPOINT ["python3", "-m", "app.main"]
CMD ["-c", "configs/app_config.yml"]
