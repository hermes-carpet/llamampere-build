# syntax=docker/dockerfile:1
#
# Slimmed llamAmpere (Ampere-optimized llama.cpp fork) — Linux x86_64, sm_86 only.
#
# Multi-stage:
#   build   -> nvidia/cuda devel (nvcc + headers) compiles llama-server /
#              llama-bench with sm_86 SASS only, then strips debug symbols.
#   runtime -> minimal ubuntu:24.04 carrying ONLY what the binaries link:
#              libcudart / libcublas / libcublasLt + the built libs. Replaces
#              the nvidia/cuda "runtime" base, which also ships cuFFT / cuRAND /
#              cuSPARSE / cuSOLVER / NPP / NCCL / cuda-compat (~1.8 GB) that
#              llama.cpp never loads.
#
# The GPU driver (libcuda.so.1) is NOT bundled — nvidia-container-toolkit
# injects the host driver at runtime. Run with:  docker run --gpus all <image>
# Host needs: NVIDIA driver >= 580.65 (CUDA 13.x; CUDA 13.5 = R620 branch) + nvidia-container-toolkit.

ARG CUDA_VERSION=13.5.1

# ===== Stage 1: build =====
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
# Shallow-clone the Ampere fork (.gitmodules is empty — no submodules).
ARG LLAMAMPERE_REF=main
RUN git clone --depth 1 --branch "${LLAMAMPERE_REF}" \
        https://github.com/JakeATX/llamAmpere.git .

# Same CMake flags as the proven binary build; sm_86 SASS only.
RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_RPATH='$ORIGIN:$ORIGIN/lib' \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_NCCL=OFF \
        -DGGML_NATIVE=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=86-real \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build -j 4 --target llama-server llama-bench

# Strip debug symbols (libggml-cuda.so is ~224 MB unstripped).
RUN find build/bin -name 'lib*.so*' -type f -exec strip --strip-unneeded {} + 2>/dev/null || true

# Stage the 3 CUDA runtime libs the binary actually links. /usr/local/cuda is a
# symlink (-> /etc/alternatives/cuda -> /usr/local/cuda-13.5) and find(1) does
# not descend a symlink start point without -L -- hence -L. cp -L derefs the
# SONAME symlink. Fails fast if a lib is missing.
RUN mkdir -p /cuda-libs && \
    for n in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do \
      f=$(find -L /usr/local/cuda -name "$n" -print -quit); \
      [ -n "$f" ] || { echo "missing CUDA lib: $n"; exit 1; }; \
      echo "staging $f"; \
      cp -L "$f" /cuda-libs/; \
    done && ls -la /cuda-libs

# ===== Stage 2: minimal runtime =====
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    LLAMA_ARG_HOST=0.0.0.0 \
    LLAMA_ARG_PORT=8080

# Runtime deps the server/bench link (libcurl4 for URL model fetch, zlib, CA
# certs, libgomp1 = the OpenMP runtime the CPU path links). The `curl` CLI is
# installed for the HEALTHCHECK below (upstream llamAmpere uses it, not wget).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libcurl4 curl zlib1g ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CUDA runtime libs ONLY -- the 3 files the binaries link. Real files; ldconfig
# mints the SONAME symlinks (libcudart.so.13 -> libcudart.so.13.5.76, etc.).
COPY --from=build /cuda-libs/ /usr/local/lib/

# Built binaries + shared libs. Docker COPY dereferences symlinks, so a
# `lib*.so*` glob would copy each lib 3x (.so / .so.1 / .so.1.0.0 names).
# Copy the real .so.1.0.0 files + the two unversioned impl libs only, then let
# ldconfig mint the versioned SONAME symlinks (lib*.so.1 -> lib*.so.1.0.0).
COPY --from=build /src/build/bin/lib*.so.1.0.0            /usr/local/lib/
COPY --from=build /src/build/bin/libllama-server-impl.so  /usr/local/lib/
COPY --from=build /src/build/bin/libllama-bench-impl.so   /usr/local/lib/
COPY --from=build /src/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=build /src/build/bin/llama-bench  /usr/local/bin/llama-bench

RUN echo "/usr/local/lib" > /etc/ld.so.conf.d/zz-local.conf && ldconfig

# Sanity: fail if any NEEDED lib is unresolvable, for BOTH tools. libcuda.so.1 is
# the host GPU driver, injected by nvidia-container-toolkit at runtime — expected
# absent here and explicitly allowed.
RUN for bin in /usr/local/bin/llama-server /usr/local/bin/llama-bench; do \
      missing=$(ldd "$bin" 2>&1 | grep "not found" | grep -v "libcuda.so.1" || true); \
      if [ -n "$missing" ]; then echo "ERROR: unresolved libs in $bin:"; echo "$missing"; exit 1; fi; \
    done; echo "OK: all NEEDED libs resolved for server+bench (driver injected at runtime)"

EXPOSE 8080

# Health check, retained verbatim from upstream llamAmpere (.devops/
# llamampere-cuda.Dockerfile): the server's /health endpoint; the 30m
# start-period absorbs model loading (a failed probe before the model is up
# must not count as unhealthy). Compose `healthcheck:` blocks override this,
# but plain `docker run` gets it for free.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30m --retries=3 \
    CMD curl -fsS http://localhost:8080/health || exit 1

# Both tools are in PATH. Default shows server usage; override e.g.:
#   docker run --gpus all -v "$PWD/models:/models" <image> llama-server -m /models/m.gguf
#   docker run --gpus all <image> llama-bench -m /models/m.gguf
CMD ["llama-server", "--help"]
