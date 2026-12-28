# bun-engine (Linux). Host-only build by default; GPU build: --build-arg CUDA=1 (uses an nvidia/cuda devel base).
#   docker build -t bun-engine .
#   docker build -t bun-engine-cuda --build-arg BASE=nvidia/cuda:12.4.1-devel-ubuntu22.04 --build-arg CUDA=1 .
# The model is NOT in the image: mount it at /models (see README.md, "Installation", section 11).
ARG BASE=ubuntu:22.04
FROM ${BASE} AS build
ARG CUDA=0
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends clang cmake ninja-build git ca-certificates python3 pciutils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/bun-engine
COPY . .
# from a git clone, not a downloaded archive: .git says which commit of the engine is fetched and patched here
RUN python3 -c "import sys; sys.path.insert(0, 'scripts'); import engines; engines.checkout('tritfabric', 'runs/tritfabric')" \
    && cmake -S runs/tritfabric/host -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
      -DBUN_ENGINE_CUDA=$([ "$CUDA" = 1 ] && echo ON || echo OFF) \
    && ninja -C build-linux bun-engine bun-engine-server fpga_pack_weights

FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 pciutils ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/bun-engine
COPY --from=build /opt/bun-engine/build-linux/bun-engine /opt/bun-engine/build-linux/bun-engine-server /opt/bun-engine/build-linux/fpga_pack_weights build-linux/
COPY scripts scripts
ENV MODEL=/models/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf FPGA_IMAGES=/fpga-images HOST=0.0.0.0 PORT=8080 BACKEND=host
VOLUME ["/models", "/fpga-images"]
EXPOSE 8080
ENTRYPOINT ["scripts/start_server.sh"]
CMD ["fg"]
