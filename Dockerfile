FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        make \
        pkg-config \
        libopencv-dev \
        ocl-icd-opencl-dev \
        intel-opencl-icd \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY . .

RUN make -j"$(nproc)" \
        build/train_cifar10 \
        build/train_cifar10_gpu \
        build/inference \
        build/test_patch_embedding \
        build/test_cifar10 \
        build/test_opencl_vit

CMD ["./build/train_cifar10", "1", "100"]
