FROM ubuntu:24.04

ARG OPENCV_VERSION=4.6.0+dfsg-13.1ubuntu1
ARG ONNXRUNTIME_VERSION=1.31.1
ARG ONNXRUNTIME_SHA256=C849E36A1EF3E22D4FF217B9D1CE4A3CF5B9467B975610913AE959AD5B16BDC9

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8

RUN apt-get update -o Acquire::Check-Date=false -o Acquire::Check-Valid-Until=false \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        g++ \
        make \
        libgomp1 \
        openmpi-bin \
        libopenmpi-dev \
        openssh-client \
        openssh-server \
        iputils-ping \
        netcat-openbsd \
        pkg-config \
        libopencv-core-dev=${OPENCV_VERSION} \
        libopencv-imgproc-dev=${OPENCV_VERSION} \
        libopencv-imgcodecs-dev=${OPENCV_VERSION} \
    && cd /tmp \
    && apt-get download libopencv-dev=${OPENCV_VERSION} \
    && dpkg-deb -x libopencv-dev_*.deb / \
    && rm -f libopencv-dev_*.deb \
    && cd / \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update -o Acquire::Check-Date=false -o Acquire::Check-Valid-Until=false \
    && apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update -o Acquire::Check-Date=false -o Acquire::Check-Valid-Until=false \
    && apt-get install -y --no-install-recommends \
        libopencv-calib3d406t64=${OPENCV_VERSION} \
        libopencv-contrib406t64=${OPENCV_VERSION} \
        libopencv-dnn406t64=${OPENCV_VERSION} \
        libopencv-features2d406t64=${OPENCV_VERSION} \
        libopencv-flann406t64=${OPENCV_VERSION} \
        libopencv-highgui406t64=${OPENCV_VERSION} \
        libopencv-ml406t64=${OPENCV_VERSION} \
        libopencv-objdetect406t64=${OPENCV_VERSION} \
        libopencv-photo406t64=${OPENCV_VERSION} \
        libopencv-shape406t64=${OPENCV_VERSION} \
        libopencv-stitching406t64=${OPENCV_VERSION} \
        libopencv-superres406t64=${OPENCV_VERSION} \
        libopencv-video406t64=${OPENCV_VERSION} \
        libopencv-videoio406t64=${OPENCV_VERSION} \
        libopencv-videostab406t64=${OPENCV_VERSION} \
        libopencv-viz406t64=${OPENCV_VERSION} \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

RUN set -eux; \
    curl -fsSL -o /tmp/onnxruntime.tgz \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz"; \
    echo "${ONNXRUNTIME_SHA256}  /tmp/onnxruntime.tgz" | sha256sum -c -; \
    tar -xzf /tmp/onnxruntime.tgz -C /usr/local --strip-components=1; \
    rm /tmp/onnxruntime.tgz; \
    if [ ! -e /usr/local/lib64 ]; then ln -s /usr/local/lib /usr/local/lib64; fi; \
    ldconfig

RUN set -eux; \
    userdel -r ubuntu || true; \
    groupdel ubuntu || true; \
    groupadd -g 1000 mpiuser; \
    useradd -m -u 1000 -g mpiuser -s /bin/bash mpiuser; \
    passwd -d mpiuser

RUN mkdir -p /run/sshd /etc/ssh/host_keys /opt/maizvision/etc /opt/maizvision/tests/cluster /cluster

COPY infrastructure/docker/sshd_config /etc/ssh/sshd_config
COPY infrastructure/docker/ssh-init.sh /usr/local/bin/ssh-init.sh
COPY infrastructure/docker/node-entrypoint.sh /usr/local/bin/node-entrypoint.sh
COPY infrastructure/docker/mpi_hostfile /opt/maizvision/etc/mpi_hostfile
COPY tests/cluster /opt/maizvision/tests/cluster

RUN chmod 755 /usr/local/bin/ssh-init.sh /usr/local/bin/node-entrypoint.sh; \
    chmod 644 /etc/ssh/sshd_config /opt/maizvision/etc/mpi_hostfile; \
    chmod -R a+rX /opt/maizvision/tests/cluster

WORKDIR /opt/maizvision

EXPOSE 22

CMD ["bash", "/usr/local/bin/node-entrypoint.sh"]
