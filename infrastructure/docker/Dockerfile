FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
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
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*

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
