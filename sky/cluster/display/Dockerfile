FROM ubuntu:22.04@sha256:e0f80c829509ef4df9e76bd8944eb7b8ec25cbb379b112a7f9448b2c77a77c9b
ENV DEBIAN_FRONTEND=noninteractive HOME=/tmp/home DISPLAY=:99 XAUTHORITY=/display/Xauthority
RUN apt-get update && apt-get install -y --no-install-recommends \
      x11vnc novnc websockify fluxbox x11-utils \
    && dpkg-query -W -f='${Package}\t${Version}\t${Architecture}\n' > /packages.tsv \
    && rm -rf /var/lib/apt/lists/*
COPY serve.sh /serve.sh
ENTRYPOINT ["bash", "/serve.sh"]
