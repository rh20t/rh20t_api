# RH20T API and visualizer, headless replication (CPU only).
#
#   docker build -t rh20t_api:demo .
#   mkdir -p data out && chmod a+w data out
#   docker run --rm -v "$PWD/data:/data" rh20t_api:demo docker/demo/fetch_data.sh   # about 1.7 GB
#     (all seven configurations: add -e CFGS="1 2 3 4 5 6 7", about 4 GB)
#   docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/out:/out" rh20t_api:demo       # the demo
#
# The data comes from the authors' pages, without an account; see docker/demo/fetch_sample.py.
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libgl1-mesa-dri libglx-mesa0 libegl1 libgomp1 libglib2.0-0 libsm6 libxext6 \
      libxrender1 libsndfile1 ffmpeg gcc libc6-dev linux-libc-dev \
      xvfb xauth x11-utils xdotool \
    && rm -rf /var/lib/apt/lists/*

# Versions of August 2023, when the repository was last changed substantially.
RUN pip install --no-cache-dir \
      numpy==1.24.4 opencv-python==4.8.0.76 transforms3d==0.4.1 alive-progress==3.1.4 \
      ipython==8.14.0 kinpy==0.2.2 librosa==0.10.1 matplotlib==3.7.2 open3d==0.17.0 \
      pynput==1.7.6 PyYAML==6.0.1 tqdm==4.66.1 urdf-parser-py==0.0.4 scipy==1.11.2 \
      requests==2.31.0

WORKDIR /opt/rh20t_api
COPY . .
RUN useradd -m demo && mkdir -p /data /out && chown demo /data /out
USER demo
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/opt/rh20t_api RH20T_DATA=/data RH20T_OUT=/out
CMD ["docker/demo/run_demo.sh"]
