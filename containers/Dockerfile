FROM ros:noetic-ros-base-focal@sha256:72b8bc59035dc0a5b8e07aae28c16caa84192971d72d207c72ed734fb1d5e97d AS ros
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ca-certificates curl libboost-all-dev libeigen3-dev \
    libgeographic-dev libgoogle-glog-dev libgflags-dev libopencv-dev libpcl-dev \
    libtbb-dev libyaml-cpp-dev python3-pip python3-venv \
    ros-noetic-pcl-conversions ros-noetic-pcl-ros ros-noetic-rosbridge-server \
    ros-noetic-tf ros-noetic-tf2-geometry-msgs ros-noetic-image-transport \
    ros-noetic-cv-bridge ros-noetic-robot-localization ros-noetic-xacro \
    ros-noetic-camera-info-manager ros-noetic-urdf ros-noetic-robot-state-publisher \
    && rm -rf /var/lib/apt/lists/*

FROM ros AS gtsam
ARG BUILD_JOBS=2
RUN curl --fail --location --retry 3 https://codeload.github.com/borglab/gtsam/tar.gz/refs/tags/4.0.3 -o /tmp/gtsam.tgz \
    && echo "eaa561749edf7a2d402981828253e28aed6c717dae35738301c5ab23e2595f25  /tmp/gtsam.tgz" | sha256sum -c - \
    && mkdir /tmp/gtsam && tar -xzf /tmp/gtsam.tgz --strip-components=1 -C /tmp/gtsam \
    && cmake -S /tmp/gtsam -B /tmp/gtsam-build -DCMAKE_BUILD_TYPE=Release \
       -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
    && cmake --build /tmp/gtsam-build --parallel "${BUILD_JOBS}" \
    && cmake --install /tmp/gtsam-build

FROM ros AS ros-build
ARG BUILD_JOBS=2
COPY --from=gtsam /usr/local/ /usr/local/
RUN ldconfig
WORKDIR /catkin_ws
COPY ros_ws/src/ src/
RUN source /opt/ros/noetic/setup.bash \
    && catkin_make -j"${BUILD_JOBS}" -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=/opt/thesis_ros install \
    && (cd /catkin_ws && find src -type f -print0 | sort -z | xargs -0 sha256sum) > /opt/ros-source.files

FROM ros AS learning-deps
WORKDIR /deps
COPY dependencies/runtime-py38.lock dependencies/torch.txt ./
RUN python3 -m venv /opt/learning \
    && /opt/learning/bin/pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu -r torch.txt \
    && /opt/learning/bin/pip install --no-cache-dir --no-deps -r runtime-py38.lock \
    && /opt/learning/bin/pip check

FROM ros AS thesis
COPY --from=gtsam /usr/local/lib/ /usr/local/lib/
COPY --from=ros-build /opt/thesis_ros/ /opt/thesis_ros/
COPY --from=learning-deps /opt/learning/ /opt/learning/
RUN ldconfig
WORKDIR /project
COPY pyproject.toml LICENSE ./
COPY dependencies/ dependencies/
COPY src/ src/
RUN /opt/learning/bin/pip install --no-cache-dir --no-deps . \
    && /opt/learning/bin/pip check \
    && mkdir -p /project/provenance \
    && dpkg-query -W > /project/provenance/os-packages.tsv \
    && /opt/learning/bin/pip freeze > /project/provenance/python-packages.txt
COPY configs/ configs/
COPY containers/entrypoint.sh containers/entrypoint.sh
COPY --from=ros-build /opt/ros-source.files ros-source.files
RUN { cat ros-source.files; sha256sum pyproject.toml LICENSE; find src configs dependencies -type f -print0 | sort -z | xargs -0 sha256sum; } \
    | sha256sum > build-source.sha256
ARG SOURCE_REVISION
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}"
ENV SLAM_SOURCE_REVISION="${SOURCE_REVISION}"
ENV PATH="/opt/learning/bin:${PATH}" PYTHONUNBUFFERED=1
ENTRYPOINT ["/bin/bash", "/project/containers/entrypoint.sh"]
CMD ["slam-rl", "--help"]
