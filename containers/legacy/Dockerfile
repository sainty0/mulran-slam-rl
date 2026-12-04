# Historical GUI workflow. The thesis CLI image is built from containers/Dockerfile.
FROM gtsam-base:noetic

# --- ROS & build tools -------------------------------------------------------
RUN apt-get update && apt-get install -y \
    python3-pip python3-catkin-tools \
    build-essential python3-dev \
    ros-noetic-pcl-conversions ros-noetic-pcl-ros \
    ros-noetic-tf ros-noetic-rviz \
    ros-noetic-camera-info-manager \
    libpcl-dev libgeographic-dev     \
    ros-noetic-rosbridge-server \
 && rm -rf /var/lib/apt/lists/*

# Install yq v4 (YAML processor)
RUN curl --fail --location "https://github.com/mikefarah/yq/releases/download/v4.44.3/yq_linux_$(dpkg --print-architecture)" \
    --output /usr/bin/yq && \
    chmod +x /usr/bin/yq && \
    yq --version

# evo (works the same in ROS 1)
RUN pip3 install --no-cache-dir \
      "numpy==1.24.4" "scipy==1.10.1" "matplotlib==3.7.5" evo

# --- Add the Python evaluation toolkit --------------------------------------
# Copy only requirements first to leverage layer caching
WORKDIR /app
COPY containers/legacy/requirements.txt /app/requirements.txt

# Install requirements (upgrade pip, then install)
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r requirements.txt

# Copy the toolkit code
COPY mulran_eval/ /app/mulran_eval

# --- catkin workspace --------------------------------------------------------
ENV DISABLE_ROS1_EOL_WARNINGS=1
ENV WS=/workspace/catkin_ws
RUN mkdir -p $WS/src
WORKDIR $WS/src

# ---- ROS source workspace ---------------------------------------------------
COPY ros_ws/src/ $WS/src/

# ---- build ------------------------------------------------------------------
WORKDIR $WS
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && \
                  catkin_make -DCMAKE_BUILD_TYPE=Release"

# ---- runtime ----------------------------------------------------------------
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc && \
    echo "source /workspace/catkin_ws/devel/setup.bash" >> /root/.bashrc

ENV ROS_PACKAGE_PATH=$WS/src:$ROS_PACKAGE_PATH
ENTRYPOINT ["/bin/bash", "-c", \
  "source /opt/ros/noetic/setup.bash && \
   source $WS/devel/setup.bash && exec bash"]
