# MulRan replay for ROS Noetic

Run the player with ROS master and the LiDAR and IMU consumers active. Set `/use_sim_time` to `true` for nodes that should follow the source clock.

```sh
rosrun slam_rl_player replay_mulran.py \
  --dir /datasets/Riverside01 \
  --start-ns 1564718055806237945 --end-ns 1564718060806237945 \
  --rate 1 --wait-for-consumers 30
```

The player starts paused. It latches `true` on `/file_player_ready` once LiDAR and IMU have connected subscribers. `--wait-for-consumers` sets the wall time limit for those connections. The timeout exits with an error.

Send one `std_msgs/UInt64` command at a time to `/file_player_advance_to`. Each command advances to an exclusive source timestamp past the previous boundary and at or before `--end-ns`. The first step starts at `--start-ns` inclusive and must contain a publishable event. The player sends `/clock` from the source timestamp immediately before publishing each sensor message. Scheduling uses elapsed wall time and starts again at the first source event of each step. A successful step returns the most recent published source stamp on `/file_player_step_completed`. An empty later step retains the previous stamp. Stale and out-of-range commands are rejected.

## Supported data

The [official MulRan format page](https://sites.google.com/view/mulran-pr/dataset) identifies the LiDAR encoding as KITTI-style binary. The mappings below use the headerless files in MulRan's `KAIST01` and `Riverside01` sequences. Place the downloaded GPS and IMU files under `sensor_data` as directed by the [official MulRan downloads page](https://sites.google.com/view/mulran-pr/download).

| Source under `sensor_data` | Output | Mapping |
| --- | --- | --- |
| `ouster_front_stamp.csv`, `Ouster/<timestamp>.bin` | `/os1_points` (`sensor_msgs/PointCloud2`) | 1,048,576-byte scans with 1024 columns of 64 beams. Points are little-endian float32 XYZI. The beam position in each column gives the signed 32-bit `ring` value from 0 to 63 required by SC-LIO-SAM's MulRan mode. Frame is `os1_lidar`. The binary encodes each scan with a single source timestamp, so the message omits point times and SC-LIO-SAM disables deskew. |
| `xsens_imu.csv` | `/imu/data_raw` (`sensor_msgs/Imu`) | Columns after the timestamp are quaternion xyzw, three Euler angles, angular velocity xyz, linear acceleration xyz, and three magnetometer components. The message carries the quaternion, angular velocity in rad/s, and linear acceleration in m/s² in frame `imu_link`. All-zero covariance arrays indicate unknown covariance. |
| `gps.csv` | `/gps/fix` (`sensor_msgs/NavSatFix`) | Columns after the timestamp are latitude, longitude, altitude, and nine row-major covariance elements. The message reports a GPS fix in frame `navsat_link`. |

Within the requested range, a missing scan aborts startup unless `--allow-missing-scans` is set. Malformed scans fail replay, including with that flag. Radar, SICK scans, and ground truth have no effect on playback.
