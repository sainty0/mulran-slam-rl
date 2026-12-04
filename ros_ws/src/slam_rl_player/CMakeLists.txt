cmake_minimum_required(VERSION 3.0.2)
project(slam_rl_player)

find_package(catkin REQUIRED COMPONENTS rosgraph_msgs rospy sensor_msgs std_msgs)
catkin_package()

catkin_install_python(PROGRAMS scripts/replay_mulran.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(FILES LICENSE README.md DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
