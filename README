# Project 4

## Environment Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Project4_Object_Collection_Template
```

### 2. Create and Activate Virtual Environment

```bash
# Create a Python virtual environment
python3 -m venv venv
# Add COLCON_IGNORE file to ensure colcon does not try to build the venv
touch venv/COLCON_IGNORE

# Activate the virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
# Upgrade pip, setuptools, and wheel
pip install --upgrade pip setuptools wheel

# Install requirements from requirements.txt
pip install -r requirements.txt
```

## Building the Project

### 4. Build/Run ROS 2 Packages

```bash
# From your ROS 2 workspace root
colcon build --symlink-install
```

### 5. Run the Code

In the first terminal:
```bash
# Source the ROS 2 setup (if not already done)
source install/setup.bash

### Launch Vision Processing Package
ros2 launch vision_processing_package vision_processing.launch.py
```

In a second terminal:

```bash
# Source the ROS 2 setup (if not already done)
source install/setup.bash

### Launch XArm Package
ros2 launch xarm_object_collector_package xarm_object_collector.launch.py
```