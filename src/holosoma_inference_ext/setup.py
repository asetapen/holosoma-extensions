"""Setup script for holosoma_inference_ext package."""

from setuptools import find_packages, setup

setup(
    name="holosoma_inference_ext",
    version="0.1.0",
    description="Holosoma Inference Extension - Go2 Quadruped Support",
    author="FAR Team",
    packages=find_packages(),
    package_data={
        "holosoma_inference_ext": [
            "py.typed",
            "config/**/*.yaml",
            "data/**/*.xml",
            "data/**/*.obj",
            "data/**/*.dae",
        ]
    },
    install_requires=[
        "holosoma_inference",
        "pyyaml",
    ],
    extras_require={
        "ros2": ["rclpy", "std_msgs"],
    },
    entry_points={
        "holosoma.sdk": [
            "ros2_unitree = holosoma_inference_ext.sdk.ros2_interface:_create_ros2_interface",
        ],
    },
    python_requires=">=3.8",
)
