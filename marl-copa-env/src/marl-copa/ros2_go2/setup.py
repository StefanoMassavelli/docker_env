"""ament_python packaging of the ros2_go2 package (installs the node and launch files)."""
from setuptools import setup
import os
from glob import glob

package_name = 'ros2_go2'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Unitree Go2 MARL Team',
    maintainer_email='user@example.com',
    description='Decentralized MARL Consensus Policy Node for Unitree Go2 Quadruped Robots',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'go2_consensus_node = ros2_go2.go2_consensus_node:main',
        ],
    },
)

