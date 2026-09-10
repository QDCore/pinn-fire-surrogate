#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Setup configuration for PINN Deforming Plate Project
"""

from setuptools import setup, find_packages
import os

# Read the contents of README file
readme_file = "README_STRUCTURE.md"
if os.path.exists(readme_file):
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()
else:
    long_description = "PINN-based elastic deformation analysis system"

setup(
    name="pinn-deforming-plate",
    version="1.0.0",
    description="Physics-Informed Neural Networks for Elastic Deformation Analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Research Team",
    python_requires=">=3.8",
    packages=find_packages(include=["01_core_models", "02_simulators", "03_animations", "05_tests"]),
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "pandas>=1.3.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "plotly>=5.0.0",
        "opencv-python>=4.5.0",
        "streamlit>=1.20.0",
        "tqdm>=4.62.0",
        "pillow>=8.3.0",
        "imageio>=2.9.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "pinn-train=01_core_models.train_pinn_deform:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)
