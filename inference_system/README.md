# Inference System - Installation & Usage Guide

> **Note:** This is the detailed documentation for the inference system module. For project overview, see [../README.md](../README.md)

## Prerequisites

- Install Python `3.8.10` or higher
  - Download from https://www.python.org/downloads/release/python-3810/
- Choose one of the installation methods below

## Installation Methods

### Method 1: Using uv (Recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver.

1. Install uv:
```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or using pip
pip install uv
```

2. Install packages from requirements.txt:
```bash
uv pip install -r requirements.txt
```

### Method 2: Using pip

1. Make sure pip is installed with Python
2. Install packages from requirements.txt:
```bash
pip install -r requirements.txt
# or
python -m pip install -r requirements.txt
```

## Running the Application

Once all packages are installed, make sure you're in the `inference_system` directory:

```bash
# From project root
cd inference_system

# Run the application
streamlit run server.py
```

The application will open in your default web browser at `http://localhost:8501`

## Application Modules

The application consists of four main tabs/modules:

### 1. Analyzer
Traditional image processing module using watershed segmentation for grain and particle analysis. Features include:
- Upload and analyze microscopy images
- Apply filtering (Gaussian, median, etc.) and thresholding techniques (Sauvola, Otsu, etc.)
- Morphological operations (opening, dilation)
- Watershed segmentation for grain boundary detection
- Region properties measurement (area, perimeter, intensity, orientation, etc.)
- Interactive visualization with hover information
- Classification and labeling of detected regions
- Export results to CSV or save to database
- Similarity-based data updates

### 2. Project Settings
Configuration management module for creating and managing analysis projects. Features include:
- Create new analysis projects with custom configurations
- Configure pixel-to-micrometer conversion ratios
- Select threshold and filter functions
- Adjust morphological operation parameters (kernel size, iterations)
- Save and update project configurations
- View all existing project configurations
- Project-specific settings for reproducible analysis

### 3. YOLO Analyzer
Single image analysis using YOLO (You Only Look Once) object detection model. Features include:
- Upload individual images for object detection
- Automatic detection using pre-trained YOLO model
- Region properties measurement for detected objects
- Interactive visualization and annotation
- Export detection results

### 4. Bulk YOLO Analyzer
Batch processing module for analyzing multiple images using YOLO models. Features include:
- Process multiple images simultaneously
- Multiple model size options (nano, small, medium) for speed/accuracy trade-off
- Detect and classify objects (fiber, film, fragment)
- Configurable confidence thresholds
- Comprehensive measurements including Feret diameters
- Batch export of analysis results
- Efficient processing of large image datasets
