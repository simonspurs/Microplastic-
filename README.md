# Micro App - Image Analysis Platform

A comprehensive image analysis platform for microplastic analysis, featuring both traditional computer vision techniques and YOLO approaches.

## Project Structure

```
micro_app/
├── inference_system/         # Main application code and inference system
│   ├── server.py            # Streamlit application entry point
│   ├── main.py              # Core image processing functions
│   ├── yolo_analyzer.py     # YOLO-based single image analysis
│   ├── bulk_yolo.py         # YOLO-based batch processing
│   ├── settings.py          # Configuration management
│   ├── view/                # Database operations and utilities
│   ├── model/               # Pre-trained YOLO models
│   └── README.md            # Detailed installation and usage guide
├── training_notebook/       # Model training materials
│   ├── yolo_training.ipynb  # Google Colab training notebook
│   └── README.md            # Training guide and documentation
├── utils_scripts/           # Utility tools for evaluation
│   ├── gt_pred_visualizer.py  # Ground truth vs prediction visualizer
│   └── README.md            # Utility scripts documentation
└── README.md                # This file
```

## Quick Start

For detailed installation instructions and module documentation, see [inference_system/README.md](inference_system/README.md)

### Installation Summary

```bash
# Using uv (recommended)
uv pip install -r inference_system/requirements.txt

# Or using pip
pip install -r inference_system/requirements.txt
```

### Running the Application

Navigate to the inference_system directory and run:

```bash
cd inference_system
streamlit run server.py
```

## Features Overview

The platform provides four main analysis modules:

1. **Analyzer** - Traditional watershed segmentation for grain and particle analysis
2. **Project Settings** - Configuration management for reproducible analysis
3. **YOLO Analyzer** - Single image object detection using pre-trained models
4. **Bulk YOLO Analyzer** - Batch processing for multiple images

## Documentation

### Inference System
- **[Complete Installation Guide](inference_system/README.md#prerequisites)** - Step-by-step setup instructions
- **[Application Modules](inference_system/README.md#application-modules)** - Detailed feature documentation
- **[Running the Application](inference_system/README.md#running-the-application)** - Launch instructions

### Model Training
- **[Training Guide](training_notebook/README.md)** - Complete YOLO model training workflow
- **[Dataset Preparation](training_notebook/README.md#dataset-requirements)** - Dataset format and organization
- **[Training Configuration](training_notebook/README.md#training-configuration)** - Hyperparameters and settings
- **[Model Export](training_notebook/README.md#model-export)** - Export and deployment instructions

### Utility Scripts
- **[Ground Truth Visualizer](utils_scripts/README.md)** - Compare predictions with ground truth annotations
- **[Usage Examples](utils_scripts/README.md#examples)** - Common use cases and command-line options
- **[Integration Guide](utils_scripts/README.md#integration-with-other-tools)** - Use with training and inference systems

## Technology Stack

- **Streamlit** - Interactive web application framework
- **OpenCV & scikit-image** - Traditional image processing
- **YOLO (Ultralytics)** - Object detection and classification
- **SQLite** - Local database for project management
- **Plotly** - Interactive visualizations

## Requirements

- Python 3.8.10 or higher
- See [requirements.txt](inference_system/requirements.txt) for complete dependency list
