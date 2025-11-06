# YOLO Training Notebook

> **Note:** This directory contains training materials for custom YOLO models. For the inference system, see [../inference_system/README.md](../inference_system/README.md)

## Overview

This notebook provides a complete workflow for training custom YOLO11 segmentation models using the Ultralytics library on Google Colab. The trained models can detect and segment objects in microscopy images, specifically designed for particle analysis (fiber, film, fragment detection).

## Contents

- `yolo_training.ipynb` - Complete training pipeline notebook for Google Colab

## Features

- **Custom Dataset Training** - Train YOLO11 models on custom annotated datasets
- **Data Augmentation** - Includes rotation, flipping, and copy-paste augmentation
- **Model Export** - Export trained models for deployment
- **Validation & Metrics** - Comprehensive evaluation with mAP scores
- **Reproducibility** - Fixed random seeds for consistent results

## Prerequisites

### Google Colab Environment
- GPU runtime (recommended: T4 or better)
- Google Drive access for dataset storage
- ~2-4 hours of training time (depending on dataset size and epochs)

### Dataset Requirements

Your dataset should be organized in YOLO format:

```
Google Drive/
└── Quant/
    ├── Train_set_29/
    │   ├── images/
    │   │   ├── image1.jpg
    │   │   ├── image2.jpg
    │   │   └── ...
    │   └── labels/
    │       ├── image1.txt
    │       ├── image2.txt
    │       └── ...
    └── Test_Set_29/
        ├── images/
        └── labels/
```

### Label Format

Labels should be in YOLO segmentation format (`.txt` files):
```
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>
```

Where:
- `class_id`: Integer class identifier (0: fiber, 1: film, 2: fragment)
- `x, y`: Normalized polygon coordinates (0-1 range)

## Quick Start

### 1. Setup in Google Colab

Open the notebook in Google Colab:
```
File → Upload notebook → Select yolo_training.ipynb
```

### 2. Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 3. Copy Dataset to Colab Runtime

The notebook automatically copies your dataset from Google Drive:
```python
!cp -r /content/drive/MyDrive/Quant/Test_Set_29 .
!cp -r /content/drive/MyDrive/Quant/Train_set_29 .
```

### 4. Create Dataset Configuration

The notebook creates a `dataset_custom.yaml` file:
```yaml
train: /content/Train_set_29
val: /content/Test_Set_29
nc: 3
names: ["fiber", "film", "fragment"]
```

### 5. Install Ultralytics

```python
!pip install ultralytics
```

### 6. Run Training

Execute the training cell to start the process.

## Training Configuration

### Default Parameters

```python
model = YOLO("yolo11n-seg.pt")  # YOLO11 nano segmentation model

results = model.train(
    data="dataset_custom.yaml",
    epochs=100,              # Number of training epochs
    imgsz=640,              # Input image size
    degrees=12,             # Rotation augmentation (±12 degrees)
    flipud=0.7,             # Vertical flip probability
    copy_paste=0.7,         # Copy-paste augmentation probability
    seed=42                 # Random seed for reproducibility
)
```

### Model Variants

Available YOLO11 models (by size):
- `yolo11n-seg.pt` - Nano (fastest, smallest)
- `yolo11s-seg.pt` - Small
- `yolo11m-seg.pt` - Medium
- `yolo11l-seg.pt` - Large
- `yolo11x-seg.pt` - Extra Large (best accuracy, slowest)

### Adjustable Hyperparameters

Common parameters you can modify:

```python
results = model.train(
    data="dataset_custom.yaml",
    epochs=100,              # Increase for better convergence
    batch=16,                # Batch size (adjust based on GPU memory)
    imgsz=640,              # Image size (416, 640, 1280)
    lr0=0.01,               # Initial learning rate
    lrf=0.01,               # Final learning rate
    momentum=0.937,          # SGD momentum
    weight_decay=0.0005,     # Weight decay
    warmup_epochs=3.0,       # Warmup epochs

    # Data Augmentation
    degrees=12,              # Rotation (0-180)
    translate=0.1,           # Translation (0-1)
    scale=0.5,               # Scale (0-1)
    shear=0.0,               # Shear (0-10 degrees)
    perspective=0.0,         # Perspective (0-0.001)
    flipud=0.7,              # Vertical flip probability
    fliplr=0.5,              # Horizontal flip probability
    mosaic=1.0,              # Mosaic augmentation
    mixup=0.0,               # Mixup augmentation
    copy_paste=0.7,          # Copy-paste augmentation

    # Model Settings
    patience=50,             # Early stopping patience
    save=True,               # Save checkpoints
    save_period=10,          # Save every N epochs
    cache=False,             # Cache images for faster training
    device=0,                # GPU device (0, 1, 2, ...) or 'cpu'
    workers=8,               # Number of dataloader workers
    project='runs/segment',  # Project directory
    name='train',            # Experiment name
    exist_ok=False,          # Overwrite existing experiment
    pretrained=True,         # Use pretrained weights
    optimizer='auto',        # Optimizer (SGD, Adam, AdamW, auto)
    verbose=True,            # Verbose output
    seed=42,                 # Random seed
)
```

## Training Output

### Directory Structure

After training, you'll find:
```
runs/segment/train/
├── weights/
│   ├── best.pt          # Best model checkpoint
│   └── last.pt          # Last epoch checkpoint
├── results.png          # Training metrics plots
├── confusion_matrix.png # Confusion matrix
├── val_batch*.jpg       # Validation predictions
└── args.yaml           # Training arguments
```

### Training Metrics

The notebook tracks:
- **Box Metrics**: Precision, Recall, mAP@50, mAP@50-95
- **Mask Metrics**: Segmentation accuracy metrics
- **Loss Values**: Box loss, segment loss, classification loss
- **Speed**: Preprocessing, inference, postprocessing time

## Model Evaluation

### Validation

Run validation on the trained model:
```python
model = YOLO("runs/segment/train/weights/best.pt")
metrics = model.val(data="dataset_custom.yaml", save_json=True)
```

### Inference/Prediction

Test the model on new images:
```python
model = YOLO("runs/segment/train/weights/best.pt")

# Single image prediction
results = model("/path/to/image.jpg")
model.predict("/path/to/image.jpg", save=True)

# View results
for r in results:
    print(r.masks)  # Segmentation masks
    print(r.boxes)  # Bounding boxes
```

## Model Export

Export the trained model:
```python
model.export()  # Exports to ONNX format by default
```

Supported export formats:
```python
model.export(format='onnx')         # ONNX
model.export(format='torchscript')  # TorchScript
model.export(format='coreml')       # CoreML
model.export(format='tflite')       # TensorFlow Lite
```

## Downloading Trained Models

### From Google Colab

1. **Using Files Panel:**
   - Click folder icon in left sidebar
   - Navigate to `runs/segment/train/weights/`
   - Right-click `best.pt` → Download

2. **Using Code:**
   ```python
   from google.colab import files
   files.download('runs/segment/train/weights/best.pt')
   ```

3. **Save to Google Drive:**
   ```python
   !cp runs/segment/train/weights/best.pt /content/drive/MyDrive/
   ```

## Using Trained Models in Inference System

Once you've trained and downloaded your model:

1. Copy the trained model to the inference system:
   ```bash
   cp best.pt ../inference_system/model/custom_model.pt
   ```

2. Load it in the inference application:
   ```python
   from ultralytics import YOLO
   model = YOLO("model/custom_model.pt")
   ```

## Dataset Preparation Tips

1. **Balanced Classes**: Ensure relatively balanced number of instances per class
2. **Quality Labels**: Verify annotation accuracy and completeness
3. **Image Variety**: Include diverse lighting, angles, and conditions
4. **Sufficient Data**: Minimum 200+ images recommended per class
5. **Train/Val Split**: 80/20 or 70/30 split ratio

## References

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [YOLO11 Model Architecture](https://docs.ultralytics.com/models/yolo11/)
- [Training Custom Datasets](https://docs.ultralytics.com/modes/train/)
- [Model Export Formats](https://docs.ultralytics.com/modes/export/)

## Support

For issues related to:
- **Training Pipeline**: Check [Ultralytics GitHub Issues](https://github.com/ultralytics/ultralytics/issues)
- **Dataset Preparation**: See [YOLO Dataset Format Guide](https://docs.ultralytics.com/datasets/segment/)
- **Inference System**: See [../inference_system/README.md](../inference_system/README.md)

## Next Steps

After training your model:
1. Download the `best.pt` model file
2. Copy it to `../inference_system/model/`
3. Update the inference system to use your custom model
4. Run validation on your test dataset
5. Deploy the model in the Streamlit application

---

**Note:** Training times vary based on dataset size, model complexity, and GPU availability. For Google Colab free tier, expect 2-4 hours for 100 epochs with standard datasets.
