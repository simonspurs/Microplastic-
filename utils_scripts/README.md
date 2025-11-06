# Utility Scripts

> **Note:** This directory contains utility tools for model evaluation and analysis. For the main application, see [../inference_system/README.md](../inference_system/README.md)

## Overview

Collection of utility scripts for analyzing, visualizing, and evaluating YOLO models. These tools help validate model performance and compare predictions against ground truth annotations.

## Contents

- `gt_pred_visualizer.py` - Ground truth vs prediction comparison visualizer

## Ground Truth vs Prediction Visualizer

### Purpose

Visual comparison tool that generates side-by-side images showing:
- **Left panel**: Ground truth annotations (red bounding boxes)
- **Right panel**: Model predictions (blue bounding boxes with confidence scores)

Perfect for:
- Model performance evaluation
- Visual inspection of prediction quality
- Identifying model strengths and weaknesses
- Creating presentation materials

### Features

- **Side-by-side Comparison**: Clear visual comparison of annotations vs predictions
- **Batch Processing**: Process multiple images automatically
- **Customizable Thresholds**: Adjust confidence thresholds for predictions
- **High-quality Output**: Saves comparison images at 150 DPI
- **Flexible Input**: Supports PNG and JPG images
- **Command-line Interface**: Easy to use with customizable parameters

## Installation

### Prerequisites

```bash
# Ensure you have the required packages
pip install ultralytics opencv-python matplotlib
# or
uv pip install ultralytics opencv-python matplotlib
```

### Required Libraries

- `ultralytics` - YOLO model inference
- `opencv-python` - Image processing
- `matplotlib` - Visualization

## Usage

### Basic Usage

```bash
python gt_pred_visualizer.py \
    --images path/to/images \
    --labels path/to/labels \
    --model path/to/model.pt
```

### Command-line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--images` | `Test_Set_29/images` | Directory containing images |
| `--labels` | `Test_Set_29/labels` | Directory containing YOLO label files |
| `--model` | `models/best_23.pt` | Path to trained YOLO model |
| `--conf` | `0.25` | Confidence threshold for predictions |
| `--output` | `comparisons` | Output directory for comparison images |
| `--limit` | `10` | Maximum number of images to process (0 for all) |
| `--classes` | `fiber film fragment` | Class names (space-separated) |

### Examples

#### Process First 10 Images (Default)

```bash
python gt_pred_visualizer.py \
    --images Test_Set_29/images \
    --labels Test_Set_29/labels \
    --model models/best.pt
```

#### Process All Images

```bash
python gt_pred_visualizer.py \
    --images Test_Set_29/images \
    --labels Test_Set_29/labels \
    --model models/best.pt \
    --limit 0
```

#### Custom Confidence Threshold

```bash
python gt_pred_visualizer.py \
    --images dataset/val/images \
    --labels dataset/val/labels \
    --model runs/segment/train/weights/best.pt \
    --conf 0.5 \
    --output high_conf_comparisons
```

#### Custom Classes

```bash
python gt_pred_visualizer.py \
    --images custom_dataset/images \
    --labels custom_dataset/labels \
    --model custom_model.pt \
    --classes cat dog bird
```

#### Process Specific Number of Images

```bash
python gt_pred_visualizer.py \
    --images dataset/images \
    --labels dataset/labels \
    --model model.pt \
    --limit 50 \
    --output sample_comparisons
```

## Input Format

### Directory Structure

Your dataset should be organized as follows:

```
dataset/
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── labels/
    ├── image1.txt
    ├── image2.txt
    └── ...
```

### Label Format

Labels must be in YOLO segmentation format (`.txt` files):
```
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>
```

Where:
- `class_id`: Integer class identifier (e.g., 0, 1, 2)
- `x, y`: Normalized polygon coordinates (0-1 range)

The script automatically converts polygon annotations to bounding boxes for visualization.

## Output

### Generated Files

The script creates comparison images in the specified output directory:

```
comparisons/
├── comparison_image1.png
├── comparison_image2.png
└── ...
```

### Output Format

Each comparison image contains:
- **Left panel**: Original image with ground truth boxes (red)
- **Right panel**: Original image with predicted boxes (blue)
- **Labels**: Class names on both panels
- **Confidence scores**: Shown on prediction panel
- **Image name**: Displayed as title

### Visual Indicators

- **Red boxes**: Ground truth annotations
- **Blue boxes**: Model predictions
- **White labels**: Class names with semi-transparent background
- **Confidence values**: Displayed as decimals (e.g., 0.95) on predictions

## Use Cases

### 1. Model Validation

Quickly verify model performance on validation/test sets:
```bash
python gt_pred_visualizer.py \
    --images val/images \
    --labels val/labels \
    --model best.pt \
    --limit 20
```

### 2. Error Analysis

Identify problematic predictions by reviewing comparison images:
```bash
python gt_pred_visualizer.py \
    --images problem_cases/images \
    --labels problem_cases/labels \
    --model model.pt \
    --conf 0.3 \
    --limit 0
```

### 3. Presentation Materials

Generate high-quality visualizations for presentations or reports:
```bash
python gt_pred_visualizer.py \
    --images showcase/images \
    --labels showcase/labels \
    --model production_model.pt \
    --output presentation_figures \
    --limit 5
```

### 4. Confidence Threshold Tuning

Compare results at different confidence thresholds:
```bash
# Low confidence
python gt_pred_visualizer.py --conf 0.2 --output results_02

# Medium confidence
python gt_pred_visualizer.py --conf 0.5 --output results_05

# High confidence
python gt_pred_visualizer.py --conf 0.8 --output results_08
```

## Script Workflow

1. **Load Model**: Loads specified YOLO model
2. **Find Images**: Scans image directory for PNG/JPG files
3. **Process Each Image**:
   - Load image and corresponding label file
   - Parse ground truth annotations
   - Run model inference
   - Extract predictions
   - Create side-by-side visualization
   - Save comparison image
4. **Complete**: Reports number of processed images

## Tips

### Performance Optimization

- Use `--limit` to process subset of images for quick checks
- Process all images (`--limit 0`) for comprehensive evaluation
- Adjust confidence threshold based on your use case

### Quality Control

- Review generated comparisons to assess model performance
- Look for patterns in false positives/negatives
- Identify classes that need more training data
- Check edge cases and difficult scenarios

### Integration with Training

After training a model:
```bash
# Visualize validation set predictions
python gt_pred_visualizer.py \
    --images ../training_notebook/Test_Set_29/images \
    --labels ../training_notebook/Test_Set_29/labels \
    --model runs/segment/train/weights/best.pt \
    --output model_evaluation \
    --limit 0
```

## Integration with Other Tools

### With Inference System

```bash
# Evaluate model before deployment
python gt_pred_visualizer.py \
    --model ../inference_system/model/custom_model.pt \
    --images test_data/images \
    --labels test_data/labels
```

### With Training Pipeline

```bash
# Evaluate newly trained model
python gt_pred_visualizer.py \
    --model ../training_notebook/runs/segment/train/weights/best.pt \
    --images ../training_notebook/Test_Set_29/images \
    --labels ../training_notebook/Test_Set_29/labels
```

## References

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [YOLO Label Format](https://docs.ultralytics.com/datasets/segment/)
- [Model Evaluation Best Practices](https://docs.ultralytics.com/modes/val/)

## Support

For issues related to:
- **Script Usage**: Check command-line arguments and file paths
- **Model Loading**: Verify model file exists and is valid YOLO format
- **Label Format**: Ensure labels follow YOLO segmentation format
- **Inference System**: See [../inference_system/README.md](../inference_system/README.md)

---

**Note:** This tool is designed for visual inspection and qualitative analysis. For quantitative metrics, use the YOLO validation mode (`model.val()`) described in the [training notebook](../training_notebook/README.md#model-evaluation).
