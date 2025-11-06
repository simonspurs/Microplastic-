#!/usr/bin/env python3
"""
Ground Truth vs Prediction Visualizer

Simple script to plot ground truth and predictions side by side for visual comparison.
Left: Ground truth with red bounding boxes
Right: Predictions with blue bounding boxes and confidence scores
"""

import os
import glob
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import YOLO
import argparse

def load_gt_boxes_and_classes(label_path, img_shape):
    """Load ground truth boxes and classes from YOLO label file."""
    boxes = []
    classes = []
    
    if not os.path.exists(label_path):
        return boxes, classes
    
    h, w = img_shape[:2]
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 3:
                continue
                
            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                
                if len(coords) < 4 or len(coords) % 2 != 0:
                    continue
                
                # Convert polygon to bounding box
                x_coords = [coords[i] * w for i in range(0, len(coords), 2)]
                y_coords = [coords[i] * h for i in range(1, len(coords), 2)]
                
                min_x, max_x = min(x_coords), max(x_coords)
                min_y, max_y = min(y_coords), max(y_coords)
                
                boxes.append([min_x, min_y, max_x, max_y])
                classes.append(class_id)
                
            except (ValueError, IndexError):
                continue
    
    return boxes, classes

def plot_comparison(image_path, label_path, model, class_names, conf_threshold=0.25, save_path=None):
    """Plot ground truth vs predictions side by side."""
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load image: {image_path}")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    
    # Load ground truth
    gt_boxes, gt_classes = load_gt_boxes_and_classes(label_path, img.shape)
    
    # Get predictions
    results = model(image_path, conf=conf_threshold)
    pred_boxes = []
    pred_classes = []
    pred_confs = []
    
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                pred_boxes.append([float(x1), float(y1), float(x2), float(y2)])
                pred_classes.append(int(box.cls))
                pred_confs.append(float(box.conf))
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Ground Truth (Left)
    ax1.imshow(img_rgb)
    ax1.set_title('Ground Truth', fontsize=16, fontweight='bold', color='red')
    
    for i, (box, cls) in enumerate(zip(gt_boxes, gt_classes)):
        x1, y1, x2, y2 = box
        
        # Draw bounding box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                               linewidth=3, edgecolor='red', 
                               facecolor='none', alpha=0.8)
        ax1.add_patch(rect)
        
        # Add class label
        if cls < len(class_names):
            class_name = class_names[cls]
            ax1.text(x1, y1-5, f'{class_name}', 
                    color='red', fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    ax1.axis('off')
    
    # Predictions (Right)
    ax2.imshow(img_rgb)
    ax2.set_title('Predictions', fontsize=16, fontweight='bold', color='blue')
    
    for box, cls, conf in zip(pred_boxes, pred_classes, pred_confs):
        x1, y1, x2, y2 = box
        
        # Draw bounding box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                               linewidth=3, edgecolor='blue',
                               facecolor='none', alpha=0.8)
        ax2.add_patch(rect)
        
        # Add class label with confidence
        if cls < len(class_names):
            class_name = class_names[cls]
            ax2.text(x1, y1-5, f'{class_name} ({conf:.2f})',
                    color='blue', fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    ax2.axis('off')
    
    # Main title
    img_name = os.path.basename(image_path)
    fig.suptitle(f'Comparison: {img_name}', fontsize=18, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Visualize ground truth vs predictions')
    parser.add_argument('--images', default='Test_Set_29/images', help='Images directory')
    parser.add_argument('--labels', default='Test_Set_29/labels', help='Labels directory')
    parser.add_argument('--model', default='models/best_23.pt', help='Model path')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--output', default='comparisons', help='Output directory')
    parser.add_argument('--limit', type=int, default=10, help='Max images to process (0 for all)')
    parser.add_argument('--classes', nargs='+', default=['fiber', 'film', 'fragment'], 
                       help='Class names')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load model
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    
    # Get image files
    image_files = sorted(glob.glob(os.path.join(args.images, "*.png")))
    if not image_files:
        image_files = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    
    if not image_files:
        print(f"No images found in {args.images}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Limit number of images if specified
    if args.limit > 0:
        image_files = image_files[:args.limit]
        print(f"Processing first {len(image_files)} images")
    
    # Process each image
    for i, image_path in enumerate(image_files, 1):
        print(f"Processing {i}/{len(image_files)}: {os.path.basename(image_path)}")
        
        # Get corresponding label file
        img_name = os.path.splitext(os.path.basename(image_path))[0]
        label_path = os.path.join(args.labels, f"{img_name}.txt")
        
        # Generate output path
        output_path = os.path.join(args.output, f"comparison_{img_name}.png")
        
        # Create comparison plot
        plot_comparison(image_path, label_path, model, args.classes, 
                       args.conf, output_path)
    
    print(f"\nComplete! Generated {len(image_files)} comparison images in '{args.output}/'")

if __name__ == "__main__":
    main()