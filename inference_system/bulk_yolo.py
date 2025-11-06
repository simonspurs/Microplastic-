from skimage import io, color, measure, morphology
import streamlit as st
import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder
import os
from PIL import Image
from main import (
    filter_map,
    threshold_map,
    apply_thresholding,
    apply_filtering,
    apply_opening,
    get_sure_fg,
    get_sure_bg,
    regions_to_df,
    classify_regions,
    custom_features,
    PROPLIST
)
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from view import SQLiteOperations, DataFrameSQLiteOperations, ConfigManager
from view.similarity import process_and_update_measurements
from loguru import logger
import plotly
import plotly.express as px
import plotly.graph_objects as go
from settings import save_the_config, settings
from ultralytics import YOLO
import tempfile
from pathlib import Path
from math import sqrt
from skimage.measure._regionprops import RegionProperties
from skimage.measure._find_contours import find_contours
from skimage.measure._marching_cubes_lewiner import marching_cubes
from scipy.spatial.distance import pdist

# Constants
MODEL_OPTIONS = {
    "nano": "model/nano.pt",
    "small": "model/small.pt",
    "medium": "model/medium.pt"
}

NAME_MAP = {'fiber': 'fiber', 'flim': 'film', 'fragments': 'fragment'} 
LABELS = list(NAME_MAP.values())
# Initial configuration
DEFAULT_CONFIG = {
    "pixels_to_um": 0.96,
    "threshold_func": "Sauvola",
    "filter_func": "Gaussian",
    "opening": {"no_opening": False, "kernel_size": 3, "iteration": 2},
    "dilate": {"kernel_size": 3, "iteration": 5},
    "distance_mask_size": 3,
    "confidence_threshold": 0.5,
}

# Initialize session state variables
if "config_name" not in st.session_state:
    st.session_state.config_name = ""
if "config" not in st.session_state:
    st.session_state.config = None
if "project_id" not in st.session_state:
    st.session_state.project_id = None
if "class_counts_summary" not in st.session_state:
    st.session_state.class_counts_summary = None
if "region_props" not in st.session_state:
    st.session_state.region_props = None
if "model" not in st.session_state:
    st.session_state.model = "nano"
    st.session_state.yolo_model = YOLO(MODEL_OPTIONS["nano"])

# Define custom property for regionprops
def feret_diameter_min(self):
    identity_convex_hull = np.pad(
        self.image_convex, 2, mode="constant", constant_values=0
    )
    if self._ndim == 2:
        coordinates = np.vstack(
            find_contours(identity_convex_hull, 0.5, fully_connected="high")
        )
    elif self._ndim == 3:
        coordinates, _, _, _ = marching_cubes(identity_convex_hull, level=0.5)
    distances = pdist(coordinates * self._spacing, "sqeuclidean")
    return sqrt(np.min(distances)) if len(distances) > 0 else 0

# Add the custom property to RegionProperties
setattr(RegionProperties, "feret_diameter_min", property(feret_diameter_min))

# Define properties to measure with regionprops
REGION_PROPERTIES = [
    'area', 'perimeter', 'equivalent_diameter', 
    'major_axis_length', 'minor_axis_length', 
    'eccentricity', 'solidity', 'extent',
    'orientation', 'feret_diameter_max', 'feret_diameter_min'
]

SQLITE_OPS = SQLiteOperations("database.db")
DF_OPS = DataFrameSQLiteOperations(SQLITE_OPS)
CONFIG_MANAGER = ConfigManager(SQLITE_OPS)

THRESHOLD_OPTIONS = list(threshold_map.keys())
FILTER_OPTIONS = list(filter_map.keys())

def render_config_sidebar_ui():
    """Sidebar for configuration"""
    st.sidebar.header("Configuration Settings")
    config = DEFAULT_CONFIG 
    config["pixels_to_um"] = st.sidebar.number_input(
        "Pixels to μm",
        value=config.get("pixels_to_um", DEFAULT_CONFIG["pixels_to_um"]),
        min_value=0.01,
        format="%.2f",
    )

    config["confidence_threshold"] = st.sidebar.slider(
        "Confidence Threshold",
        value=config.get("confidence_threshold", DEFAULT_CONFIG["confidence_threshold"]),
        min_value=0.0,
        max_value=1.0,
        step=0.1,
    )
    return config

def on_config_select():
    st.session_state.new_config_created = False

def extract_region_properties(mask, image, image_name, class_name):
    """Extract properties from regions in the mask"""
    labeled_mask = measure.label(mask)
    regions = measure.regionprops(labeled_mask, intensity_image=image)
    
    if not regions:
        return []
    
    region_data = []
    for i, region in enumerate(regions):
        props = {'image_name': image_name, 'class': class_name, 'region_id': i+1}
        
        for prop in REGION_PROPERTIES:
            try:
                props[prop] = getattr(region, prop)
            except (AttributeError, NotImplementedError):
                props[prop] = np.nan
        
        region_data.append(props)
    
    return region_data

def process_yolo_results(results, og_image, image_name, show_images=True, image_container=None):
    """Process YOLO results and return class counts and region properties"""
    if not results:
        st.error(f"No results found for {image_name}")
        return None, {}, []

    result = results[0]
    
    class_counts = {'image_name': image_name}
    for label in LABELS:
        class_counts[label] = 0
    
    if result.boxes is not None and len(result.boxes) > 0:
        for cls, count in zip(*np.unique(result.boxes.cls.cpu().numpy(), return_counts=True)):
            class_name = result.names[int(cls)].lower()
            class_name = NAME_MAP.get(class_name, class_name)
            if class_name in LABELS:
                class_counts[class_name] = count
    
    class_counts['total'] = sum(class_counts[label] for label in LABELS)
    logger.error(f"Class counts: {class_counts}")

    if show_images:
        im_bgr = result.plot()
        im_rgb = Image.fromarray(im_bgr[..., ::-1])
        
        if len(og_image.shape) == 3 and og_image.shape[2] == 3:
            og_image_rgb = cv2.cvtColor(og_image, cv2.COLOR_BGR2RGB)
            og_image_pil = Image.fromarray(og_image_rgb)
        else:
            og_image_pil = Image.fromarray(og_image)
        
        display_context = image_container if image_container else st
        
        display_context.write(f"### Processing: {image_name}")
        col1, col2 = display_context.columns(2)
        with col1:
            col1.write("Original Image")
            col1.image(og_image_pil, use_container_width=True)
        with col2:
            col2.write("YOLO Detection")
            col2.image(im_rgb, use_container_width=True)
        display_context.markdown("---")
    
    region_props = []
    if result.masks is not None:
        for i, mask_tensor in enumerate(result.masks.data):
            mask = mask_tensor.cpu().numpy()
            mask = cv2.resize(mask, (og_image.shape[1], og_image.shape[0]))
            logger.info(f"OG Image shape: {og_image.shape}, Mask shape: {mask.shape}")
            binary_mask = (mask > 0.5).astype(np.uint8)
            
            if result.boxes is not None and i < len(result.boxes):
                cls_id = int(result.boxes.cls[i].item())
                cls_name = result.names[cls_id].lower()
                cls_name = NAME_MAP.get(cls_name, cls_name)
            else:
                cls_name = "unknown"
            
            props = extract_region_properties(
                binary_mask, 
                og_image_rgb if 'og_image_rgb' in locals() else og_image,
                image_name,
                cls_name
            )
            
            region_props.extend(props)
    return result, class_counts, region_props

def process_image(image_path, config, show_images=True, image_container=None):
    """Process a single image and return the class counts and region properties"""
    image_name = os.path.basename(image_path)
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        results = st.session_state.yolo_model.predict(image, save=True, conf=0.5)
        
        _, class_counts, region_props = process_yolo_results(
            results, image, image_name, show_images, image_container
        )
        
        return class_counts, region_props
    except Exception as e:
        logger.error(f"Error processing {image_name}: {e}")
        error_counts = {'image_name': image_name, 'error': str(e)}
        for label in LABELS:
            error_counts[label] = 0
        error_counts['total'] = 0
        return error_counts, []

def config_sidebar():
    """Sidebar for configuration"""
    st.sidebar.header("Project Actions")

    # Add model selection
    selected_model = st.sidebar.selectbox(
        "Select YOLO model size",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
        help="nano: fastest but less accurate, medium: slowest but most accurate"
    )

    if "model" not in st.session_state:
        st.session_state.model = selected_model
        st.session_state.yolo_model = YOLO(MODEL_OPTIONS[selected_model])
    
    if st.session_state.model != selected_model:
        st.session_state.model = selected_model
        st.session_state.yolo_model = YOLO(MODEL_OPTIONS[selected_model])

    all_configs = CONFIG_MANAGER.get_all_configs()
    if all_configs.empty:
        selected_config = "default project"
        config = DEFAULT_CONFIG
        st.session_state.config_name = selected_config
        st.session_state["config"] = config
        return config

    config_options = list(all_configs["project_name"].unique())
    selected_config = st.sidebar.selectbox(
        "Select a project",
        config_options,
        index=0,
        key="selected_config",
        on_change=on_config_select,
    )

    if selected_config:
        uuid = CONFIG_MANAGER.get_uuid_by_project_name(selected_config)
        config = CONFIG_MANAGER.get_config_by_uuid(uuid)
        if config:
            st.session_state.config_name = selected_config
            st.session_state["config"] = config
            st.session_state.project_id = uuid
        else:
            st.sidebar.error("No configuration found")
    return config

@st.cache_data
def convert_df(df):
    return df.to_csv(index=False).encode("utf-8")

def batch_process_images(image_files, config, show_images=True):
    """Process multiple images and return summary dataframes"""
    st.write(f"Found {len(image_files)} images. Processing...")
    
    progress_bar = st.progress(0)
    all_class_counts = []
    all_region_props = []
    
    details_container = st.expander("Processing Details", expanded=False)
    
    if show_images:
        st.write("## Image Processing Results")
        image_container = st.container()
    else:
        image_container = None
    
    for i, image_path in enumerate(image_files):
        image_name = os.path.basename(image_path)
        
        with details_container:
            st.write(f"Processing image {i+1}/{len(image_files)}: {image_name}")
        
        class_counts, region_props = process_image(
            image_path, config, show_images, image_container
        )
        all_class_counts.append(class_counts)
        all_region_props.extend(region_props)
        
        progress_bar.progress((i + 1) / len(image_files))
    
    summary_df = pd.DataFrame(all_class_counts)
    
    # Ensure all label columns exist with default value 0
    for label in LABELS:
        if label not in summary_df.columns:
            summary_df[label] = 0
    
    # Calculate total for each row
    summary_df['total'] = summary_df[LABELS].sum(axis=1)
    
    # Reorder columns
    cols = ['image_name'] + LABELS + ['total']
    summary_df = summary_df[cols]
    
    # Add totals row
    totals_row = pd.DataFrame({
        'image_name': ['Total'],
        **{col: [summary_df[col].sum()] for col in LABELS + ['total']}
    })
    summary_df = pd.concat([summary_df, totals_row], ignore_index=True)
    
    # Convert counts to integers
    for col in LABELS + ['total']:
        summary_df[col] = summary_df[col].fillna(0).astype(int)
    
    region_props_df = pd.DataFrame(all_region_props) if all_region_props else pd.DataFrame()
    
    if not region_props_df.empty and 'image_name' in region_props_df.columns:
        cols = ['image_name']
        for col in region_props_df.columns:
            if col != 'image_name':
                cols.append(col)
        region_props_df = region_props_df[cols]
    
    return summary_df, region_props_df

def display_upload_tab():
    """Display the upload tab content"""
    st.write("Upload multiple images to process with YOLO.")
    
    show_images = st.checkbox(
        "Show images during processing", 
        value=True, 
        help="Enable to see each image as it's processed. This may slow down processing."
    )
    
    uploaded_files = st.file_uploader(
        "Upload multiple image files", 
        type=["jpg", "jpeg", "png", "tif", "tiff"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        process_button = st.button("Process Images")
        
        if process_button:
            with tempfile.TemporaryDirectory() as tmp_dir:
                image_files = []
                
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(tmp_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getvalue())
                    image_files.append(file_path)
                
                summary_df, region_props_df = batch_process_images(
                    image_files, st.session_state.config, show_images
                )
                
                st.session_state.class_counts_summary = summary_df
                st.session_state.region_props = region_props_df
                
                st.success("Processing complete! View results in the Results tab.")

def display_results_tab():
    """Display the results tab content"""
    if st.session_state.class_counts_summary is not None:
        summary_df = st.session_state.class_counts_summary
        region_props_df = st.session_state.region_props
        
        st.write("## Detection Summary")
        st.dataframe(summary_df)
        
        st.download_button(
            "Download detection summary as CSV",
            data=convert_df(summary_df),
            file_name="detection_summary.csv",
            mime="text/csv",
        )
        
        if region_props_df is not None and not region_props_df.empty:
            st.write("## Region Properties")
            
            if 'class' in region_props_df.columns:
                classes = ['All'] + sorted(region_props_df['class'].unique().tolist())
                selected_class = st.selectbox("Filter by class:", classes)
                
                filtered_df = region_props_df[region_props_df['class'] == selected_class] if selected_class != 'All' else region_props_df
            else:
                filtered_df = region_props_df
            
            st.dataframe(filtered_df)
            
            st.download_button(
                "Download region properties as CSV",
                data=convert_df(region_props_df),
                file_name="region_properties.csv",
                mime="text/csv",
                key="download_region_props"
            )
    else:
        st.info("Upload and process images in the Upload tab to see results here.")

def display_visualization_tab():
    """Display the visualization tab content"""
    if st.session_state.class_counts_summary is not None:
        summary_df = st.session_state.class_counts_summary
        summary_df = summary_df[summary_df['image_name'] != 'Total']
        region_props_df = st.session_state.region_props
        
        col1, col2 = st.columns(2)
        
        with col1:
            if len(summary_df) > 0 and not summary_df.empty:
                st.write("### Class Distribution")
                
                available_labels = [label for label in LABELS if label in summary_df.columns]
                
                if available_labels:
                    plot_data = summary_df[available_labels]
                    
                    if not plot_data.empty and plot_data.shape[1] > 0:
                        # Total counts across all images
                        class_totals = plot_data.sum()
                        fig = px.bar(
                            x=class_totals.index, 
                            y=class_totals.values,
                            labels={'x': 'Class', 'y': 'Count'},
                            title='Total Detections by Class'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Per-image distribution
                        fig_per_image = px.bar(
                            summary_df,
                            x='image_name',
                            y=available_labels,
                            title='Detections per Image',
                            labels={'value': 'Count', 'variable': 'Class'},
                            barmode='group'
                        )
                        st.plotly_chart(fig_per_image, use_container_width=True)
        
        with col2:
            if region_props_df is not None and not region_props_df.empty and 'class' in region_props_df.columns:
                st.write("### Average Properties")
                
                numeric_cols = region_props_df.select_dtypes(include=np.number).columns.tolist()
                if 'region_id' in numeric_cols:
                    numeric_cols.remove('region_id')
                
                if numeric_cols:
                    avg_by_class = region_props_df.groupby('class')[numeric_cols].mean().reset_index()
                    
                    selected_prop = st.selectbox(
                        "Select property:", 
                        options=numeric_cols,
                        index=0 if 'area' in numeric_cols else 0
                    )
                    
                    # Box plot of selected property
                    fig_box = px.box(
                        region_props_df,
                        x='class',
                        y=selected_prop,
                        title=f'Distribution of {selected_prop} by Class',
                        points="all"
                    )
                    st.plotly_chart(fig_box, use_container_width=True)
                    
                    # Scatter plot of two properties
                    if len(numeric_cols) > 1:
                        second_prop = st.selectbox(
                            "Select second property for correlation:",
                            options=[col for col in numeric_cols if col != selected_prop],
                            index=0
                        )
                        
                        fig_scatter = px.scatter(
                            region_props_df,
                            x=selected_prop,
                            y=second_prop,
                            color='class',
                            title=f'Correlation: {selected_prop} vs {second_prop}',
                            trendline="ols"
                        )
                        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Summary statistics
        st.write("### Summary Statistics")
        if not summary_df.empty:
            total_objects = summary_df['total'].sum()
            avg_objects_per_image = summary_df['total'].mean()
            
            stats_col1, stats_col2, stats_col3 = st.columns(3)
            with stats_col1:
                st.metric("Total Objects Detected", f"{total_objects:,}")
            with stats_col2:
                st.metric("Average Objects per Image", f"{avg_objects_per_image:.1f}")
            with stats_col3:
                st.metric("Images Processed", f"{len(summary_df):,}")
            
            # Class distribution percentages
            class_percentages = {
                label: (summary_df[label].sum() / total_objects * 100) 
                for label in LABELS if label in summary_df.columns
            }
            
            st.write("#### Class Distribution Percentages")
            fig_pie = px.pie(
                values=list(class_percentages.values()),
                names=list(class_percentages.keys()),
                title="Distribution of Object Classes"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Upload and process images in the Upload tab to see visualizations here.")

def multi_file_upload_view(config):
    """View for processing multiple images"""
    st.title("Batch Image Processing")
    
    tab1, tab2, tab3 = st.tabs(["Upload", "Results", "Visualization"])
    
    with tab1:
        display_upload_tab()
    
    with tab2:
        display_results_tab()
    
    with tab3:
        display_visualization_tab()

def yolo_bulk():
    """Main function to run the Streamlit app"""
    config = config_sidebar()
    st.session_state.config = config

    render_config_sidebar_ui()

    project_id = st.session_state.project_id
    config = st.session_state.config
    st.title(f"Project: {st.session_state.config_name}")
    
    if config is None:
        st.error("No configuration found")
    elif config is not None and project_id is not None:
        multi_file_upload_view(config)
    return None

if __name__ == "__main__":
    yolo_bulk()