from skimage import io, color, measure, morphology
import streamlit as st
import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder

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


# Load a pretrained YOLO11n model
MODEL = YOLO("model/plastic.pt")


SQLITE_OPS = SQLiteOperations("database.db")
DF_OPS = DataFrameSQLiteOperations(SQLITE_OPS)
CONFIG_MANAGER = ConfigManager(SQLITE_OPS)

THRESHOLD_OPTIONS = list(threshold_map.keys())

FILTER_OPTIONS = list(filter_map.keys())


# Initial configuration
DEFAULT_CONFIG = {
    "pixels_to_um": 5.03,
    "threshold_func": "Sauvola",
    "filter_func": "Gaussian",
    "opening": {"no_opening": False, "kernel_size": 3, "iteration": 2},
    "dilate": {"kernel_size": 3, "iteration": 5},
    "distance_mask_size": 3,  # 3 or 5 or 0
}

st.session_state.config_name = ""
st.session_state.config = DEFAULT_CONFIG
st.session_state.project_id = None

def render_config_sidebar_ui():
    st.sidebar.header("Configuration Settings")

    config = st.session_state.get("config", {})

    config["pixels_to_um"] = st.sidebar.number_input(
        "Pixels to μm",
        value=config.get("pixels_to_um", 5.03),
        min_value=0.01,
        format="%.2f",
    )
    return config

# Function to handle configuration selection
def on_config_select():
    st.session_state.new_config_created = False

def region_plot(regions, image):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image)
    i = 1

    for region in regions:
        # draw rectangle around segmented coins
        minr, minc, maxr, maxc = region.bbox
        rect = mpatches.Rectangle(
            (minc, minr),
            maxc - minc,
            maxr - minr,
            fill=False,
            edgecolor="red",
            linewidth=2,
        )
        ax.add_patch(rect)
        plt.text(minc, minr, f"{i}")
        i += 1

    ax.set_axis_off()
    plt.tight_layout()
    st.pyplot(fig)

def region_plot_labels(regions, image, labels, config):
    fig = px.imshow(image, )
    fig.update_traces(hoverinfo='skip')  # hover is only for label info
    logger.info(labels)

    pixels_to_um = config.get("pixels_to_um", 5.03)
    max_area = image.shape[0] * image.shape[1] * 0.9
    grain_number = 1
    datas = []
    to_avg_field = ["MinIntensity", "MaxIntensity", "MeanIntensity"] 
    for index in range(1, labels.max()):
        
        region = regions[index]
        # if region.area > max_area:
            # continue

        label_i = regions[index].label
        contour = measure.find_contours(labels == label_i, 0.5)[0]
        y, x = contour.T
        hoverinfo = f"<b>grain: {grain_number}</br><br>"

        region_data = {"grain_number": grain_number, "label": ""}

        for prop in PROPLIST:
            if prop == "Area":
                to_print = (
                    region[prop] * pixels_to_um**2
                )  # Convert pixel square to um square
            elif prop == "orientation":
                to_print = (
                    region[prop] * 57.2958
                )  # Convert to degrees from radians
            elif prop.find("Intensity") < 0:  # Any prop without Intensity in its name
                to_print = region[prop] * pixels_to_um
            else:
                to_print = region[
                    prop
                ]  # R
            hoverinfo += f'<b>{prop}: {to_print}</b><br>'        
            region_data[prop] = to_print
            if prop in to_avg_field:
                avg_prop = np.mean(to_print)
                region_data[f"Avg{prop}"] = avg_prop
                hoverinfo += f'<b>Avg{prop}: {avg_prop}</b><br>'        
    
        region_data = custom_features(region_data)
        grain_number += 1
        datas.append(region_data)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=label_i,
                mode='lines',
                fill='toself',
                showlegend=False,
                hovertemplate=hoverinfo,
                hoveron='points+fills',
            )
        )
    fig.update_layout(autosize=True)
    st.plotly_chart(fig)
    df = pd.DataFrame(datas)
    return df
        

def process_flow(thresh_image, og_image, img, config):
    # Rotation
    markers = None
    labels = None
    results = MODEL.predict(og_image, save=True)
    if results is None:
        st.error("No results found")
        return pd.DataFrame()

    logger.info(len(results))
    result = results[0]
    # logger.info(result)
    logger.info(result.masks)
    # logger.info(result.probs)

    im_bgr = result.plot()  # BGR-order numpy array
    im_rgb = Image.fromarray(im_bgr[..., ::-1])  # RGB-order PIL image
    # img2 = color.label2rgb(markers, bg_label=0)
    st.image(im_rgb, caption="YOLO Output", use_container_width=True)

    # result.show()if results[0].masks is not None:
    if result.masks is None:
        st.error("No masks found")
        return pd.DataFrame

    mask = result.masks.data[0].cpu().numpy()
    mask = cv2.resize(mask, (og_image.shape[1], og_image.shape[0]))
    # Convert mask to binary format
    # binary_mask = (mask > 0.5).astype(np.uint8)
    
    labels = measure.label(mask)
    regions = measure.regionprops(labels, intensity_image=og_image)

    img2 = color.label2rgb(mask, bg_label=0)
    st.image(img2, caption="YOLO Segmentation", use_column_width=True)

    # Get regions
    logger.info(f"Config = {config}")
    df = region_plot_labels(regions=regions, image=og_image, labels=labels, config=config)
    st.success(f"Number of regions found = {df.shape[0]}")

    ## region classification process
    df = classify_regions(df)

    return df


@st.cache_data
def convert_df(df):
    return df.to_csv(index=False).encode("utf-8")


def save_to_db(df):
    logger.info("Saving to database")
    PROJECT_ID = st.session_state.project_id
    table_name = PROJECT_ID.replace("-", "_")
    DF_OPS.update_df_to_table(table_name, df)


def render_df(df):

    if st.button(
        "Update data based on similarity",
        key="update",
    ):
        st.write("Updating data based on similarity")
        PROJECT_ID = st.session_state.project_id
        table_name = PROJECT_ID.replace("-", "_")
        df = process_and_update_measurements(
            DF_OPS, table_name=table_name, new_measurements_df=df, metadata_columns=["grain_number"]
        )

    # Column Filtering
    gb = GridOptionsBuilder.from_dataframe(df)
    gb.configure_column("label", editable=True)
    gridOptions = gb.build()
    output = AgGrid(df, gridOptions=gridOptions)
    df = output["data"]

    st.download_button(
        "Download as csv",
        data=convert_df(df),
        file_name="output.csv",
        mime="application/vnd.ms-excel",
    )

    if st.button(
        "Save the data",
        key="save",
    ):
        save_to_db(df)
        st.write("Data saved to database")


def get_region_measurement_df(image, config):

    st.write("## Analysis")

    bin_image = color.rgb2gray(image)

    filter_func = None 
    filter_image = None
    if filter_image is not None:
        st.image(image, caption="Filter Image", use_column_width=True)

    thresh_image = None
    df = process_flow(thresh_image, og_image=image, img=bin_image, config=config)
    return df


@st.fragment()
def df_view():
    df = st.session_state.get("df")
    if df is not None:
        render_df(df)


def config_sidebar():
    """Sidebar for configuration"""
    st.sidebar.header("Project Actions")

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

def image_view(config):

    st.write("## Upload Image")
    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg", "tif"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        image = image.save("img.jpg")
        image = cv2.imread("img.jpg")
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # if image.mode == 'RGBA':
            # image = image.convert('RGB')

        # Convert to numpy array
        image = np.array(image)
        df = get_region_measurement_df(image, config)

        st.session_state["df"] = df

    df_view()


def yolo_main():
    if "config_name" not in st.session_state:
        st.session_state.config_name = "" 

    config = config_sidebar()
    st.session_state["config"] = config

    render_config_sidebar_ui()

    project_id = st.session_state.get("project_id")
    config = st.session_state.get("config")
    st.title(f"Project: {st.session_state.config_name}")
    st.write(project_id)
    # st.write(config)

    # TODO: Load KNN model
    if config is None:
        st.error("No configuration found")
    if config is not None and project_id is not None:
        image_view(config)
    return None
# 
