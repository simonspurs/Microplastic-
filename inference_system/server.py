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
from yolo_analyzer import yolo_main
from bulk_yolo import yolo_bulk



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
st.session_state.active_tab = "Upload"
st.session_state.processing_complete = False
if "class_counts_summary" not in st.session_state:
    st.session_state.class_counts_summary = None
if "region_props" not in st.session_state:
    st.session_state.region_props = None


@st.dialog("Update confirmation", width="large")
def confirm_update(config_name, config_value):
    st.write(f"Configuration Name: {config_name}")
    st.json(config_value)
    if st.button("Confirm"):
        save_the_config(config_name, config_value)
        # st.rerun()

def render_config_sidebar_ui():
    st.sidebar.header("Configuration Settings")

    config = st.session_state.get("config", {})

    config["pixels_to_um"] = st.sidebar.number_input(
        "Pixels to μm",
        value=config.get("pixels_to_um", 5.03),
        min_value=0.01,
        format="%.2f",
    )

    config["threshold_func"] = st.sidebar.selectbox(
        "Threshold OKay Function",
        options=THRESHOLD_OPTIONS,
        index=THRESHOLD_OPTIONS.index(config.get("threshold_func", "Sauvola")),
    )

    config["filter_func"] = st.sidebar.selectbox(
        "Filter Function",
        options=FILTER_OPTIONS,
        index=FILTER_OPTIONS.index(config.get("filter_func", "None")),
    )

    st.sidebar.subheader("Opening Settings")
    opening_config = config.get("opening", {})
    opening_config["no_opening"] = st.sidebar.checkbox(
        "Don't Apply Opening", value=opening_config.get("no_opening", False)
    )

    col1, col2 = st.sidebar.columns(2)
    with col1:
        opening_config["kernel_size"] = st.slider(
            "Opening Kernel Size",
            min_value=1,
            max_value=10,
            value=opening_config.get("kernel_size", 3),
            disabled=opening_config["no_opening"],
        )
    with col2:
        opening_config["iteration"] = st.slider(
            "Opening Iteration",
            min_value=1,
            max_value=10,
            value=opening_config.get("iteration", 2),
            disabled=opening_config["no_opening"],
        )
    config["opening"] = opening_config

    st.sidebar.subheader("Dilation Settings")
    dilate_config = config.get("dilate", {})
    col1, col2 = st.sidebar.columns(2)
    with col1:
        dilate_config["kernel_size"] = st.slider(
            "Dilation Kernel Size",
            min_value=1,
            max_value=10,
            value=dilate_config.get("kernel_size", 3),
        )
    with col2:
        dilate_config["iteration"] = st.slider(
            "Dilation Iteration",
            min_value=1,
            max_value=10,
            value=dilate_config.get("iteration", 5),
        )
    config["dilate"] = dilate_config

    config["distance_mask_size"] = st.sidebar.selectbox(
        "Distance Mask Size",
        options=[0, 3, 5],
        index=[0, 3, 5].index(config.get("distance_mask_size", 3)),
    )

    if st.sidebar.button("Update the Config"):
        config_name = st.session_state.config_name
        confirm_update(config_name=config_name, config_value=config)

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
    no_opening = config.get("opening", {}).get("no_opening", False)
    if no_opening:
        open_image = thresh_image
        st.warning(f"Opening is not applied, keeping the threshold image same")
    else:
        open_image = apply_opening(thresh_image, config)
        st.image(open_image, caption="Open Image", use_column_width=True)

    sure_bg = get_sure_bg(open_image, config)
    st.image(sure_bg, caption="Sure Background Image", use_column_width=True)

    sure_fg = get_sure_fg(open_image, config)
    st.image(sure_fg, caption="Sure foreground Image", use_column_width=True)

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_bg)
    # ret3, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 10
    markers[unknown == 255] = 0

    # Using Watershed
    markers = cv2.watershed(og_image, markers)
    markers[markers==-1] = 0
    markers = morphology.remove_small_objects(markers)

    labels = measure.label(markers)
    logger.info(labels)
    regions = measure.regionprops(labels, intensity_image=og_image)

    img2 = color.label2rgb(markers, bg_label=0)
    st.image(img2, caption="Watershed Image", use_column_width=True)

    # write filter regions regions logic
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
    st.image(image, caption="Uploaded Image", use_column_width=True)

    st.write("## Analysis")

    bin_image = color.rgb2gray(image)

    filter_func = config.get("filter_func", "None")
    filter_image = None
    if filter_func != "None":
        filter_image = apply_filtering(bin_image, config=config)
    if filter_image is not None:
        st.image(filter_image, caption="Filter Image", use_column_width=True)

    thresh_image = None
    thresh_func = config.get("threshold_func", "None")
    if thresh_func != "None":
        if filter_image is not None:
            thresh_image = apply_thresholding(filter_image, config)
        else:
            thresh_image = apply_thresholding(bin_image, config)

        st.image(thresh_image, caption="Thresh Image", use_column_width=True)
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
        # image = cv2.imread(uploaded_file)
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.open(uploaded_file)
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        # Convert to numpy array
        image = np.array(image)
        # st.image(image, caption="Uploaded Image", use_column_width=True)
        # st.session_state["image"] = image
        df = get_region_measurement_df(image, config)
        st.session_state["df"] = df

    df_view()


def main():

    if "config_name" not in st.session_state:
        st.session_state.config_name = "" 

    config = config_sidebar()
    st.session_state["config"] = config

    render_config_sidebar_ui()


    project_id = st.session_state.get("project_id")
    config = st.session_state.get("config")
    st.title(f"Project: {st.session_state.config_name}")
    st.write(project_id)
    st.write(config)

    # TODO: Load KNN model
    if config is None:
        st.error("No configuration found")
    if config is not None and project_id is not None:
        image_view(config)


if __name__ == "__main__":
    pages = [
        st.Page(main, title="Analyzer"),
        st.Page(settings, title="Project Settings"),
        st.Page(yolo_main, title="YOLO Analyzer"),
        st.Page(yolo_bulk, title="Bulk YOLO Analyzer"),
    ]

    pg = st.navigation(pages)
    pg.run()
