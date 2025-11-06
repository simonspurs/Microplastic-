import streamlit as st
from main import (
    filter_map,
    threshold_map,
)

from view import SQLiteOperations, ConfigManager
from loguru import logger

SQLITE_OPS = SQLiteOperations("database.db")
CONFIG_MANAGER = ConfigManager(SQLITE_OPS)


# Initial configuration
DEFAULT_CONFIG = {
    "pixels_to_um": 5.03,
    "threshold_func": "Sauvola",
    "filter_func": "Gaussian",
    "opening": {"no_opening": False, "kernel_size": 3, "iteration": 2},
    "dilate": {"kernel_size": 3, "iteration": 5},
    "distance_mask_size": 3,  # 3 or 5 or 0
}

# Define the available options for threshold and filter functions
THRESHOLD_OPTIONS = list(threshold_map.keys()) 
FILTER_OPTIONS = list(filter_map.keys())



# Function to reset the form
def reset_form():
    st.session_state.setting_name = ""
    st.session_state.settings = {}
    st.session_state.new_setting = True


# Function to handle configuration selection
def on_config_select():
    st.session_state.new_setting = False


def render_config_ui(default_config):
    st.header("Configuration Settings")

    config = {}

    config["pixels_to_um"] = st.number_input(
        "Pixels to μm", 
        value=default_config["pixels_to_um"],
        min_value=0.01,
        format="%.2f"
    )

    config["threshold_func"] = st.selectbox(
        "Threshold Function",
        options=THRESHOLD_OPTIONS,
        index=THRESHOLD_OPTIONS.index(default_config["threshold_func"])
    )

    config["filter_func"] = st.selectbox(
        "Filter Function",
        options=FILTER_OPTIONS,
        index=FILTER_OPTIONS.index(default_config["filter_func"])
    )

    st.subheader("Opening Settings")
    config["opening"] = {}
    config["opening"]["no_opening"] = st.checkbox(
        "Don't Apply Opening",
        value=default_config["opening"]["no_opening"]
    )
    
    # Always include kernel_size and iteration, but disable if no_opening is True
    col1, col2 = st.columns(2)
    with col1:
        config["opening"]["kernel_size"] = st.slider(
            "Opening Kernel Size",
            min_value=1,
            max_value=10,
            value=default_config["opening"]["kernel_size"],
            disabled=config["opening"]["no_opening"]
        )
    with col2:
        config["opening"]["iteration"] = st.slider(
            "Opening Iteration",
            min_value=1,
            max_value=10,
            value=default_config["opening"]["iteration"],
            disabled=config["opening"]["no_opening"]
        )

    st.subheader("Dilation Settings")
    config["dilate"] = {}
    col1, col2 = st.columns(2)
    with col1:
        config["dilate"]["kernel_size"] = st.slider(
            "Dilation Kernel Size",
            min_value=1,
            max_value=10,
            value=default_config["dilate"]["kernel_size"]
        )
    with col2:
        config["dilate"]["iteration"] = st.slider(
            "Dilation Iteration",
            min_value=1,
            max_value=10,
            value=default_config["dilate"]["iteration"]
        )

    config["distance_mask_size"] = st.selectbox(
        "Distance Mask Size",
        options=[0, 3, 5],
        index=[0, 3, 5].index(default_config["distance_mask_size"])
    )

    return config

def save_the_config(config_name, config_value):
    if config_name and config_value:
        uuid = CONFIG_MANAGER.get_uuid_by_project_name(config_name)
        if uuid:
            existing_config = CONFIG_MANAGER.get_config_by_uuid(uuid)
        else: 
            existing_config = None
        if existing_config:
            success, error = CONFIG_MANAGER.update_config(uuid, config=config_value)
            if error:
                logger.info(error)
                st.error(error)
            else:
                st.success(f"Configuration '{config_name}' updated successfully!")
                st.session_state.new_setting = False
                st.rerun()
        else:
            success, error = CONFIG_MANAGER.save_config(config_name, config_value)
            if error:
                st.error(error)
            else:
                st.success(f"Configuration '{config_name}' saved successfully!")
                st.session_state.new_setting = False
                st.rerun()
    else:
        st.error("Please enter both configuration name and value.")



@st.dialog("Confirm your Settings", width="large")
def confirm_save(config_name, config_value):
    st.write(f"Configuration Name: {config_name}")
    st.json(config_value)
    if st.button("Confirm"):
        save_the_config(config_name, config_value)
        # st.rerun()

def settings():

    # Initialize session state variables
    if "new_setting" not in st.session_state:
        st.session_state.new_setting = False

    if "setting_name" not in st.session_state:
        st.session_state.setting_name = "" 
    # Main  app area
    st.header("Create or Update Configuration")
    # Option to create a new configuration
    if st.button("Create New Project"):
        reset_form()

    all_configs = CONFIG_MANAGER.get_all_configs()
    if all_configs.empty:
        config_options = [""] 
    else:
        config_options = [""] + list(all_configs["project_name"].unique())

    selected_config = st.sidebar.selectbox(
        "Select a project",
        config_options,
        index=0,
        key="selected_config",
        on_change=on_config_select,
    )

    if selected_config and not st.session_state.new_config_created:
        uuid = CONFIG_MANAGER.get_uuid_by_project_name(selected_config)
        config = CONFIG_MANAGER.get_config_by_uuid(uuid)
        st.session_state.setting_name = selected_config
    else:
        config = DEFAULT_CONFIG

    # config_name = st.text_input("Configuration Name", key="config_name")
    config_name = st.text_input("Configuration Name", value=st.session_state.setting_name, key="setting_name")

    config_value = render_config_ui(config)

    if st.button("Save Configuration"):
        confirm_save(config_name=config_name, config_value=config_value)

    # Display all configurations
    st.header("All Configurations")
    st.dataframe(CONFIG_MANAGER.get_all_configs())  # Fetch the latest data

    
if __name__ == "__main__":
    settings()