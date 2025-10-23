import streamlit as st
from streamlit_option_menu import option_menu

# Page config
st.set_page_config(
    page_title="Test App",
    page_icon="✅",
    layout="wide"
)

# Test the option menu
with st.sidebar:
    selected = option_menu(
        menu_title="Main Menu",
        options=["Home", "Settings", "About"],
        icons=['house', 'gear', 'info-circle'],
        menu_icon="cast",
        default_index=0,
    )

st.title(f"You are on {selected} page")

if selected == "Home":
    st.write("Welcome to the Home page!")
elif selected == "Settings":
    st.write("This is the Settings page")
elif selected == "About":
    st.write("This is the About page")
