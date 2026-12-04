# Diabetes Education Explorer

BRFSS 2023 analysis of diabetes self-management education recency
by time since diagnosis.

Author: lewiswong

# Diabetes Education Explorer

BRFSS 2023 analysis of diabetes self-management education recency
by time since diagnosis.

## Project Overview
This project investigates whether estimated time since diabetes diagnosis is associated with how recently adults report receiving diabetes self-management education (DSMES). It includes a data cleaning pipeline and an interactive Streamlit dashboard.

## How to Run the Project
1. Ensure the raw BRFSS 2023 data file (`LLCP2023.XPT`) is in `data/raw/`.
2. Run the data cleaning script to generate the analytic dataset:
   `python FinalInformatics01.py`
3. Launch the interactive Streamlit dashboard:
   `streamlit run app.py`

## Author
Author: lewiswong