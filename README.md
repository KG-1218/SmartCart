# SmartCart – Customer Segmentation

SmartCart is a machine-learning project that analyzes customer purchasing
behaviour and groups customers into meaningful segments.

## Current project status

This starter repository contains:
- The customer dataset
- Python dependency list
- Dataset verification script
- Streamlit application scaffold
- Model-training entry point

The reusable preprocessing and clustering pipeline, customer predictions,
and dashboard analytics will be added in the next development steps.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install -r requirements.txt
python check_data.py
```

## Run the starter app

```powershell
streamlit run app.py
```

## Dataset

The project expects `smartcart_customers.csv` in the `data/` directory.
