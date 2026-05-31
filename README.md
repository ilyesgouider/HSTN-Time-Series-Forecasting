# HSTN: Hybrid Seasonal-Trend Network

## Overview
HSTN (Hybrid Seasonal-Trend Network) is a deep learning architecture designed for long-term time-series forecasting. The model combines seasonal-trend decomposition, Selective State Space Modeling (SSM), and multi-scale convolutional learning to capture both global temporal dependencies and local temporal patterns efficiently.

## Architecture
The structural design of the model is illustrated below:

![Model Architecture](figures/architecture.png)

## Features
* **RevIN Normalization:** Reduces distribution shifts by normalizing data channel-by-channel before processing.
* **Seasonal-Trend Decomposition:** Decouples macro-level trends from high-frequency structural seasonal fluctuations.
* **Selective SSM:** Acts as a long-term historian to capture long-range contextual relationships.
* **Multi-Scale CNN:** Acts as a local watchman using deep multi-scale convolutions to isolate immediate geometric patterns.
* **Dynamic Trust Fusion:** Computes runtime input-dependent probabilities to dynamically balance and fuse seasonal and trend branches.

## Datasets
* ETTm1
* ETTm2
* ETTh1
* ETTh2
* Weather
* Electricity
* Exchange

## Installation
Set up your virtual environment and install the required dependencies:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Training
To train the model, run the execution script from your terminal. By default, the model assumes a forecasting horizon (--output_len) of 96.

You can copy and paste any of these 7 script examples directly into your terminal to start an experiment. If you want to change the forecasting horizon, simply change 96 to your choice (e.g., 192, 336, 720).

python train.py --dataset exchange --output_len 96
python train.py --dataset weather --output_len 96
python train.py --dataset electricity --output_len 96
python train.py --dataset ETTm1 --output_len 96
python train.py --dataset ETTm2 --output_len 96
python train.py --dataset ETTh1 --output_len 96
python train.py --dataset ETTh2 --output_len 96

