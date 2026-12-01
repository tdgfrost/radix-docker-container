# Code for building and running the RADIX ML Docker containers

This repository contains two separate Docker container configurations for use within the TRE. It includes executable scripts for building the containers (before uploading to the TRE), and running the containers (once inside the TRE).

1. **Training / Notebook Container (`radix-container-amd64`)** — defined at the repository root (`Dockerfile`, `pixi.toml`).
   - This container is used for the training/evaluation notebook code.
   - To build the image, run `sh build_docker.sh`. This will build and automatically compress the image into a local file called `radix-container-amd64.tar.gz`.
   - Upload this image and the `run_notebook.sh` file into the TRE. Once uploaded, run `sh run_notebook.sh` to run the Jupyter notebook.
   - (Optional) You can also upload and run `sh run_container.sh` to open an interactive shell directly inside the container.

3. **Interactive Model Dashboard Container (`radix-dashboard-amd64`)** — defined in `./dashboard` (`dashboard/Dockerfile`, `dashboard/pixi.toml`, `dashboard/app.py`).
   - There is a separate docker container specifically for running the inference dashboard.
   - To build the image, run `sh build_dashboard.sh`, which will build and compress the image into a local file called `radix-dashboard-amd64.tar.gz`.
   - Upload this image and the `sh run_dashboard.sh` file into the TRE. Once uploaded, run `sh run_dashboard.sh` to run the dashboard.

**N.B.** Within the TRE, you must have the following file structure in your home directory:

```text
.
├── radix-container-amd64.tar.gz
├── radix-dashboard-amd64.tar.gz
├── run_dashboard.sh
├── run_notebook.sh
└── experiments/
    ├── data/
    │   ├── RadixModel-deid-20261016_1028.parquet
    │   ├── RadixModel-deid-20261016_1028_X_test.parquet
    │   ├── RadixModel-deid-20261016_1028_y_test.parquet
    │   ├── RadixModel-deid-20261016_1028_X_train.parquet
    │   └── RadixModel-deid-20261016_1028_y_train.parquet
    ├── metadata/
    │   └── selected_features.json
    ├── models/
    │   ├── xgb_model0.ubj
    │   ├── xgb_model1.ubj
    │   ├── xgb_model2.ubj
    │   ├── xgb_model3.ubj
    │   └── xgb_model4.ubj
    ├── radix-notebook.ipynb
    └── radix-evaluation-notebook.ipynb
```
