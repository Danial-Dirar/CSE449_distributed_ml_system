# Distributed Temperature Prediction ML Project

This project implements a resource-aware distributed machine learning system for temperature prediction using historical data from GodaGari–Amtoli. It uses a master-worker architecture to train regression models collaboratively across multiple nodes.

## Project Structure

```
.gitignore
GodaGari-Amtoli.csv
heatmap.png
heatmap.py
master.py
requirements.txt
worker.py
data/
    GodaGari(Amtoli).csv
models/
    temperature_model_*.pkl
plots/
    model_evaluation_*.png
utils/
```

## Features

- **Master Node (`master.py`)**:

  - Loads and preprocesses temperature data
  - Manages worker connections and resource monitoring
  - Distributes training data based on worker capacity
  - Aggregates models and evaluates performance
  - Generates visualizations

- **Worker Node (`worker.py`)**:

  - Connects to master and reports system resources
  - Receives training data and trains selected regression models
  - Sends model updates and resource stats to master

- **Data Preprocessing**:

  - Handles multi-level CSV headers and temperature formats (e.g., `46'30''`)
  - Computes monthly averages and trend features

- **Visualization (`heatmap.py`)**:
  - Generates a correlation heatmap of monthly temperatures

## Getting Started

### 1. Install Dependencies

```sh
pip install -r requirements.txt
```

### 2. Prepare Data

Ensure `GodaGari-Amtoli.csv` or `data/GodaGari(Amtoli).csv` is present in the project directory.

### 3. Run the Master Node

```sh
python master.py
```

- Configure host, port, and dataset path when prompted.

### 4. Run Worker Nodes (on same or different machines)

```sh
python worker.py
```

- Enter master host/port and select model type when prompted.

### 5. Generate Heatmap

```sh
python heatmap.py
```

- Produces `heatmap.png` showing monthly temperature correlations.

## Output

- Trained models saved in `models/`
- Evaluation plots saved in `plots/`
- Heatmap saved as `heatmap.png`

## Notes

- The system automatically distributes data and aggregates models based on worker resources.
- Supports Random Forest, Linear Regression, and SVM regression models.
- Handles noisy temperature formats and missing data robustly.

## License

This project is for
