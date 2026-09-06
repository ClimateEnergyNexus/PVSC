# PVSC Climate-Impact Analysis

This repository contains the optimization and visualization code used to evaluate the effects of climate change on photovoltaic-powered charging stations across six cities and multiple climate scenarios.

## Repository structure

```text
code/
├── Figure/
│   ├── figstyle.py
│   ├── Figure2.py
│   ├── Figure3.py
│   ├── Figure4.py
│   ├── Figure5.py
│   └── Figure6.py
└── Model/
    └── station_level_optimization.py
```

## Requirements

- Python 3
- NumPy
- pandas
- Matplotlib
- SciPy
- openpyxl
- Pillow

Install the required packages with:

```bash
pip install numpy pandas matplotlib scipy openpyxl pillow
```

## Contents

- `station_level_optimization.py`: station-level optimization of photovoltaic and battery capacities using L-BFGS-B.
- `Figure2.py`: historical hourly profiles, self-sufficiency, carbon reduction, and economic performance.
- `Figure3.py`: changes in PV capacity factor, climate-driver contributions, charging demand, and extreme-hour frequency.
- `Figure4.py`: climate-induced NPV changes, driver decomposition, and cumulative fleet-level effects.
- `Figure5.py`: changes in self-sufficiency and carbon benefits across cities and climate scenarios.
- `Figure6.py`: sensitivity analysis of electricity prices, PV costs, and battery costs.
- `figstyle.py`: shared figure formatting and export settings.

## Usage

Each figure script accepts input and output paths as command-line arguments. Display the available arguments with:

```bash
python code/Figure/Figure2.py --help
```

Replace `Figure2.py` with the required figure script. Input datasets must follow the column names referenced in each script.

## Data availability

Input datasets are not included in this repository. Data sources, access conditions, and required file structures should be provided with the associated paper or data repository.

## Citation

If you use this code, please cite the associated research article. Citation details will be added after publication.

## License

No license has been assigned yet.
