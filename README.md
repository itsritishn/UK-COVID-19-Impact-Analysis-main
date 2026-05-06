# 🦠 UK COVID-19 Impact Analysis

A Python data analysis project examining the impact of COVID-19 across the United Kingdom — England, Scotland, Wales, and Northern Ireland — from March 2020 to December 2023.

---

## 📊 What It Does

- Fetches real COVID-19 data from [Our World in Data](https://ourworldindata.org/coronavirus)
- Cleans and processes daily case, death, and vaccination records
- Calculates 7-day rolling averages and case fatality rates
- Generates static matplotlib charts and an interactive Plotly dashboard
- Saves all outputs to the `results/` folder

---

## 🖼 Sample Output

![Overview Chart](results/overview_chart.png)

---

## 🛠 Tech Stack

- **Python 3.10+**
- **pandas** — data manipulation
- **numpy** — numerical operations
- **matplotlib / seaborn** — static charts
- **plotly** — interactive dashboard
- **requests** — data fetching

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- pip

### Install

```bash
git clone https://github.com/YOUR_USERNAME/UK-COVID-19-Impact-Analysis
cd UK-COVID-19-Impact-Analysis
pip install -r requirements.txt
```

### Run

```bash
python covid_analysis.py
```

### Outputs

| File | Description |
|------|-------------|
| `results/overview_chart.png` | Daily cases, deaths, cumulative totals, CFR |
| `results/comparison_chart.png` | Country-by-country bar comparisons |
| `results/covid_dashboard.html` | Interactive Plotly dashboard |

---

## 📁 Project Structure

```
UK-COVID-19-Impact-Analysis/
├── covid_analysis.py      # Main analysis script (3 classes + main())
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Project metadata
├── results/               # Generated charts and dashboard
└── README.md
```

---

## 🔍 Analysis Breakdown

### Data Collection (`CovidDataCollector`)
Fetches from the Our World in Data COVID-19 dataset. If the network request fails, falls back to procedurally generated sample data that mimics real pandemic waves.

### Processing & Analysis (`CovidAnalyzer`)
- Fills missing values
- Computes 7-day rolling averages per country
- Calculates case fatality rate over time
- Prints a summary report to the terminal

### Visualisation (`CovidVisualizer`)
- **Overview charts** — 4-panel matplotlib figure
- **Comparison charts** — Bar charts per country
- **Interactive dashboard** — Plotly HTML file with hover, zoom, and pan

---

## 📄 License

MIT — use it, remix it, learn from it.

---

*Data sourced from [Our World in Data](https://ourworldindata.org/coronavirus) — free to use under CC BY 4.0.*
