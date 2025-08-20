# CodeAlpha — Task 2: Unemployment Analysis with Python

This project analyzes monthly unemployment rates, investigates the impact of COVID-19, identifies seasonal patterns, and produces ready-to-share visuals and a short report.

## How to run

1. Create/activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the analysis script:

```bash
python src/unemployment_analysis.py --data data/unemployment.csv --out outputs
```

Artifacts will be saved in `outputs/`:
- `timeseries_with_ma.png`
- `year_month_heatmap.png`
- `yoy_change.png`
- `stl_decomposition.png`
- `unemployment_features.csv`
- `unemployment_report.md`

## Dataset
- Source: FRED (United States Unemployment Rate). CSV expected columns: `observation_date`, `UNRATE`.

## Notes for write-up
- Briefly mention the spike in 2020 and recovery afterward.
- Highlight statistical comparison: pre-COVID vs COVID means (Welch t-test) and seasonal insights. 