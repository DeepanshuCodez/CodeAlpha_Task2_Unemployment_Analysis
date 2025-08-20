import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.seasonal import STL


sns.set(style="whitegrid", context="talk")
plt.rcParams["figure.autolayout"] = True


@dataclass
class CovidWindows:
	covid_start: pd.Timestamp
	covid_end: pd.Timestamp
	pre_start: pd.Timestamp
	pre_end: pd.Timestamp
	post_start: pd.Timestamp


def load_unemployment_data(csv_path: Path) -> pd.DataFrame:
	"""Load and clean unemployment data from a CSV file.

	Expected columns: observation_date, UNRATE
	"""
	df = pd.read_csv(csv_path)
	if "observation_date" not in df.columns or "UNRATE" not in df.columns:
		raise ValueError("CSV must contain 'observation_date' and 'UNRATE' columns")

	df = (
		df.rename(columns={"observation_date": "date", "UNRATE": "unemployment_rate"})
		.assign(date=lambda d: pd.to_datetime(d["date"], errors="coerce"))
		.dropna(subset=["date", "unemployment_rate"])  # robust to any bad rows
		.sort_values("date")
		.reset_index(drop=True)
	)

	# Ensure monthly frequency; if there are gaps, we forward fill to keep continuity for plots
	df = df.set_index("date").asfreq("MS")
	df["unemployment_rate"] = df["unemployment_rate"].interpolate(method="linear")
	df = df.reset_index()

	return df


def add_time_features(df: pd.DataFrame, windows: CovidWindows) -> pd.DataFrame:
	"""Add calendar and change features to the time series."""
	df = df.copy()
	df["year"] = df["date"].dt.year
	df["month"] = df["date"].dt.month
	df["month_name"] = df["date"].dt.strftime("%b")
	df["quarter"] = df["date"].dt.to_period("Q").astype(str)
	df["rolling_12m"] = df["unemployment_rate"].rolling(window=12, min_periods=1).mean()
	df["mom_change_pct"] = df["unemployment_rate"].pct_change() * 100.0
	df["yoy_change_pct"] = df["unemployment_rate"].pct_change(12) * 100.0

	# Covid flags
	df["is_covid"] = (df["date"] >= windows.covid_start) & (df["date"] <= windows.covid_end)
	df["is_pre_covid"] = (df["date"] >= windows.pre_start) & (df["date"] <= windows.pre_end)
	df["is_post_covid"] = df["date"] >= windows.post_start

	return df


def compute_summary_stats(df: pd.DataFrame, windows: CovidWindows) -> Dict[str, object]:
	"""Compute key metrics, including COVID impact."""
	overall_mean = df["unemployment_rate"].mean()
	overall_std = df["unemployment_rate"].std()
	peak_idx = df["unemployment_rate"].idxmax()
	peak_date = pd.to_datetime(df.loc[peak_idx, "date"]).date()
	peak_val = float(df.loc[peak_idx, "unemployment_rate"])

	# Windowed means
	pre = df.loc[(df["date"] >= windows.pre_start) & (df["date"] <= windows.pre_end), "unemployment_rate"].dropna()
	covid = df.loc[(df["date"] >= windows.covid_start) & (df["date"] <= windows.covid_end), "unemployment_rate"].dropna()
	post = df.loc[df["date"] >= windows.post_start, "unemployment_rate"].dropna()

	# Welch's t-test between pre-covid and covid periods
	if len(pre) > 1 and len(covid) > 1:
		t_stat, p_val = stats.ttest_ind(pre, covid, equal_var=False)
	else:
		t_stat, p_val = np.nan, np.nan

	# Monthly seasonality: which month tends to be highest/lowest
	month_avg = df.groupby("month", as_index=False)["unemployment_rate"].mean()
	max_month = int(month_avg.loc[month_avg["unemployment_rate"].idxmax(), "month"])
	min_month = int(month_avg.loc[month_avg["unemployment_rate"].idxmin(), "month"])

	return {
		"overall_mean": float(overall_mean),
		"overall_std": float(overall_std),
		"peak_date": str(peak_date),
		"peak_rate": float(peak_val),
		"pre_mean": float(pre.mean()) if len(pre) else np.nan,
		"covid_mean": float(covid.mean()) if len(covid) else np.nan,
		"post_mean": float(post.mean()) if len(post) else np.nan,
		"ttest_t": float(t_stat) if not np.isnan(t_stat) else None,
		"ttest_p": float(p_val) if not np.isnan(p_val) else None,
		"max_month": max_month,
		"min_month": min_month,
	}


def _ensure_out_dir(out_dir: Path) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)


def plot_time_series(df: pd.DataFrame, windows: CovidWindows, out_dir: Path) -> Path:
	_ensure_out_dir(out_dir)
	fig, ax = plt.subplots(figsize=(14, 6))
	ax.plot(df["date"], df["unemployment_rate"], label="Unemployment rate (%)", color="#136f63")
	ax.plot(df["date"], df["rolling_12m"], label="12-month MA", color="#ef476f", linewidth=2)

	# Shade COVID period
	ax.axvspan(windows.covid_start, windows.covid_end, color="#ffd166", alpha=0.3, label="COVID-19 period")

	ax.set_title("US Unemployment Rate — Monthly")
	ax.set_ylabel("Percent")
	ax.set_xlabel("Date")
	ax.legend(loc="upper right")
	ax.grid(True, alpha=0.3)

	out_path = out_dir / "timeseries_with_ma.png"
	fig.savefig(out_path, dpi=200)
	plt.close(fig)
	return out_path


def plot_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
	_ensure_out_dir(out_dir)
	pivot = df.pivot_table(index="year", columns="month", values="unemployment_rate", aggfunc="mean")
	# Order months Jan..Dec
	pivot = pivot.reindex(columns=list(range(1, 13)))

	fig, ax = plt.subplots(figsize=(14, 8))
	sns.heatmap(pivot, cmap="YlGnBu", ax=ax, cbar_kws={"label": "Unemployment rate (%)"})
	ax.set_title("Average Unemployment Rate by Year and Month")
	ax.set_xlabel("Month")
	ax.set_ylabel("Year")

	out_path = out_dir / "year_month_heatmap.png"
	fig.savefig(out_path, dpi=200)
	plt.close(fig)
	return out_path


def plot_yoy_change(df: pd.DataFrame, out_dir: Path) -> Path:
	_ensure_out_dir(out_dir)
	fig, ax = plt.subplots(figsize=(14, 6))
	mask = df["yoy_change_pct"].notna()
	ax.plot(df.loc[mask, "date"], df.loc[mask, "yoy_change_pct"], color="#073b4c")
	ax.axhline(0, color="black", linewidth=1)
	ax.set_title("Year-over-Year Change in Unemployment Rate")
	ax.set_ylabel("Change (percentage points)")
	ax.set_xlabel("Date")

	out_path = out_dir / "yoy_change.png"
	fig.savefig(out_path, dpi=200)
	plt.close(fig)
	return out_path


def plot_seasonal_decomposition(df: pd.DataFrame, out_dir: Path) -> Path:
	_ensure_out_dir(out_dir)
	series = df.set_index("date")["unemployment_rate"].asfreq("MS").dropna()
	# Use last ~30 years for a focused view
	if len(series) > 360:
		series = series.iloc[-360:]
	stl = STL(series, period=12, robust=True)
	res = stl.fit()

	fig = res.plot()
	fig.suptitle("STL Decomposition of Unemployment Rate (last 30 years)")
	out_path = out_dir / "stl_decomposition.png"
	fig.savefig(out_path, dpi=200)
	plt.close(fig)
	return out_path


def save_featured_csv(df: pd.DataFrame, out_dir: Path) -> Path:
	_ensure_out_dir(out_dir)
	out_path = out_dir / "unemployment_features.csv"
	df.to_csv(out_path, index=False)
	return out_path


def generate_markdown_report(stats_dict: Dict[str, object], out_dir: Path, images: Dict[str, Path], coverage: Tuple[pd.Timestamp, pd.Timestamp]) -> Path:
	_ensure_out_dir(out_dir)
	start, end = coverage
	lines = []
	lines.append("# Unemployment Analysis — Task 2 (CodeAlpha)\n")
	lines.append(f"Data coverage: {start.date()} to {end.date()}\n")
	lines.append("\n## Key Insights\n")
	lines.append(f"- Overall average unemployment rate: {stats_dict['overall_mean']:.2f}% (σ={stats_dict['overall_std']:.2f})\n")
	lines.append(f"- Peak unemployment: {stats_dict['peak_rate']:.1f}% on {stats_dict['peak_date']}\n")
	lines.append(
		f"- Pre-COVID mean (2015-2019): {stats_dict['pre_mean']:.2f}% | COVID period mean (2020-03 to 2021-12): {stats_dict['covid_mean']:.2f}% | Post-COVID mean (>=2022): {stats_dict['post_mean']:.2f}%\n"
	)
	if stats_dict.get("ttest_p") is not None:
		lines.append(f"- Difference between pre-COVID and COVID means is statistically significant (Welch t-test p={stats_dict['ttest_p']:.3g}).\n")
	else:
		lines.append("- Sample sizes were insufficient for a statistical test.\n")
	lines.append(f"- Highest average month (seasonality): {stats_dict['max_month']:02d}; Lowest: {stats_dict['min_month']:02d}.\n")

	lines.append("\n## Visualizations\n")
	for title, path in images.items():
		lines.append(f"- {title}: ./{path.as_posix()}\n")

	out_path = out_dir / "unemployment_report.md"
	out_path.write_text("\n".join(lines), encoding="utf-8")
	return out_path


def build_windows(df: pd.DataFrame) -> CovidWindows:
	covid_start = pd.Timestamp("2020-03-01")
	covid_end = pd.Timestamp("2021-12-01")
	pre_start = pd.Timestamp("2015-01-01")
	pre_end = pd.Timestamp("2019-12-01")
	post_start = pd.Timestamp("2022-01-01")
	return CovidWindows(covid_start, covid_end, pre_start, pre_end, post_start)


def main(data_path: str = "data/unemployment.csv", out_dir: str = "outputs") -> None:
	csv_path = Path(data_path)
	out_path = Path(out_dir)
	out_path.mkdir(parents=True, exist_ok=True)

	df = load_unemployment_data(csv_path)
	windows = build_windows(df)
	df = add_time_features(df, windows)

	# Save enriched data
	save_featured_csv(df, out_path)

	# Compute stats
	stats_dict = compute_summary_stats(df, windows)

	# Plots
	images = {}
	images["Time series with 12-month MA"] = plot_time_series(df, windows, out_path)
	images["Year-Month heatmap"] = plot_heatmap(df, out_path)
	images["YoY change"] = plot_yoy_change(df, out_path)
	images["STL decomposition"] = plot_seasonal_decomposition(df, out_path)

	# Report
	coverage = (df["date"].min(), df["date"].max())
	generate_markdown_report(stats_dict, out_path, images, coverage)

	print("Analysis complete. Outputs written to:")
	for name, p in images.items():
		print(f" - {name}: {p}")
	print(f" - features CSV: {out_path / 'unemployment_features.csv'}")
	print(f" - report: {out_path / 'unemployment_report.md'}")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Unemployment Analysis — CodeAlpha Task 2")
	parser.add_argument("--data", default="data/unemployment.csv", help="Path to unemployment CSV")
	parser.add_argument("--out", default="outputs", help="Directory to write outputs")
	args = parser.parse_args()
	main(args.data, args.out) 