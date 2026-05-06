# UK COVID-19 Impact Analysis
# Data source: Our World in Data (https://ourworldindata.org/coronavirus)

import os
from io import StringIO
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — works without a display
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import warnings
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configure display and warnings
pd.set_option('display.max_columns', None)
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Ensure results directory exists
os.makedirs('results', exist_ok=True)

print("🚀 UK COVID-19 Impact Analysis")
print("=" * 60)

# =====================================================
# 1. DATA COLLECTION
# =====================================================

class CovidDataCollector:
    """
    Fetches COVID-19 data from Our World in Data.
    Falls back to realistic sample data if the request fails.
    """

    def __init__(self):
        # Our World in Data — the correct CSV endpoint
        self.owid_url = "https://covid.ourworldindata.org/data/owid-covid-data.csv"
        self.uk_countries = ['United Kingdom', 'England', 'Scotland', 'Wales', 'Northern Ireland']

    def fetch_covid_data(self):
        """Fetch COVID-19 data from Our World in Data"""
        try:
            print("📊 Fetching COVID-19 data from Our World in Data...")
            # Only load the columns we need to keep memory usage low
            cols = [
                'location', 'date', 'new_cases', 'new_deaths',
                'total_cases', 'total_deaths',
                'people_vaccinated', 'people_fully_vaccinated',
            ]
            urls = [
                os.getenv("OWID_COVID_URL"),
                self.owid_url,
                "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv",
            ]
            urls = [u for u in urls if u]

            df = None
            for url in urls:
                try:
                    print(f"   ↳ Trying: {url}")
                    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
                    resp.raise_for_status()
                    df = pd.read_csv(StringIO(resp.text), usecols=cols, parse_dates=['date'])
                    break
                except Exception as fetch_error:
                    print(f"   ⚠️  Fetch failed: {fetch_error}")

            if df is None:
                raise RuntimeError("All data sources failed")

            uk_data = df[df['location'].isin(self.uk_countries)].copy()

            if not uk_data.empty:
                stats = (
                    uk_data.groupby('location')[['total_cases', 'new_cases']]
                    .max()
                    .fillna(0)
                )
                valid_locations = stats[(stats['total_cases'] > 0) | (stats['new_cases'] > 0)].index
                missing_locations = set(self.uk_countries) - set(valid_locations)
                if missing_locations:
                    print(f"⚠️  No usable data for: {', '.join(sorted(missing_locations))}")
                uk_data = uk_data[uk_data['location'].isin(valid_locations)].copy()

            if uk_data.empty:
                print("⚠️  No UK data found — using sample data for demonstration")
                return self.create_sample_data()

            print(f"✅ Successfully fetched {len(uk_data):,} records")
            return uk_data

        except Exception as e:
            print(f"❌ Could not fetch live data: {e}")
            print("📝 Falling back to sample data for demonstration")
            return self.create_sample_data()

    def create_sample_data(self):
        """
        Generate realistic sample data that mirrors real pandemic waves
        if the live fetch fails.
        """
        print("🔄 Generating sample data...")

        dates = pd.date_range(start='2020-03-01', end='2023-12-31', freq='D')
        countries = ['United Kingdom', 'England', 'Scotland', 'Wales', 'Northern Ireland']
        size_multiplier = {
            'United Kingdom': 1.0, 'England': 0.8,
            'Scotland': 0.1, 'Wales': 0.05, 'Northern Ireland': 0.03,
        }

        data = []
        for country in countries:
            mult = size_multiplier[country]
            for i, date in enumerate(dates):
                d = i
                w1 = max(0, 1000 * np.sin(d / 50) * np.exp(-d / 200)) if d < 100 else 0
                w2 = max(0, 2000 * np.sin((d - 200) / 40) * np.exp(-(d - 200) / 150)) if 200 < d < 400 else 0
                w3 = max(0, 1500 * np.sin((d - 500) / 30) * np.exp(-(d - 500) / 100)) if 500 < d < 700 else 0
                cases = max(0, (w1 + w2 + w3 + np.random.normal(0, 100)) * mult)

                data.append({
                    'location': country,
                    'date': date,
                    'new_cases': int(cases),
                    'new_deaths': int(cases * 0.02),
                    'total_cases': None,
                    'total_deaths': None,
                    'people_vaccinated': int(cases * 10) if d > 300 else 0,
                    'people_fully_vaccinated': int(cases * 8) if d > 350 else 0,
                })

        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])

        for country in countries:
            mask = df['location'] == country
            df.loc[mask, 'total_cases'] = df.loc[mask, 'new_cases'].cumsum()
            df.loc[mask, 'total_deaths'] = df.loc[mask, 'new_deaths'].cumsum()

        return df


# =====================================================
# 2. DATA PROCESSING AND ANALYSIS
# =====================================================

class CovidAnalyzer:
    """
    Cleans, processes, and summarises the COVID-19 dataset.
    """

    def __init__(self, data):
        self.data = data
        self.processed_data = None

    def process_data(self):
        """Process and clean the data"""
        print("🔄 Processing data...")

        df = self.data.copy()
        df['date'] = pd.to_datetime(df['date'])

        numeric_cols = [
            'new_cases', 'new_deaths', 'total_cases', 'total_deaths',
            'people_vaccinated', 'people_fully_vaccinated',
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df = df.sort_values(['location', 'date'])

        # 7-day rolling averages
        df['new_cases_7day'] = (
            df.groupby('location')['new_cases']
            .transform(lambda x: x.rolling(7, min_periods=1).mean())
        )
        df['new_deaths_7day'] = (
            df.groupby('location')['new_deaths']
            .transform(lambda x: x.rolling(7, min_periods=1).mean())
        )

        # Case fatality rate
        df['case_fatality_rate'] = (
            (df['total_deaths'] / df['total_cases'] * 100)
            .replace([np.inf, -np.inf], 0)
            .fillna(0)
        )

        self.processed_data = df
        print("✅ Processing complete")
        return df

    def generate_summary_statistics(self):
        """Print a summary report to the terminal"""
        print("\n" + "=" * 60)
        print("📈 UK COVID-19 IMPACT ANALYSIS SUMMARY")
        print("=" * 60)

        df = self.processed_data

        print(f"\n📊 OVERALL STATISTICS:")
        print(f"   Period : {df['date'].min().strftime('%Y-%m-%d')} → {df['date'].max().strftime('%Y-%m-%d')}")
        print(f"   Records: {len(df):,}")

        print(f"\n🏴󠁧󠁢󠁥󠁮󠁧󠁿 BY COUNTRY:")
        for country in df['location'].unique():
            cd = df[df['location'] == country]
            print(f"\n   {country}:")
            print(f"     Total Cases      : {cd['total_cases'].max():,.0f}")
            print(f"     Total Deaths     : {cd['total_deaths'].max():,.0f}")
            print(f"     Peak Daily Cases : {cd['new_cases'].max():,.0f}")
            print(f"     Avg CFR          : {cd['case_fatality_rate'].mean():.2f}%")

        overall_peak_date = df.groupby('date')['new_cases'].sum().idxmax()
        overall_peak_val = df.groupby('date')['new_cases'].sum().max()
        print(f"\n🔥 PEAK:")
        print(f"   Date         : {overall_peak_date.strftime('%Y-%m-%d')}")
        print(f"   Daily Cases  : {overall_peak_val:,.0f}")


# =====================================================
# 3. VISUALISATION
# =====================================================

class CovidVisualizer:
    """
    Generates and saves all charts and the interactive dashboard.
    """

    def __init__(self, data):
        self.data = data

    def create_all_visualizations(self):
        print("\n🎨 Creating visualisations...")
        self.create_overview_charts()
        self.create_comparison_charts()
        self.create_interactive_dashboard()
        print("✅ All visualisations saved to results/")

    def create_overview_charts(self):
        """4-panel overview — saved to results/overview_chart.png"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('UK COVID-19 Overview Analysis', fontsize=16, fontweight='bold')

        panels = [
            (axes[0, 0], 'new_cases_7day',       'Daily New Cases (7-day avg)', 'New Cases'),
            (axes[0, 1], 'new_deaths_7day',       'Daily Deaths (7-day avg)',    'New Deaths'),
            (axes[1, 0], 'total_cases',           'Cumulative Cases',            'Total Cases'),
        ]

        for ax, col, title, ylabel in panels:
            for country in self.data['location'].unique():
                cd = self.data[self.data['location'] == country]
                ax.plot(cd['date'], cd[col], label=country, linewidth=2, alpha=0.8)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        # CFR panel — filter noisy early period
        ax4 = axes[1, 1]
        for country in self.data['location'].unique():
            cd = self.data[(self.data['location'] == country) & (self.data['total_cases'] > 1000)]
            if not cd.empty:
                ax4.plot(cd['date'], cd['case_fatality_rate'], label=country, linewidth=2, alpha=0.8)
        ax4.set_title('Case Fatality Rate Over Time', fontweight='bold')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('CFR (%)')
        ax4.legend(fontsize=7)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('results/overview_chart.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("   💾 Saved: results/overview_chart.png")

    def create_comparison_charts(self):
        """Bar chart comparisons — saved to results/comparison_chart.png"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('UK COVID-19 Comparative Analysis', fontsize=16, fontweight='bold')

        countries = self.data['location'].unique()

        metrics = [
            (axes[0, 0], 'total_cases',       'max', 'Total Cases by Country',       'Total Cases',       'skyblue'),
            (axes[0, 1], 'total_deaths',      'max', 'Total Deaths by Country',      'Total Deaths',      'lightcoral'),
            (axes[1, 0], 'new_cases',         'max', 'Peak Daily Cases by Country',  'Peak Daily Cases',  'gold'),
            (axes[1, 1], 'people_vaccinated', 'max', 'Peak Vaccinations by Country', 'People Vaccinated', 'lightgreen'),
        ]

        for ax, col, agg, title, ylabel, colour in metrics:
            if col not in self.data.columns:
                ax.text(0.5, 0.5, 'Data not available', transform=ax.transAxes,
                        ha='center', va='center', fontsize=12)
                ax.set_title(title, fontweight='bold')
                continue

            values = [
                getattr(self.data[self.data['location'] == c][col], agg)()
                for c in countries
            ]
            bars = ax.bar(countries, values, color=colour, alpha=0.8)
            ax.set_title(title, fontweight='bold')
            ax.set_ylabel(ylabel)
            ax.tick_params(axis='x', rotation=30)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f'{val:,.0f}', ha='center', va='bottom', fontsize=7)

        plt.tight_layout()
        plt.savefig('results/comparison_chart.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("   💾 Saved: results/comparison_chart.png")

    def create_interactive_dashboard(self):
        """Interactive Plotly dashboard — saved to results/covid_dashboard.html"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Daily Cases (7-day avg)', 'Daily Deaths (7-day avg)',
                'Cumulative Cases', 'Case Fatality Rate',
            ),
        )

        colours = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, country in enumerate(self.data['location'].unique()):
            cd = self.data[self.data['location'] == country]
            c = colours[i % len(colours)]
            show = i == 0  # only first country shows in legend per subplot

            fig.add_trace(go.Scatter(x=cd['date'], y=cd['new_cases_7day'],
                name=country, line=dict(color=c, width=2), mode='lines'), row=1, col=1)

            fig.add_trace(go.Scatter(x=cd['date'], y=cd['new_deaths_7day'],
                name=country, line=dict(color=c, width=2), mode='lines',
                showlegend=False), row=1, col=2)

            fig.add_trace(go.Scatter(x=cd['date'], y=cd['total_cases'],
                name=country, line=dict(color=c, width=2), mode='lines',
                showlegend=False), row=2, col=1)

            cfr_cd = cd[cd['total_cases'] > 1000]
            if not cfr_cd.empty:
                fig.add_trace(go.Scatter(x=cfr_cd['date'], y=cfr_cd['case_fatality_rate'],
                    name=country, line=dict(color=c, width=2), mode='lines',
                    showlegend=False), row=2, col=2)

        fig.update_layout(
            title_text="UK COVID-19 Interactive Dashboard",
            title_x=0.5,
            height=800,
            hovermode='x unified',
        )
        fig.update_yaxes(title_text="New Cases (7-day avg)", row=1, col=1)
        fig.update_yaxes(title_text="New Deaths (7-day avg)", row=1, col=2)
        fig.update_yaxes(title_text="Total Cases", row=2, col=1)
        fig.update_yaxes(title_text="CFR (%)", row=2, col=2)

        fig.write_html('results/covid_dashboard.html')
        print("   💾 Saved: results/covid_dashboard.html")


# =====================================================
# 4. MAIN
# =====================================================

def main():
    try:
        print("\n🔄 Step 1: Data Collection")
        collector = CovidDataCollector()
        raw_data = collector.fetch_covid_data()

        print("\n🔄 Step 2: Processing & Analysis")
        analyzer = CovidAnalyzer(raw_data)
        processed_data = analyzer.process_data()
        analyzer.generate_summary_statistics()

        print("\n🔄 Step 3: Visualisation")
        visualizer = CovidVisualizer(processed_data)
        visualizer.create_all_visualizations()

        print("\n✅ ANALYSIS COMPLETE!")
        print("=" * 60)
        print("📂 Outputs saved to results/:")
        print("   • overview_chart.png")
        print("   • comparison_chart.png")
        print("   • covid_dashboard.html")

        return processed_data

    except Exception as e:
        print(f"❌ Fatal error: {e}")
        raise


if __name__ == "__main__":
    result = main()
    if result is not None:
        print("\n🎉 Done!")
