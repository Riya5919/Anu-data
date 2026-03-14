import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.stats import zscore

sns.set(style="whitegrid")
os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count())

# ============================================
# CONFIG
# ============================================

DATA_PATH = "data/cars_fuel_efficiency_clean.csv"
OUTPUT_DIR = "output/analytics_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================
# ETL PIPELINE
# ============================================

class FuelEfficiencyETL:

    def __init__(self, path):
        self.path = path
        self.df = None

    def extract(self):
        print("Loading dataset...")
        self.df = pd.read_csv(self.path)
        print("Dataset shape:", self.df.shape)
        return self.df

    def transform(self):

        df = self.df.copy()

        # Convert types if needed
        numeric_cols = [
            'distance_km','trip_duration_hr','avg_speed_kmph',
            'base_mileage_kmpl','actual_mileage_kmpl','fuel_consumed_L',
            'fuel_cost_usd','cost_per_km_usd','co2_emissions_kg','co2_per_km'
        ]

        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric)

        # Feature engineering
        df["fuel_efficiency_ratio"] = df["actual_mileage_kmpl"] / df["base_mileage_kmpl"]

        df["fuel_cost_per_hour"] = df["fuel_cost_usd"] / df["trip_duration_hr"]

        df["co2_per_litre"] = df["co2_emissions_kg"] / df["fuel_consumed_L"]

        self.df = df
        return df

    def load(self):

        output_file = os.path.join(OUTPUT_DIR, "processed_dataset.csv")
        self.df.to_csv(output_file, index=False)
        print("Processed dataset saved:", output_file)


# ============================================
# DATA QUALITY CHECKS
# ============================================

def data_quality_report(df):

    print("\n===== DATA QUALITY REPORT =====")

    print("\nMissing values")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nSummary statistics")
    print(df.describe())


# ============================================
# OUTLIER DETECTION
# ============================================

def detect_outliers(df):

    numeric_df = df.select_dtypes(include=np.number)

    z_scores = np.abs(zscore(numeric_df))
    outliers = (z_scores > 3)

    print("\nTotal Outliers:", np.sum(outliers))

    return outliers


# ============================================
# EDA VISUALIZATION
# ============================================

class Visualization:

    def __init__(self, df):
        self.df = df

    def distribution_plots(self):

        cols = [
            "distance_km",
            "actual_mileage_kmpl",
            "fuel_consumed_L",
            "fuel_cost_usd",
            "co2_emissions_kg"
        ]

        for col in cols:
            plt.figure(figsize=(8,5))
            sns.histplot(self.df[col], kde=True)
            plt.title(f"Distribution of {col}")
            plt.savefig(f"{OUTPUT_DIR}/dist_{col}.png")
            plt.close()


    def correlation_heatmap(self):

        plt.figure(figsize=(12,8))
        sns.heatmap(
            self.df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm"
        )

        plt.title("Correlation Heatmap")
        plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png")
        plt.close()


    def vehicle_type_analysis(self):

        plt.figure(figsize=(10,6))

        sns.boxplot(
            x="vehicle_type",
            y="actual_mileage_kmpl",
            data=self.df
        )

        plt.title("Mileage by Vehicle Type")
        plt.xticks(rotation=30)

        plt.savefig(f"{OUTPUT_DIR}/vehicle_mileage.png")
        plt.close()


    def fuel_type_analysis(self):

        plt.figure(figsize=(8,5))

        sns.barplot(
            x="fuel_type",
            y="co2_per_km",
            data=self.df
        )

        plt.title("CO2 Emission by Fuel Type")

        plt.savefig(f"{OUTPUT_DIR}/fuel_emissions.png")
        plt.close()


    def trip_category_cost(self):

        plt.figure(figsize=(10,6))

        sns.barplot(
            x="trip_category",
            y="fuel_cost_usd",
            data=self.df
        )

        plt.title("Fuel Cost by Trip Category")
        plt.xticks(rotation=30)

        plt.savefig(f"{OUTPUT_DIR}/trip_cost.png")
        plt.close()
        
        
    def efficiency_scatter(self):
        plt.figure(figsize=(8,6))

        sns.scatterplot(
            x="distance_km",
            y="fuel_consumed_L",
            hue="vehicle_type",
            data=self.df
        )

        plt.title("Fuel Consumption vs Distance")

        plt.savefig(f"{OUTPUT_DIR}/fuel_distance_scatter.png")
        plt.close()
        
        
    def pair_analysis(self):
        sns.pairplot(
            self.df[
                [
                    "distance_km",
                    "actual_mileage_kmpl",
                    "fuel_consumed_L",
                    "co2_emissions_kg"
                ]
            ]
        )

        plt.savefig(f"{OUTPUT_DIR}/pairplot_analysis.png")
        plt.close()
        

    def fuel_trend(self):
        df = self.df.sort_values("distance_km")

        plt.figure(figsize=(10,6))

        plt.plot(df["distance_km"], df["fuel_cost_usd"])

        plt.xlabel("Distance (km)")
        plt.ylabel("Fuel Cost (USD)")
        plt.title("Fuel Cost vs Distance")

        plt.savefig(f"{OUTPUT_DIR}/fuel_cost_distance.png")
        plt.close()


# ============================================
# ADVANCED ANALYTICS
# ============================================

class AdvancedAnalytics:

    def __init__(self, df):
        self.df = df

    def efficiency_analysis(self):

        print("\nAverage Efficiency by Vehicle Type")

        result = (
            self.df.groupby("vehicle_type")["fuel_efficiency_ratio"]
            .mean()
            .sort_values(ascending=False)
        )

        print(result)

    def fuel_cost_analysis(self):

        print("\nFuel cost by car")

        result = (
            self.df.groupby("car_name")["fuel_cost_usd"]
            .mean()
            .sort_values(ascending=False)
        )

        print(result.head(10))


    def clustering_analysis(self):

        print("\nRunning vehicle efficiency clustering...")

        features = [
            "distance_km",
            "actual_mileage_kmpl",
            "fuel_consumed_L",
            "co2_per_km"
        ]

        X = self.df[features]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)

        self.df["cluster"] = clusters

        plt.figure(figsize=(8,6))

        sns.scatterplot(
            x="distance_km",
            y="fuel_consumed_L",
            hue="cluster",
            data=self.df
        )

        plt.title("Vehicle Trip Clusters")
        plt.savefig(f"{OUTPUT_DIR}/trip_clusters.png")
        plt.close()
        
        

# ============================================
# BUSINESS KPI ANALYSIS
# ============================================

def business_metrics(df):

    print("\n===== BUSINESS METRICS =====")

    print("\nAverage fuel cost per km:")
    print(df["cost_per_km_usd"].mean())

    print("\nAverage CO2 emission per trip:")
    print(df["co2_emissions_kg"].mean())

    print("\nBest fuel efficiency vehicles:")

    best = (
        df.groupby("car_name")["actual_mileage_kmpl"]
        .mean()
        .sort_values(ascending=False)
    )

    print(best.head(10))


# ============================================
# MAIN PIPELINE
# ============================================

def main():

    etl = FuelEfficiencyETL(DATA_PATH)

    df = etl.extract()
    df = etl.transform()
    etl.load()

    data_quality_report(df)

    detect_outliers(df)

    viz = Visualization(df)

    viz.distribution_plots()
    viz.correlation_heatmap()
    viz.vehicle_type_analysis()
    viz.fuel_type_analysis()
    viz.trip_category_cost()
    viz.efficiency_scatter()
    viz.pair_analysis()
    viz.fuel_trend()

    analytics = AdvancedAnalytics(df)

    analytics.efficiency_analysis()
    analytics.fuel_cost_analysis()
    analytics.clustering_analysis()

    business_metrics(df)

    print("\nAnalytics completed. Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()