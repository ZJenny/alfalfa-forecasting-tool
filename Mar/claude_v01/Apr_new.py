"""
Enhanced XGBoost model for alfalfa yield prediction

This is an improved version of the libo_XGBoost_GridSearchCV.py script that incorporates:
1. Improved temporal windowing focusing on relevant growth periods
2. Enhanced feature engineering with emphasis on recent months before harvest
3. SHAP-based feature selection to identify most predictive features
4. Better missing value handling and regularization
5. Early stopping to prevent overfitting
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold
import xgboost as xgb
import joblib
import shap
from datetime import datetime
import json
import warnings
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Create directories if they don't exist
folder_results_csv = os.path.join(os.getcwd(), "results_csv")
folder_saved_models = os.path.join(os.getcwd(), "saved_models")
folder_png = os.path.join(os.getcwd(), "plots")
folder_results = os.path.join(os.getcwd(), "results")

for folder in [folder_saved_models, folder_results, folder_results_csv, folder_png]:
    os.makedirs(folder, exist_ok=True)

# Set the number of threads for BLAS and OpenMP
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


def calculate_rolling_features_with_logic(data, dates, window_size=180):
    """
    Calculates rolling features with different logic for BushlandLysimeters vs other experiments.
    Uses a 180-day window before each harvest date.
    """
    features_list = []
    window_label = f"({window_size}d)"

    # Split data into BushlandLysimeter and other experiment groups based on location
    bushland_data = data[data["location"].str.contains("BushlandLysimeters", case=False, na=False)]
    other_data = data[~data["location"].str.contains("BushlandLysimeters", case=False, na=False)]

    # Process BushlandLysimeter data
    for date in dates:
        end_date = date
        start_date = date - pd.Timedelta(days=window_size)
        year = end_date.year  # Extract year from end_date

        mask = (bushland_data["Timestamp"] >= start_date) & (bushland_data["Timestamp"] <= end_date)
        window_data = bushland_data.loc[mask]

        if window_data.empty:
            continue

        for plot in window_data["Plot"].unique():
            plot_data = window_data[window_data["Plot"] == plot]
            if plot_data.empty:
                continue

            # Calculate statistical features for BushlandLysimeter
            def calculate_stats(column):
                if column.empty or column.isna().all():
                    return {"min": np.nan, "max": np.nan, "mean": np.nan, "sum": np.nan}
                return {"min": column.min(), "max": column.max(), "mean": column.mean(), "sum": column.sum()}

            stats = {}
            for col in [
                "Total Precipitation (mm)",
                "Average Air Temperature (Deg C)",
                "Total Solar Radiation (kW-hr/m2)",
                "Average Wind Speed (m/s)",
                "Relative Humidity (%)",
                "Irrig. amount (in)",
                "Ave. SWD (%)",
                "Plant height (cm)",
            ]:
                if col in plot_data.columns:
                    stats[col] = calculate_stats(plot_data[col])

            features_list.append(
                {
                    "Timestamp": end_date,
                    "Plot": plot,
                    "experiment_info": f"BushlandLysimeters_{year}",
                    **{f"{feature} {window_label} {stat}": value for feature, stats_dict in stats.items() for stat, value in stats_dict.items()},
                }
            )

    # Process other experiment_info groups
    for experiment in other_data["experiment_info"].unique():
        experiment_group = other_data[other_data["experiment_info"] == experiment]

        for date in dates:
            end_date = date
            start_date = date - pd.Timedelta(days=window_size)

            mask = (experiment_group["Timestamp"] >= start_date) & (experiment_group["Timestamp"] <= end_date)
            window_data = experiment_group.loc[mask]

            if window_data.empty:
                continue

            # Weather features calculation (shared across all plots in the same experiment)
            weather_data = window_data.drop_duplicates(subset=["Timestamp"])

            def calculate_stats(column):
                if column.empty or column.isna().all():
                    return {"min": np.nan, "max": np.nan, "mean": np.nan, "sum": np.nan}
                return {"min": column.min(), "max": column.max(), "mean": column.mean(), "sum": column.sum()}

            stats = {}
            for col in ["Total Precipitation (mm)", "Average Air Temperature (Deg C)", "Total Solar Radiation (kW-hr/m2)", "Average Wind Speed (m/s)", "Relative Humidity (%)"]:
                if col in weather_data.columns:
                    stats[col] = calculate_stats(weather_data[col])

            for plot in window_data["Plot"].unique():
                plot_data = window_data[window_data["Plot"] == plot]
                if plot_data.empty:
                    continue

                # Calculate plot-specific features
                plot_stats = {}
                for col in ["Irrig. amount (in)", "Ave. SWD (%)", "Plant height (cm)"]:
                    if col in plot_data.columns:
                        plot_stats[col] = calculate_stats(plot_data[col])

                features_list.append(
                    {
                        "Timestamp": end_date,
                        "Plot": plot,
                        "experiment_info": experiment,
                        **{f"{feature} {window_label} {stat}": value for feature, stats_dict in {**stats, **plot_stats}.items() for stat, value in stats_dict.items()},
                    }
                )

    # Convert list of dicts to DataFrame
    features_df = pd.DataFrame(features_list)
    return features_df


def calculate_monthly_features_by_experiment(data):
    """
    Calculates monthly features with focus on the relevant growing season months.
    Creates mean, min, max, and sum statistics for each month.
    """
    # Ensure Timestamp is datetime
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")
    data = data.dropna(subset=["Timestamp"])

    # Add month information for filtering
    data["month"] = data["Timestamp"].dt.month
    data["year"] = data["Timestamp"].dt.year

    # List to collect features
    features_list = []

    # Process each yield data point to get the 3 prior months
    # First we need to get unique yield dates
    yield_dates = data[data["Dry yield (ton/ha)"].notna()]["Timestamp"].unique()
    yield_dates = pd.to_datetime(yield_dates)

    # Specify which columns are considered "weather" vs. "plot-specific"
    weather_cols = ["Total Precipitation (mm)", "Average Air Temperature (Deg C)", "Total Solar Radiation (kW-hr/m2)", "Average Wind Speed (m/s)", "Relative Humidity (%)"]
    plot_cols = ["Irrig. amount (in)", "Ave. SWD (%)", "Plant height (cm)"]

    # Helper: compute min, max, mean, sum for a single column's data
    def calc_stats(series, month_label):
        if series.empty or series.isna().all():
            return {}
        return {
            f"{series.name} ({month_label}) min": series.min(),
            f"{series.name} ({month_label}) max": series.max(),
            f"{series.name} ({month_label}) mean": series.mean(),
            f"{series.name} ({month_label}) sum": series.sum(),
        }

    # Process each yield date
    for yield_date in yield_dates:
        # For each yield date, calculate features for the 3 prior months
        dataset_rows = []

        # Split data into BushlandLysimeter and other experiment groups
        bushland_data = data[data["location"].str.contains("BushlandLysimeters", case=False, na=False)]
        other_data = data[~data["location"].str.contains("BushlandLysimeters", case=False, na=False)]

        # Process BushlandLysimeters - features calculated at plot level
        for experiment in bushland_data["experiment_info"].unique():
            exp_group = bushland_data[bushland_data["experiment_info"] == experiment]

            # Filter to only data before the yield date
            valid_data = exp_group[exp_group["Timestamp"] < yield_date]

            if valid_data.empty:
                continue

            # For each plot, calculate features for prior months
            for plot_id in valid_data["Plot"].unique():
                plot_data = valid_data[valid_data["Plot"] == plot_id]

                # Get the plots with this yield date
                if yield_date not in plot_data["Timestamp"].values:
                    if not any((plot_data["Timestamp"].dt.year == yield_date.year) & (plot_data["Timestamp"].dt.month == yield_date.month)):
                        continue

                # Start building row with experiment and plot info
                row_dict = {"experiment_info": experiment, "Plot": plot_id, "Timestamp": yield_date}

                # Calculate for the 3 months prior to yield
                for month_offset in range(3):  # 0 = yield month, 1 = month before, 2 = two months before
                    target_month = yield_date.month - month_offset
                    target_year = yield_date.year

                    # Handle cases where we go to previous year
                    if target_month <= 0:
                        target_month += 12
                        target_year -= 1

                    # Filter data for this specific month
                    month_data = plot_data[(plot_data["Timestamp"].dt.month == target_month) & (plot_data["Timestamp"].dt.year == target_year)]

                    month_label = f"M-{month_offset}"  # M-0 is current month, M-1 is prior month, etc.

                    # Only process if we have data for this month
                    if not month_data.empty:
                        # Process weather columns
                        for wcol in weather_cols:
                            if wcol in month_data.columns:
                                row_dict.update(calc_stats(month_data[wcol], month_label))

                        # Process plot-specific columns
                        for pcol in plot_cols:
                            if pcol in month_data.columns:
                                row_dict.update(calc_stats(month_data[pcol], month_label))

                # Add the completed row
                if len(row_dict) > 3:  # If we have more than just the basic fields
                    dataset_rows.append(row_dict)

        # Process non-BushlandLysimeters
        for experiment in other_data["experiment_info"].unique():
            exp_group = other_data[other_data["experiment_info"] == experiment]

            # Filter to only data before the yield date
            valid_data = exp_group[exp_group["Timestamp"] < yield_date]

            if valid_data.empty:
                continue

            # Calculate weather stats at experiment level
            group_weather_stats = {}

            # Calculate for the 3 months prior to yield
            for month_offset in range(3):
                target_month = yield_date.month - month_offset
                target_year = yield_date.year

                # Handle cases where we go to previous year
                if target_month <= 0:
                    target_month += 12
                    target_year -= 1

                # Filter data for this specific month at experiment level
                month_data_whole = valid_data[(valid_data["Timestamp"].dt.month == target_month) & (valid_data["Timestamp"].dt.year == target_year)]

                month_label = f"M-{month_offset}"
                month_stats = {}

                # Process weather columns at experiment level
                if not month_data_whole.empty:
                    for wcol in weather_cols:
                        if wcol in month_data_whole.columns:
                            month_stats.update(calc_stats(month_data_whole[wcol], month_label))

                group_weather_stats[month_offset] = month_stats

            # Now process each plot
            for plot_id in valid_data["Plot"].unique():
                plot_data = valid_data[valid_data["Plot"] == plot_id]

                # Get the plots with this yield date
                if yield_date not in plot_data["Timestamp"].values:
                    if not any((plot_data["Timestamp"].dt.year == yield_date.year) & (plot_data["Timestamp"].dt.month == yield_date.month)):
                        continue

                # Start building row with experiment and plot info
                row_dict = {"experiment_info": experiment, "Plot": plot_id, "Timestamp": yield_date}

                # Add the weather stats for all 3 prior months
                for month_offset, month_stats in group_weather_stats.items():
                    row_dict.update(month_stats)

                # Calculate for the 3 months prior to yield
                for month_offset in range(3):
                    target_month = yield_date.month - month_offset
                    target_year = yield_date.year

                    # Handle cases where we go to previous year
                    if target_month <= 0:
                        target_month += 12
                        target_year -= 1

                    # Filter data for this specific month for this plot
                    month_data_plot = plot_data[(plot_data["Timestamp"].dt.month == target_month) & (plot_data["Timestamp"].dt.year == target_year)]

                    month_label = f"M-{month_offset}"

                    # Process plot-specific columns
                    if not month_data_plot.empty:
                        for pcol in plot_cols:
                            if pcol in month_data_plot.columns:
                                row_dict.update(calc_stats(month_data_plot[pcol], month_label))

                # Add the completed row
                if len(row_dict) > 3:  # If we have more than just the basic fields
                    dataset_rows.append(row_dict)

        # Add all rows for this dataset
        features_list.extend(dataset_rows)

    # Convert to DataFrame
    monthly_features_df = pd.DataFrame(features_list)

    # Reorder columns for clarity
    if not monthly_features_df.empty:
        core_cols = ["experiment_info", "Plot", "Timestamp"]
        other_cols = [c for c in monthly_features_df.columns if c not in core_cols]
        monthly_features_df = monthly_features_df[core_cols + other_cols]

    return monthly_features_df


def calculate_recent_month_features(data, yield_dates):
    """
    Calculate features for the most recent 3 months before each yield date,
    similar to the approach in the successful model.
    FIXED: Removed direct inclusion of yield_amount in features
    """
    # Convert timestamp to datetime if needed
    data["Timestamp"] = pd.to_datetime(data["Timestamp"])

    # Define stats functions
    stats_functions = {
        "mean": lambda x: x.mean(skipna=True),
        "min": lambda x: x.min(skipna=True),
        "max": lambda x: x.max(skipna=True),
        "sum": lambda x: x.sum(skipna=True),
        "median": lambda x: x.median(skipna=True),
    }

    # Result container
    result_rows = []

    # Process each yield date
    for yield_date in yield_dates:
        # Get experiment and plot for this yield date
        yield_rows = data[(data["Timestamp"] == yield_date) & (data["Dry yield (ton/ha)"].notna())]

        for _, yield_row in yield_rows.iterrows():
            experiment_info = yield_row["experiment_info"]
            plot = yield_row["Plot"]

            # FIXED: Remove yield_amount from features
            # Create basic row data (without target variable)
            row = {"experiment_info": experiment_info, "Plot": plot, "Timestamp": yield_date}

            # Calculate monthly stats for 3 prior months
            for month_offset in range(3):  # 0 = yield month, 1 = month before, 2 = 2 months before
                target_month = yield_date.month - month_offset
                target_year = yield_date.year

                # Handle cases where we go to previous year
                if target_month <= 0:
                    target_month += 12
                    target_year -= 1

                # Filter data for this specific month and plot
                month_data = data[(data["experiment_info"] == experiment_info) & (data["Plot"] == plot) & (data["Timestamp"].dt.month == target_month) & (data["Timestamp"].dt.year == target_year)]

                # Skip if no data for this month
                if month_data.empty:
                    continue

                # Calculate stats for numeric columns
                for col in data.select_dtypes(include=["number"]).columns:
                    # FIXED: Skip both Dry yield and Timestamp/Plot
                    if col in ["Timestamp", "Plot", "Dry yield (ton/ha)"]:
                        continue

                    # Calculate each statistic if we have non-NaN values
                    if not month_data[col].dropna().empty:
                        for stat_name, stat_func in stats_functions.items():
                            try:
                                value = stat_func(month_data[col])
                                row[f"{col}_M{month_offset}_{stat_name}"] = value
                            except:
                                pass

            # Add the row to results
            result_rows.append(row)

    # Convert to DataFrame
    return pd.DataFrame(result_rows)


# Then in the train_test_xgboost_improved function, replace the merge operation with this safe_merge function:


def safe_merge(left_df, right_df, on_columns, how="left"):
    """
    Performs a merge operation with additional safety checks
    """
    # Check if right_df is empty
    if right_df.empty:
        print("WARNING: Right DataFrame is empty, skipping merge")
        return left_df

    # Check if the merge columns exist in both DataFrames
    missing_in_left = [col for col in on_columns if col not in left_df.columns]
    missing_in_right = [col for col in on_columns if col not in right_df.columns]

    if missing_in_left:
        print(f"ERROR: Columns {missing_in_left} missing in left DataFrame")
        print(f"Left DataFrame columns: {left_df.columns.tolist()}")
        return left_df

    if missing_in_right:
        print(f"ERROR: Columns {missing_in_right} missing in right DataFrame")
        print(f"Right DataFrame columns: {right_df.columns.tolist()}")
        return left_df

    # Ensure datetime format for timestamp columns if present
    for col in on_columns:
        if "time" in col.lower() or "date" in col.lower():
            left_df[col] = pd.to_datetime(left_df[col])
            right_df[col] = pd.to_datetime(right_df[col])

    # Identify columns from right_df to include (avoid duplicates)
    cols_to_use = list(set(right_df.columns) - (set(left_df.columns) - set(on_columns)))

    # Perform the merge
    print(f"Merging on columns: {on_columns}")
    print(f"Using {len(cols_to_use)} columns from right DataFrame")

    return pd.merge(left_df, right_df[cols_to_use], on=on_columns, how=how)


def select_features_with_shap(X_train, y_train, n_features=15):
    """
    Select most important features using SHAP values without data leakage.
    FIXED: Added explicit check to ensure 'yield_amount' is not included

    Parameters:
    -----------
    X_train : DataFrame
        Training features
    y_train : Series
        Training target
    n_features : int
        Number of features to select

    Returns:
    --------
    list
        List of selected feature names
    """
    # FIXED: Ensure 'yield_amount' is not in X_train
    if "yield_amount" in X_train.columns:
        print("WARNING: 'yield_amount' found in features! Removing to prevent leakage.")
        X_train = X_train.drop(columns=["yield_amount"])

    # Train a basic model on training data only
    model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=100, learning_rate=0.1, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42)
    model.fit(X_train, y_train)

    # Calculate SHAP values using only training data
    explainer = shap.Explainer(model)
    shap_values = explainer(X_train)

    # Calculate feature importance from SHAP values
    feature_importance = np.abs(shap_values.values).mean(axis=0)
    feature_names = X_train.columns.tolist()

    # Create DataFrame for visualization
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": feature_importance}).sort_values("Importance", ascending=False)

    # Select top features
    top_features = importance_df.head(n_features)["Feature"].tolist()

    # FIXED: Final check for leaky features
    if "yield_amount" in top_features:
        print("ERROR: 'yield_amount' still in selected features! Removing manually.")
        top_features.remove("yield_amount")
        # Replace with next most important feature
        if len(importance_df) > n_features:
            top_features.append(importance_df.iloc[n_features]["Feature"])

    # Display feature importance
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_train, plot_size=(12, 8))
    plt.savefig("shap_feature_importance.png", bbox_inches="tight")
    plt.close()

    # Return selected feature names only
    return top_features


def train_test_xgboost_improved(data_path, train_experiments, test_experiments, author_name="improved_model"):
    """
    Train and evaluate an improved XGBoost model for alfalfa yield prediction

    Parameters:
    -----------
    data_path : str
        Path to the CSV file containing the data
    train_experiments : list
        List of experiment names to use for training
    test_experiments : list
        List of experiment names to use for testing
    author_name : str
        Author name to include in saved files

    Returns:
    --------
    model : object
        Trained XGBoost model
    results : dict
        Dictionary containing performance metrics and predictions
    """
    # Generate timestamp for file versioning
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("Loading data...")
    data = pd.read_csv(data_path)

    # Drop specified columns if they exist
    columns_to_drop = ["Growth stage", "Leaf Area Index (LAI)"]
    for col in columns_to_drop:
        if col in data.columns:
            data = data.drop(columns=[col])

    # 1. Basic Data Preparation
    # Convert timestamp to datetime
    data["Timestamp"] = pd.to_datetime(data["Timestamp"])

    # Remove negative yield values (likely errors)
    data = data[~((data["Dry yield (ton/ha)"].notna()) & (data["Dry yield (ton/ha)"] < 0))]

    # 2. Basic Feature Engineering
    # Create seasonal features using sine and cosine transformations
    data["sin_day"] = np.sin(2 * np.pi * data["Day of Year"] / 365)
    data["cos_day"] = np.cos(2 * np.pi * data["Day of Year"] / 365)

    # Add month and year information
    data["month"] = data["Timestamp"].dt.month
    data["year"] = data["Timestamp"].dt.year

    # Location and irrigation type indicators
    data["is_bushland"] = data["location"].str.contains("Bushland", case=False, na=False).astype(int)
    data["is_reno"] = data["location"].str.contains("Reno", case=False, na=False).astype(int)
    data["is_fallon"] = data["location"].str.contains("Fallon", case=False, na=False).astype(int)
    data["is_drip"] = data["experiment_info"].str.contains("Drip", case=False, na=False).astype(int)
    data["is_linear"] = data["experiment_info"].str.contains("Linear", case=False, na=False).astype(int)
    data["is_pivot"] = data["experiment_info"].str.contains("Pivot", case=False, na=False).astype(int)
    data["is_lysimeter"] = data["experiment_info"].str.contains("Lysimeter", case=False, na=False).astype(int)

    # 3. Identify harvest dates from data
    print("Identifying harvest dates...")
    harvest_dates = data[data["Dry yield (ton/ha)"].notna()]["Timestamp"].unique()
    harvest_dates = pd.to_datetime(harvest_dates)

    # 4. Enhanced Feature Engineering
    # Calculate rolling features with 180-day window
    print("Calculating rolling features with 180-day window...")
    rolling_features = calculate_rolling_features_with_logic(data, harvest_dates, window_size=180)

    # Calculate monthly features for months prior to harvest
    print("Calculating monthly features focused on pre-harvest months...")
    monthly_features = calculate_monthly_features_by_experiment(data)

    # Calculate recent month features (similar to successful model)
    print("Calculating recent month features (3 months prior to harvest)...")
    recent_features = calculate_recent_month_features(data, harvest_dates)

    # 5. Merge all features together
    print("Merging features...")

    # First merge with rolling features
    merged_data = pd.merge(
        rolling_features,
        data[
            [
                "Timestamp",
                "Plot",
                "Dry yield (ton/ha)",
                "Fall Dormancy*",
                "Winterhardiness**",
                "Day of Year",
                "Alfalfa variety",
                "experiment_info",
                "sin_day",
                "cos_day",
                "is_bushland",
                "is_reno",
                "is_fallon",
                "is_drip",
                "is_linear",
                "is_pivot",
                "is_lysimeter",
                "month",
                "year",
            ]
        ],
        on=["Timestamp", "Plot", "experiment_info"],
        how="left",
    )

    # Then merge with monthly features
    if not monthly_features.empty:
        merged_data = pd.merge(merged_data, monthly_features, on=["Timestamp", "Plot", "experiment_info"], how="left")

    # Then merge with recent month features
    if not recent_features.empty:
        # First, ensure that Timestamp column is properly formatted in both dataframes
        merged_data["Timestamp"] = pd.to_datetime(merged_data["Timestamp"])
        recent_features["Timestamp"] = pd.to_datetime(recent_features["Timestamp"])

        # Rename columns in recent_features to match the main dataframe
        recent_features.rename(columns={"dataset": "experiment_info", "plot": "Plot"}, inplace=True)

        # Then merge with properly aligned column names
        print("Merged data columns:", merged_data.columns.tolist())
        print("Recent features columns:", recent_features.columns.tolist())
        print("Recent features shape:", recent_features.shape)
        merged_data = safe_merge(merged_data, recent_features, ["Timestamp", "Plot", "experiment_info"])

    # Drop rows where target variable is missing
    merged_data = merged_data.dropna(subset=["Dry yield (ton/ha)"])

    # 6. Handle Missing Values
    # Identify columns that are completely missing
    fully_missing_columns = merged_data.columns[merged_data.isna().all()]
    merged_data = merged_data.drop(columns=fully_missing_columns)

    # Find irrigation columns and fill with 0
    irrig_columns = [col for col in merged_data.columns if "Irrig. amount" in col]
    merged_data[irrig_columns] = merged_data[irrig_columns].fillna(0)

    print("Checking for potential data leakage...")
    # Check if yield_amount is in the merged data features
    if "yield_amount" in merged_data.columns:
        print("WARNING: Found 'yield_amount' in features. Removing to prevent leakage.")
        merged_data = merged_data.drop(columns=["yield_amount"])

    # Check for other suspicious columns that might contain target information
    suspicious_cols = [col for col in merged_data.columns if "yield" in col.lower() and col != "Dry yield (ton/ha)"]
    if suspicious_cols:
        print(f"WARNING: Found suspicious columns that might cause leakage: {suspicious_cols}")
        print("Consider reviewing these columns manually.")

    # 7. Train-Test Split
    print("Creating train/test split using specified experiments...")
    train_data = merged_data[merged_data["experiment_info"].isin(train_experiments)].copy()
    test_data = merged_data[merged_data["experiment_info"].isin(test_experiments)].copy()

    print(f"Train set: {len(train_data)} samples")
    print(f"Test set: {len(test_data)} samples")

    # 8. Feature Processing
    # Define columns to exclude from features (metadata/identifiers)
    exclude_cols = ["Timestamp", "Plot", "experiment_info", "Dry yield (ton/ha)", "dataset", "plot", "date_of_yield"]

    # Extract X (features) and y (target)
    X_train = train_data.drop(columns=[col for col in exclude_cols if col in train_data.columns])
    y_train = train_data["Dry yield (ton/ha)"]

    X_test = test_data.drop(columns=[col for col in exclude_cols if col in test_data.columns])
    y_test = test_data["Dry yield (ton/ha)"]

    # Convert categorical variables
    cat_cols = ["Alfalfa variety"] if "Alfalfa variety" in X_train.columns else []
    for col in cat_cols:
        X_train[col] = X_train[col].astype("category").cat.codes
        X_test[col] = X_test[col].astype("category").cat.codes

    # Fill missing values with mean
    X_train = X_train.fillna(X_train.mean())
    X_test = X_test.fillna(X_test.mean())

    # After extracting X_train and X_test, add another safety check
    for df in [X_train, X_test]:
        yield_cols = [col for col in df.columns if "yield" in col.lower()]
        if yield_cols:
            print(f"WARNING: Possible leaky columns in feature set: {yield_cols}")
            print("Removing these columns to prevent data leakage")
            df.drop(columns=yield_cols, inplace=True)

    # 9. Feature Selection with SHAP
    print("Performing feature selection with SHAP...")
    # X_train_selected, X_test_selected, selected_features = select_features_with_shap(X_train, y_train, X_test, n_features=15)  # Start with 15 features
    # Perform feature selection using only training data
    selected_features = select_features_with_shap(X_train, y_train, n_features=15)

    # Apply selected features to both datasets
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    print(f"Selected {len(selected_features)} features: {', '.join(selected_features)}")

    # 10. Train XGBoost with GridSearchCV
    print("Training XGBoost with GridSearchCV...")

    # Set up parameter grid for XGBoost
    param_grid_xgb = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
        "reg_alpha": [0, 0.01, 0.1],
        "reg_lambda": [1, 1.5, 2],
    }

    # Initialize XGBoost model
    xgb_base = xgb.XGBRegressor(objective="reg:squarederror", random_state=42)

    # Set up GridSearchCV with KFold cross-validation
    grid_search_xgb = GridSearchCV(estimator=xgb_base, param_grid=param_grid_xgb, cv=KFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1, scoring="neg_mean_squared_error", verbose=1)

    # Fit GridSearchCV to find the best model
    grid_search_xgb.fit(X_train_selected, y_train)

    # Get the best parameters and model
    best_params_xgb = grid_search_xgb.best_params_
    print(f"Best XGBoost parameters: {best_params_xgb}")

    # 11. Train final model with early stopping
    print("Training final model with early stopping...")
    final_model = xgb.XGBRegressor(objective="reg:squarederror", random_state=42, eval_metric="rmse", **best_params_xgb)

    # Train with early stopping directly in parameters (older XGBoost API)
    # final_model.fit(X_train_selected, y_train, eval_set=[(X_train_selected, y_train), (X_test_selected, y_test)], verbose=True)  # Replaces the callbacks parameter
    X_train_split, X_val, y_train_split, y_val = train_test_split(X_train_selected, y_train, test_size=0.2, random_state=42)

    # Train with early stopping using validation set, not test set
    final_model.fit(X_train_split, y_train_split, eval_set=[(X_train_split, y_train_split), (X_val, y_val)], verbose=False)

    # 12. Model Evaluation
    print("Evaluating model...")

    # Make predictions
    y_pred = final_model.predict(X_test_selected)

    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"Model Performance:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²: {r2:.4f}")
    print(f"  MAE: {mae:.4f}")

    # Save metrics to CSV
    metrics_df = pd.DataFrame({"Model": ["XGBoost_Improved"], "RMSE": [rmse], "R2": [r2], "MAE": [mae]})
    metrics_df.to_csv(os.path.join(folder_results, f"{author_name}_metrics_{timestamp}.csv"), index=False)

    # 13. Visualizations and Analysis

    # Plot actual vs predicted
    plt.figure(figsize=(10, 8))
    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--")
    plt.xlabel("Actual Yield (ton/ha)")
    plt.ylabel("Predicted Yield (ton/ha)")
    plt.title("Actual vs Predicted Alfalfa Yield")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(folder_png, f"{author_name}_actual_vs_predicted_{timestamp}.png"))
    plt.close()

    # Line plot of actual vs predicted values
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(y_test)), y_test, label="True Yield", marker="o", linestyle="-", color="blue")
    plt.plot(range(len(y_pred)), y_pred, label="Predicted Yield", marker="x", linestyle="--", color="orange")
    plt.title("True vs. Predicted Yield Across Data Points")
    plt.xlabel("Data Point Index")
    plt.ylabel("Yield (ton/ha)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(folder_png, f"{author_name}_yield_comparison_{timestamp}.png"))
    plt.close()

    # Calculate residuals
    residuals = y_test - y_pred

    # Create a dataframe for analysis
    error_df = pd.DataFrame(
        {
            "Actual": y_test,
            "Predicted": y_pred,
            "Residual": residuals,
            "Experiment": test_data["experiment_info"].values,
        }
    )

    # Plot residuals by experiment
    plt.figure(figsize=(14, 8))
    sns.boxplot(x="Experiment", y="Residual", data=error_df)
    plt.xticks(rotation=90)
    plt.title("Prediction Residuals by Experiment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(folder_png, f"{author_name}_residuals_by_experiment_{timestamp}.png"))
    plt.close()

    # Experiment-specific metrics
    print("\nExperiment-specific performance:")
    exp_metrics = {}

    for exp in error_df["Experiment"].unique():
        exp_data = error_df[error_df["Experiment"] == exp]
        exp_rmse = np.sqrt(mean_squared_error(exp_data["Actual"], exp_data["Predicted"]))
        exp_r2 = r2_score(exp_data["Actual"], exp_data["Predicted"])
        exp_mae = mean_absolute_error(exp_data["Actual"], exp_data["Predicted"])

        exp_metrics[exp] = {"RMSE": exp_rmse, "R2": exp_r2, "MAE": exp_mae, "Samples": len(exp_data)}

        print(f"  - {exp}:")
        print(f"    * RMSE: {exp_rmse:.4f}")
        print(f"    * R²: {exp_r2:.4f}")
        print(f"    * MAE: {exp_mae:.4f}")
        print(f"    * Samples: {len(exp_data)}")

    # Save experiment-specific metrics
    exp_metrics_df = pd.DataFrame.from_dict(exp_metrics, orient="index")
    exp_metrics_df.to_csv(os.path.join(folder_results, f"{author_name}_experiment_metrics_{timestamp}.csv"))

    # Feature importance plot
    plt.figure(figsize=(14, 10))
    xgb.plot_importance(final_model, max_num_features=20, height=0.5)
    plt.title("Feature Importance (Final Model)")
    plt.tight_layout()
    plt.savefig(os.path.join(folder_png, f"{author_name}_feature_importance_{timestamp}.png"))
    plt.close()

    # 14. Save model and components
    print("Saving model and results...")

    # Save detailed prediction results
    results_df = pd.DataFrame(
        {"Experiment": test_data["experiment_info"].values, "Actual_Yield": y_test.values, "Predicted_Yield": y_pred, "Error": residuals, "Percent_Error": (residuals / y_test.values) * 100}
    )

    results_df.to_csv(os.path.join(folder_results_csv, f"{author_name}_prediction_results_{timestamp}.csv"), index=False)

    # Create model package
    model_package = {
        "model": final_model,
        "selected_features": selected_features,
        "timestamp": timestamp,
    }

    # Save the model package
    model_path = os.path.join(folder_saved_models, f"{author_name}_model_{timestamp}.joblib")
    joblib.dump(model_package, model_path)

    # Save model configuration as JSON
    model_config = {
        "model_type": "XGBoost_Improved",
        "best_parameters": best_params_xgb,
        "selected_features": selected_features,
        "performance": {"rmse": rmse, "r2": r2, "mae": mae},
        "timestamp": timestamp,
    }

    with open(os.path.join(folder_saved_models, f"{author_name}_config_{timestamp}.json"), "w") as f:
        json.dump(model_config, f, indent=4)

    print("\nModel training and analysis complete!")
    print(f"Model performance: RMSE={rmse:.4f}, R²={r2:.4f}, MAE={mae:.4f}")

    # Return the model and results
    results = {
        "model_performance": {"RMSE": rmse, "R2": r2, "MAE": mae},
        "experiment_metrics": exp_metrics,
        "test_predictions": y_pred,
        "timestamp": timestamp,
    }

    return model_package, results


# Example usage:
if __name__ == "__main__":
    # Define train and test experiments (adjusted based on successful model)
    train_experiments = [
        "BushlandCenterPivot_2022",
        "BushlandLysimeters_1996",
        "BushlandLysimeters_1997",
        "BushlandLysimeters_1998",
        "Fallon_1973_Final",
        "Fallon_1974_Final",
        "Fallon_1975_Final",
        "Fallon_1976_Final",
        "Fallon_1977_Final",
        "Fallon_1981_Final",
        "RenoDripIrrigation_2021",
        "RenoDripIrrigation_2022",
        "RenoLinearMoveIrrigation_2023",
        "Fallon_1978_Final",
        "BushlandLysimeters_1999",
        "Fallon_1982",
    ]

    # Keep test sets separate
    test_experiments = ["BushlandCenterPivot_2023", "RenoDripIrrigation_2023"]

    # Train and evaluate the improved XGBoost model
    model_package, results = train_test_xgboost_improved("Merge_Allcombine_Data_With_Location_Year.csv", train_experiments, test_experiments, author_name="Improved_XGBoost")