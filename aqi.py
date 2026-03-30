"""
A comprehensive machine learning project with three parts:
- Part A: Regression (Predict exact AQI values)
- Part B: Classification (Predict AQI categories)
- Part C: Clustering (Discover different types of pollution days)

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import silhouette_score
from sklearn.utils.class_weight import compute_class_weight

# --- ADDED: Random Forest Imports ---
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

import warnings
warnings.filterwarnings('ignore')

class AQIPredictorFinal:
    def __init__(self, data_path):
        """Initialize the AQI Predictor with data loading and preprocessing"""
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y_regression = None
        self.y_classification = None
        self.scaler = StandardScaler()
        self.le = LabelEncoder()

    def load_data(self):
        """Load and examine the dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {self.df.shape}")
        return self.df

    def preprocess_data(self):
        """Handle missing data and outliers"""
        print("\nPreprocessing data...")

        # Convert Date to datetime with proper format (M/D/YYYY)
        print("Converting Date column with format '%m/%d/%Y'...")
        self.df['Date'] = pd.to_datetime(self.df['Date'], format='%m/%d/%Y')
        print(f"Date range: {self.df['Date'].min()} to {self.df['Date'].max()}")

        # Drop empty columns and columns with all NaN values
        self.df = self.df.dropna(axis=1, how='all')
        self.df = self.df.dropna(axis=1, thresh=len(self.df) * 0.1)
        print(f"Dataset shape after dropping empty columns: {self.df.shape}")

        # Check for missing values
        missing_values = self.df.isnull().sum()
        print(f"Missing values:\n{missing_values[missing_values > 0]}")

        # Handle missing values using imputation
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        imputer = SimpleImputer(strategy='mean')
        self.df[numeric_columns] = imputer.fit_transform(self.df[numeric_columns])

        # Handle outliers - clip extreme values
        print("Handling outliers...")
        # Define pollutants and clip ranges
        pollutants_to_clip = {
            'PM2.5': (0, 500), 'PM10': (0, 1000), 'NO2': (0, 200),
            'SO2': (0, 100), 'CO': (0, 10), 'Ozone': (0, 200)
        }
        for pollutant, (lower, upper) in pollutants_to_clip.items():
             if pollutant in self.df.columns: # Check if pollutant exists
                self.df[pollutant] = np.clip(self.df[pollutant], lower, upper)

        print("Missing values after imputation:")
        print(self.df.isnull().sum().sum())

        return self.df

    def calculate_aqi(self):
        """Calculate official AQI from raw pollutants"""
        print("\nCalculating official AQI...")

        def get_aqi_from_pollutant(concentration, pollutant):
            """Calculate AQI for individual pollutant"""
            # Using standard breakpoints, ensure pollutant names match
            breakpoints = {
                'PM2.5': [(0, 12, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
                          (55.5, 150.4, 151, 200), (150.5, 250.4, 201, 300), (250.5, 500.4, 301, 500)],
                'PM10': [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
                         (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)],
                'NO2': [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150),
                        (361, 649, 151, 200), (650, 1249, 201, 300), (1250, 2049, 301, 500)],
                'SO2': [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150),
                        (186, 304, 151, 200), (305, 604, 201, 300), (605, 1004, 301, 500)],
                'CO': [(0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150),
                       (12.5, 15.4, 151, 200), (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500)],
                'Ozone': [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150),
                          (86, 105, 151, 200), (106, 200, 201, 300), (201, 500, 301, 500)]
            }
            bp = breakpoints.get(pollutant)
            if not bp: return 0

            for i, (c_low, c_high, aqi_low, aqi_high) in enumerate(bp):
                if c_low <= concentration <= c_high:
                    if (c_high - c_low) == 0: return aqi_low
                    return aqi_low + ((aqi_high - aqi_low) / (c_high - c_low)) * (concentration - c_low)

            if concentration > bp[-1][1]: return 500
            if concentration < bp[0][0]: return 0
            return 0

        # Define pollutants based on columns confirmed to exist after preprocessing
        available_pollutants = [p for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone'] if p in self.df.columns]
        if not available_pollutants:
             raise ValueError("No standard pollutant columns found in the dataset to calculate AQI.")
        print(f"Using pollutants for AQI calculation: {available_pollutants}")

        aqi_values = []
        for _, row in self.df.iterrows():
            pollutant_aqis = [get_aqi_from_pollutant(row[p], p) for p in available_pollutants]
            max_aqi = max(pollutant_aqis) if pollutant_aqis else np.nan
            aqi_values.append(max_aqi)

        self.df['Calculated_AQI'] = aqi_values
        self.df['AQI'] = self.df['Calculated_AQI'] # Overwrite or use calculated
        self.df = self.df.dropna(subset=['AQI']) # Drop rows if AQI couldn't be calculated

        print(f"Calculated AQI range: {self.df['AQI'].min():.2f} - {self.df['AQI'].max():.2f}")
        return self.df

    def create_aqi_categories(self):
        """Create AQI categories for classification"""
        print("\nCreating AQI categories...")

        def categorize_aqi(aqi):
            if aqi <= 50: return "Good"
            elif aqi <= 100: return "Satisfactory"
            elif aqi <= 200: return "Moderate"
            elif aqi <= 300: return "Poor"
            elif aqi <= 400: return "Very Poor"
            else: return "Severe"

        self.df['AQI_Category'] = self.df['AQI'].apply(categorize_aqi)

        category_counts = self.df['AQI_Category'].value_counts()
        print("AQI Category distribution:")
        print(category_counts)
        return self.df

    def create_proper_targets(self):
        """Create proper targets: tomorrow's AQI using today's data"""
        print("\nCreating proper targets (tomorrow's AQI)...")

        self.df = self.df.sort_values('Date').reset_index(drop=True)
        self.df['Tomorrow_AQI'] = self.df['AQI'].shift(-1)
        self.df['Tomorrow_AQI_Category'] = self.df['AQI_Category'].shift(-1)
        self.df = self.df[:-1] # Remove last row which has no target

        print(f"Target shape after creating tomorrow's targets: {len(self.df)}")
        print("Tomorrow AQI distribution:")
        print(self.df['Tomorrow_AQI_Category'].value_counts())
        return self.df

    def feature_engineering(self):
        """Create smart features including pollutant lags/rolls/trends"""
        print("\nPerforming feature engineering (including pollutant features)...")

        # Temporal features
        self.df['Year'] = self.df['Date'].dt.year
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Day'] = self.df['Date'].dt.day
        self.df['DayOfWeek'] = self.df['Date'].dt.dayofweek
        self.df['DayOfYear'] = self.df['Date'].dt.dayofyear
        self.df['Season'] = self.df['Month'].map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3})

        # Meteorological interactions
        self.df['Temp_Humidity_Index'] = self.df['Temperature_C'] * self.df['RH_percent'] / 100
        self.df['Wind_Pressure_Index'] = self.df['WS_m_s'] * self.df['Pressure_hPa'] / 1000
        self.df['Solar_Wind_Index'] = self.df['SolarRadiation_MJ_m2'] * self.df['WS_m_s']
        self.df['Rainfall_Intensity'] = self.df['Rainfall_mm'] * self.df['TOT_RF_mm']

        # Fire impact features
        self.df['Fire_Impact'] = self.df['fire_count'] * self.df['WS_m_s']
        self.df['High_Fire_Days'] = (self.df['fire_count'] > self.df['fire_count'].quantile(0.75)).astype(int)
        self.df['Fire_Season'] = ((self.df['Month'] >= 10) & (self.df['Month'] <= 12)).astype(int)

        # --- Define columns for lag/rolling/trend features ---
        # Basic meteorological, fire, holiday columns
        met_fire_holiday_cols = ['Temperature_C', 'RH_percent', 'WS_m_s', 'Pressure_hPa', 'fire_count', 'Holidays_Count']
        # Pollutant columns available in the dataframe
        pollutant_cols = [p for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone'] if p in self.df.columns]

        # Combine lists
        cols_for_lag = met_fire_holiday_cols + pollutant_cols
        cols_for_rolling = met_fire_holiday_cols + pollutant_cols
        cols_for_trend = met_fire_holiday_cols + pollutant_cols

        print(f"Creating lag features for: {cols_for_lag}")
        for col in cols_for_lag:
            self.df[f'{col}_lag1'] = self.df[col].shift(1)

        print(f"Creating rolling features for: {cols_for_rolling}")
        for col in cols_for_rolling:
            self.df[f'{col}_roll_avg_7d'] = self.df[col].shift(1).rolling(window=7, min_periods=1).mean()
            self.df[f'{col}_roll_std_7d'] = self.df[col].shift(1).rolling(window=7, min_periods=1).std()

        print(f"Creating trend features for: {cols_for_trend}")
        for col in cols_for_trend:
            self.df[f'{col}_trend'] = self.df[col].diff()

        # Fill NaN values created by lag/rolling/trend features
        # self.df = self.df.fillna(method='bfill').fillna(method='ffill')
        self.df = self.df.bfill().ffill() #for pandas >=2.0

        print(f"Total features after engineering: {len(self.df.columns)}")
        return self.df

    def prepare_features_and_targets(self):
        """Prepare feature matrix X including pollutant features"""
        print("\nPreparing features and targets (including pollutant features)...")

        # --- DEFINE THESE LISTS EARLIER ---
        met_fire_holiday_cols = ['Temperature_C', 'RH_percent', 'WS_m_s', 'Pressure_hPa', 'fire_count', 'Holidays_Count']
        pollutant_cols = [p for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone'] if p in self.df.columns]
        # --- END OF EARLY DEFINITION ---

        # Start with base features
        feature_columns = [
            # Meteorological (Today)
            'Temperature_C', 'RH_percent', 'WS_m_s', 'WD_deg',
            'SolarRadiation_MJ_m2', 'Pressure_hPa', 'Rainfall_mm', 'TOT_RF_mm',
            # Fire (Today)
            'fire_count',
            # Holiday (Today)
            'Holidays_Count',
            # Temporal (Today)
            'Month', 'DayOfWeek', 'Season', 'DayOfYear',
            # Engineered Interactions (Today)
            'Temp_Humidity_Index', 'Wind_Pressure_Index', 'Solar_Wind_Index', 'Rainfall_Intensity',
            'Fire_Impact', 'High_Fire_Days', 'Fire_Season'
        ]

        # Add TODAY'S raw pollutant concentrations
        print(f"Adding today's pollutant features: {pollutant_cols}")
        feature_columns.extend(pollutant_cols)

        # Add LAG features (Yesterday's data)
        # Now met_fire_holiday_cols and pollutant_cols are defined
        lag_cols = [f'{col}_lag1' for col in met_fire_holiday_cols + pollutant_cols]
        print(f"Adding lag features...")
        feature_columns.extend(lag_cols)

        # Add ROLLING features (Data up to yesterday)
        # Now met_fire_holiday_cols and pollutant_cols are defined
        rolling_avg_cols = [f'{col}_roll_avg_7d' for col in met_fire_holiday_cols + pollutant_cols]
        rolling_std_cols = [f'{col}_roll_std_7d' for col in met_fire_holiday_cols + pollutant_cols]
        print(f"Adding rolling features...")
        feature_columns.extend(rolling_avg_cols)
        feature_columns.extend(rolling_std_cols)

        # Add TREND features
        # Now met_fire_holiday_cols and pollutant_cols are defined
        trend_cols = [f'{col}_trend' for col in met_fire_holiday_cols + pollutant_cols]
        print(f"Adding trend features...")
        feature_columns.extend(trend_cols)

        # Ensure all columns exist and remove duplicates
        existing_features = []
        seen_features = set()
        for col in feature_columns:
             if col in self.df.columns and col not in seen_features:
                 existing_features.append(col)
                 seen_features.add(col)

        missing_features = [col for col in feature_columns if col not in self.df.columns]
        if missing_features:
            print(f"Warning: The following desired features were not found/generated: {set(missing_features)}")

        self.X = self.df[existing_features].copy()

        # Create target variables (tomorrow's AQI)
        self.y_regression = self.df['Tomorrow_AQI'].copy()
        self.y_classification = self.df['Tomorrow_AQI_Category'].copy()

        print(f"Feature matrix shape: {self.X.shape}")
        print(f"Regression target shape: {self.y_regression.shape}")
        print(f"Classification target shape: {self.y_classification.shape}")
        print(f"Features used: {len(existing_features)} features")

        return self.X, self.y_regression, self.y_classification

    def part_a_regression(self):
        """Part A: Regression models with TimeSeriesSplit"""
        print("\n" + "="*50)
        print("PART A: REGRESSION MODELS (Tomorrow's AQI) - WITH TIME SERIES CV")
        print("="*50)

        tscv = TimeSeriesSplit(n_splits=5)

        models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
            'SVR': SVR(kernel='rbf', C=1.0, gamma='scale'),
            'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5),
            'Random Forest (Tuned)': RandomForestRegressor(
                random_state=42, n_estimators=200, max_depth=20,
                min_samples_leaf=5, n_jobs=-1
            )
        }

        results = {}

        for name, model in models.items():
            print(f"\nTraining {name} with TimeSeriesSplit...")
            rmse_scores, r2_scores = [], []

            for fold, (train_idx, test_idx) in enumerate(tscv.split(self.X)):
                X_train_fold = self.X.iloc[train_idx]
                X_test_fold = self.X.iloc[test_idx]
                y_train_fold = self.y_regression.iloc[train_idx]
                y_test_fold = self.y_regression.iloc[test_idx]

                scaler_fold = StandardScaler()
                X_train_scaled = scaler_fold.fit_transform(X_train_fold)
                X_test_scaled = scaler_fold.transform(X_test_fold)

                if name in ['SVR', 'K-Nearest Neighbors']:
                    model.fit(X_train_scaled, y_train_fold)
                    y_pred = model.predict(X_test_scaled)
                else:
                    model.fit(X_train_fold, y_train_fold) # Use original for Tree-based/Linear
                    y_pred = model.predict(X_test_fold)

                rmse = np.sqrt(mean_squared_error(y_test_fold, y_pred))
                r2 = r2_score(y_test_fold, y_pred)
                rmse_scores.append(rmse)
                r2_scores.append(r2)

            results[name] = {
                'model': model, 'rmse': np.mean(rmse_scores), 'r2': np.mean(r2_scores),
                'rmse_std': np.std(rmse_scores), 'r2_std': np.std(r2_scores)
            }
            print(f"Average RMSE: {results[name]['rmse']:.2f} ± {results[name]['rmse_std']:.2f}")
            print(f"Average R²: {results[name]['r2']:.4f} ± {results[name]['r2_std']:.4f}")

        best_model_name = min(results, key=lambda k: results[k]['rmse'])
        print(f"\nBest Regression Model: {best_model_name}")
        print(f"Best RMSE: {results[best_model_name]['rmse']:.2f} ± {results[best_model_name]['rmse_std']:.2f}")
        return results, best_model_name

    def part_b_classification(self):
        """Part B: Classification models with TimeSeriesSplit"""
        print("\n" + "="*50)
        print("PART B: CLASSIFICATION MODELS (Tomorrow's AQI Category) - WITH TIME SERIES CV")
        print("="*50)

        tscv = TimeSeriesSplit(n_splits=5)

        models = {
            'Naive Bayes': GaussianNB(),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10, class_weight='balanced'),
            'SVC': SVC(kernel='rbf', random_state=42, C=1.0, class_weight='balanced'),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Random Forest (Tuned)': RandomForestClassifier(
                random_state=42, n_estimators=200, max_depth=20,
                min_samples_leaf=5, class_weight='balanced', n_jobs=-1
            )
        }

        results = {}

        for name, model in models.items():
            print(f"\nTraining {name} with TimeSeriesSplit...")
            accuracy_scores = []

            for fold, (train_idx, test_idx) in enumerate(tscv.split(self.X)):
                X_train_fold = self.X.iloc[train_idx]
                X_test_fold = self.X.iloc[test_idx]
                y_train_fold = self.y_classification.iloc[train_idx]
                y_test_fold = self.y_classification.iloc[test_idx]

                scaler_fold = StandardScaler()
                X_train_scaled = scaler_fold.fit_transform(X_train_fold)
                X_test_scaled = scaler_fold.transform(X_test_fold)

                model.fit(X_train_scaled, y_train_fold) # Scale for all classifiers
                y_pred = model.predict(X_test_scaled)

                accuracy = accuracy_score(y_test_fold, y_pred)
                accuracy_scores.append(accuracy)

            results[name] = {
                'model': model, 'accuracy': np.mean(accuracy_scores),
                'accuracy_std': np.std(accuracy_scores)
            }
            print(f"Average Accuracy: {results[name]['accuracy']:.4f} ± {results[name]['accuracy_std']:.4f}")

        best_model_name = max(results, key=lambda k: results[k]['accuracy'])
        print(f"\nBest Classification Model: {best_model_name}")
        print(f"Best Accuracy: {results[best_model_name]['accuracy']:.4f} ± {results[best_model_name]['accuracy_std']:.4f}")
        return results, best_model_name

    def part_c_clustering(self):
        """Part C: K-Means clustering to discover pollution day types"""
        print("\n" + "="*50)
        print("PART C: CLUSTERING ANALYSIS")
        print("="*50)

        # Scale all features before clustering
        X_scaled = StandardScaler().fit_transform(self.X)

        print("Finding optimal number of clusters...")
        k_range = range(2, 11)
        inertias = []
        silhouette_scores = []

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.plot(k_range, inertias, 'bo-'); plt.xlabel('k'); plt.ylabel('Inertia'); plt.title('Elbow Method'); plt.grid(True)
        plt.subplot(1, 3, 2)
        plt.plot(k_range, silhouette_scores, 'ro-'); plt.xlabel('k'); plt.ylabel('Silhouette Score'); plt.title('Silhouette Score'); plt.grid(True)

        optimal_k = k_range[np.argmax(silhouette_scores)]
        print(f"Optimal number of clusters (max Silhouette): {optimal_k}")

        kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        cluster_labels = kmeans_final.fit_predict(X_scaled)
        self.df['Cluster'] = cluster_labels

        print(f"\nCluster Analysis (k={optimal_k}):")
        # Add key pollutant means to cluster summary
        agg_dict = {
            'Tomorrow_AQI': ['mean', 'std'], 'fire_count': ['mean', 'std'],
            'Holidays_Count': ['mean', 'sum'], 'Temperature_C': 'mean',
            'RH_percent': 'mean', 'WS_m_s': 'mean'
        }
        # Add mean of pollutants used in features if they exist
        pollutant_cols = [p for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone'] if p in self.df.columns]
        for p in pollutant_cols:
             agg_dict[p] = 'mean'
        cluster_summary = self.df.groupby('Cluster').agg(agg_dict).round(2)
        print(cluster_summary)

        # Plot cluster centers (first two features)
        plt.subplot(1, 3, 3)
        centers = kmeans_final.cluster_centers_
        plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=cluster_labels, s=20, cmap='viridis', alpha=0.6)
        plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=100)
        plt.title(f'Clusters (k={optimal_k})'); plt.xlabel(f'{self.X.columns[0]} (scaled)'); plt.ylabel(f'{self.X.columns[1]} (scaled)')
        plt.tight_layout(); plt.show()

        return kmeans_final, cluster_labels, optimal_k

    def ab_test_fire_count(self, best_regression_model, best_regression_name):
        """A/B test to prove fire_count feature value"""
        print("\n" + "="*50)
        print("A/B TESTING: FIRE_COUNT FEATURE VALUE - WITH TIME SERIES CV")
        print("="*50)

        tscv = TimeSeriesSplit(n_splits=5)
        feature_columns_without_fire = [col for col in self.X.columns if 'fire' not in col.lower()]
        if not feature_columns_without_fire:
            print("Cannot run A/B test without fire features if no other features exist.")
            return np.nan, np.nan

        rmse_scores_A, rmse_scores_B = [], []

        for fold, (train_idx, test_idx) in enumerate(tscv.split(self.X)):
            y_train_fold = self.y_regression.iloc[train_idx]
            y_test_fold = self.y_regression.iloc[test_idx]

            X_train_A = self.X.iloc[train_idx][feature_columns_without_fire]
            X_test_A = self.X.iloc[test_idx][feature_columns_without_fire]
            X_train_B = self.X.iloc[train_idx]
            X_test_B = self.X.iloc[test_idx]

            scaler_A = StandardScaler().fit(X_train_A)
            X_train_A_scaled = scaler_A.transform(X_train_A)
            X_test_A_scaled = scaler_A.transform(X_test_A)
            scaler_B = StandardScaler().fit(X_train_B)
            X_train_B_scaled = scaler_B.transform(X_train_B)
            X_test_B_scaled = scaler_B.transform(X_test_B)

            model_A = best_regression_model.__class__(**best_regression_model.get_params())
            model_B = best_regression_model.__class__(**best_regression_model.get_params())

            if best_regression_name in ['SVR', 'K-Nearest Neighbors']:
                 model_A.fit(X_train_A_scaled, y_train_fold)
                 y_pred_A = model_A.predict(X_test_A_scaled)
                 model_B.fit(X_train_B_scaled, y_train_fold)
                 y_pred_B = model_B.predict(X_test_B_scaled)
            else:
                 model_A.fit(X_train_A, y_train_fold)
                 y_pred_A = model_A.predict(X_test_A)
                 model_B.fit(X_train_B, y_train_fold)
                 y_pred_B = model_B.predict(X_test_B)

            rmse_A = np.sqrt(mean_squared_error(y_test_fold, y_pred_A))
            rmse_B = np.sqrt(mean_squared_error(y_test_fold, y_pred_B))
            rmse_scores_A.append(rmse_A)
            rmse_scores_B.append(rmse_B)

        avg_rmse_A = np.mean(rmse_scores_A); avg_rmse_B = np.mean(rmse_scores_B)
        std_rmse_A = np.std(rmse_scores_A); std_rmse_B = np.std(rmse_scores_B)

        print(f"Model A (w/o fire features) RMSE: {avg_rmse_A:.2f} ± {std_rmse_A:.2f}")
        print(f"Model B (w/ fire features)  RMSE: {avg_rmse_B:.2f} ± {std_rmse_B:.2f}")
        improvement = avg_rmse_A - avg_rmse_B
        percent_improvement = (improvement / avg_rmse_A * 100) if avg_rmse_A else 0
        print(f"Improvement: {improvement:.2f} RMSE points ({percent_improvement:.2f}%)")
        print("PROVEN: fire_count features improve prediction accuracy!" if avg_rmse_B < avg_rmse_A else "fire_count features do NOT significantly improve prediction accuracy")

        return avg_rmse_A, avg_rmse_B

    def plot_feature_importance(self, best_model, best_model_name):
        """Plot feature importance for the best regression model"""
        print("\n" + "="*50)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*50)

        feature_names = self.X.columns

        if hasattr(best_model, 'feature_importances_'):
            print(f"Plotting feature importance for best model: {best_model_name}")
            importances = best_model.feature_importances_
        else:
            print(f"{best_model_name} lacks feature_importances_. Using Decision Tree.")
            dt_model = DecisionTreeRegressor(random_state=42, max_depth=15).fit(self.X, self.y_regression)
            importances = dt_model.feature_importances_
            best_model_name = "Decision Tree (for Importance)" # Clarify plot title

        importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
        importance_df = importance_df.sort_values('importance', ascending=False)

        plt.figure(figsize=(12, 10)) # Adjust size for more features
        top_n = min(20, len(importance_df)) # Show top 20 or fewer
        top_features = importance_df.head(top_n)
        plt.barh(range(top_n), top_features['importance'])
        plt.yticks(range(top_n), top_features['feature'])
        plt.xlabel('Feature Importance'); plt.title(f'Top {top_n} Feature Importances - {best_model_name}')
        plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()

        print("\nTop 10 Most Important Features:")
        print(importance_df.head(10))

    def run_complete_analysis(self):
        """Run the complete AQI prediction analysis"""
        print("Starting Complete AQI Prediction Analysis - UPDATED VERSION")
        print("="*80)
        print("ADDED: Random Forest Models & Pollutant Features | REMOVED: AQI Lag")
        print(f"Loading data from: {self.data_path}")
        print("="*80)

        # Steps 1-5: Data loading, preprocessing, target creation, feature engineering
        self.load_data()
        self.preprocess_data()
        self.calculate_aqi()
        self.create_aqi_categories()
        self.create_proper_targets()
        self.feature_engineering()
        self.prepare_features_and_targets()

        # Step 6: Run Parts A, B, C
        regression_results, best_reg_name = self.part_a_regression()
        classification_results, best_clf_name = self.part_b_classification()
        clustering_results = self.part_c_clustering()

        # Step 7: A/B Test and Feature Importance using the best regression model
        if best_reg_name in regression_results: # Ensure best model exists
             best_reg_model = regression_results[best_reg_name]['model']
             self.ab_test_fire_count(best_reg_model, best_reg_name)
             self.plot_feature_importance(best_reg_model, best_reg_name)
        else:
             print("Could not find best regression model for A/B test and importance.")

        print("\n" + "="*80)
        print("ANALYSIS COMPLETE!")
        print("="*80)

        return {
            'regression_results': regression_results,
            'classification_results': classification_results,
            'clustering_results': clustering_results,
            'best_regression_model': best_reg_name,
            'best_classification_model': best_clf_name
        }

# --- Main execution block ---
if __name__ == "__main__":
    DATASET_FILE = 'finally_dataset.csv' # Make sure this is your correct filename

    predictor = AQIPredictorFinal(DATASET_FILE)
    results = predictor.run_complete_analysis()

    # Final summary printout
    print("\n--- FINAL SUMMARY ---")
    if 'best_regression_model' in results and results['best_regression_model'] in results['regression_results']:
        best_reg_key = results['best_regression_model']
        print(f"Best Regression Model: {best_reg_key}")
        print(f"  RMSE: {results['regression_results'][best_reg_key]['rmse']:.2f}")
        print(f"  R²:   {results['regression_results'][best_reg_key]['r2']:.4f}")
    else:
        print("Regression results not available.")

    if 'best_classification_model' in results and results['best_classification_model'] in results['classification_results']:
        best_clf_key = results['best_classification_model']
        print(f"\nBest Classification Model: {best_clf_key}")
        print(f"  Accuracy: {results['classification_results'][best_clf_key]['accuracy']:.4f}")
    else:
        print("Classification results not available.")