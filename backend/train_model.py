"""
Train machine learning model using the cholesterol dataset
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')


def load_dataset(filepath):
    """Load the cholesterol dataset"""
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    return df


def prepare_data(df):
    """Prepare features and target"""
    
    # Define feature columns (RGB + Depth + Temporal + Texture features)
    feature_columns = [
        # RGB Features
        'mean_R', 'mean_G', 'mean_B', 'Cr_mean', 'Cb_mean', 'Cvar',
        # Depth Features
        'mean_depth_forehead', 'mean_depth_cheek_L', 'mean_depth_cheek_R',
        'mean_depth_nose', 'mean_depth_periorbital', 'depth_variance_roi',
        'surface_roughness', 'MMSI', 'MMSI_cheek_L', 'MMSI_cheek_R', 'MMSI_forehead',
        # Temporal Features
        'motion_freq_dominant_hz', 'depth_displacement_mean', 'temporal_snr_db',
        # Texture Features
        'texture_lbp', 'glcm_contrast', 'skin_brightness', 'Vci',
        # Additional Features
        'age', 'bmi', 'n_frames'
    ]
    
    # Target variable
    target = 'total_cholesterol_mgdl'
    
    # Handle missing values
    df_clean = df[feature_columns + [target]].dropna()
    
    X = df_clean[feature_columns].values
    y = df_clean[target].values
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target statistics:")
    print(f"  Min: {y.min():.2f}, Max: {y.max():.2f}, Mean: {y.mean():.2f}, Std: {y.std():.2f}")
    
    return X, y, feature_columns


def train_model(X, y, test_size=0.2, random_state=42):
    """Train ML model"""
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n" + "="*60)
    print("TRAINING GRADIENT BOOSTING MODEL")
    print("="*60)
    
    # Train Gradient Boosting model
    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2,
        subsample=0.8,
        random_state=random_state,
        verbose=1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE")
    print("="*60)
    print(f"Training R² Score: {train_r2:.4f}")
    print(f"Testing R² Score: {test_r2:.4f}")
    print(f"Training RMSE: {train_rmse:.2f} mg/dL")
    print(f"Testing RMSE: {test_rmse:.2f} mg/dL")
    print(f"Training MAE: {train_mae:.2f} mg/dL")
    print(f"Testing MAE: {test_mae:.2f} mg/dL")
    
    # Feature importance
    print("\n" + "="*60)
    print("TOP 10 IMPORTANT FEATURES")
    print("="*60)
    feature_importance = model.feature_importances_
    feature_columns_list = [
        'mean_R', 'mean_G', 'mean_B', 'Cr_mean', 'Cb_mean', 'Cvar',
        'mean_depth_forehead', 'mean_depth_cheek_L', 'mean_depth_cheek_R',
        'mean_depth_nose', 'mean_depth_periorbital', 'depth_variance_roi',
        'surface_roughness', 'MMSI', 'MMSI_cheek_L', 'MMSI_cheek_R', 'MMSI_forehead',
        'motion_freq_dominant_hz', 'depth_displacement_mean', 'temporal_snr_db',
        'texture_lbp', 'glcm_contrast', 'skin_brightness', 'Vci',
        'age', 'bmi', 'n_frames'
    ]
    
    feature_importance_df = pd.DataFrame({
        'feature': feature_columns_list,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print(feature_importance_df.head(10).to_string(index=False))
    
    return model, scaler, test_r2, test_rmse


def save_model(model, scaler, filepath='models/cholesterol_model.pkl'):
    """Save trained model and scaler"""
    print(f"\nSaving model to {filepath}...")
    joblib.dump({
        'model': model,
        'scaler': scaler
    }, filepath)
    print("✓ Model saved successfully")


if __name__ == '__main__':
    # Load dataset
    df = load_dataset('cholesterol_dataset_1000.csv')
    
    # Prepare data
    X, y, feature_columns = prepare_data(df)
    
    # Train model
    model, scaler, r2, rmse = train_model(X, y)
    
    # Save model
    save_model(model, scaler, 'models/cholesterol_model.pkl')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"✓ Test R² Score: {r2:.4f}")
    print(f"✓ Test RMSE: {rmse:.2f} mg/dL")
    print("✓ Model saved to: backend/models/cholesterol_model.pkl")
