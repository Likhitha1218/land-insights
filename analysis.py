import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def classify_land_holdings(df):
    bins = [0, 2, 10, np.inf]
    labels = ["Small", "Medium", "Large"]
    df["land_category"] = pd.cut(df["land_size_ha"], bins=bins, labels=labels, right=False)
    return df

def analyze_irrigation(df):
    stats = df.groupby("irrigation_type").agg(
        farmer_count=("farmer_id", "count"),
        avg_land_ha=("land_size_ha", "mean"),
        avg_ndvi=("ndvi_mean", "mean")
    ).reset_index()
    return stats

def prepare_ml_features(df):
    df_ml = df.copy()
    # Encode categorical
    le_irr = LabelEncoder()
    df_ml["irrigation_encoded"] = le_irr.fit_transform(df_ml["irrigation_type"])
    
    le_crop = LabelEncoder()
    df_ml["crop_encoded"] = le_crop.fit_transform(df_ml["crop_type"])
    
    features = ["land_size_ha", "irrigation_encoded", "ndvi_mean", "ndvi_std", "peak_month"]
    X = df_ml[features]
    y = df_ml["crop_encoded"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, le_crop, features

def train_crop_model(df):
    X_train, X_test, y_train, y_test, le_crop, features = prepare_ml_features(df)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le_crop.classes_, output_dict=True)
    
    # Feature importance
    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    
    return model, acc, report, importances, le_crop