import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(file_path):
    """Load and preprocess the dataset"""
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df, target_column='churn', min_samples_per_class=2):
    """Preprocess the data: handle missing values, encode categorical variables, etc.
    
    Args:
        df: Input DataFrame
        target_column: Name of the target column
        min_samples_per_class: Minimum number of samples required per class
        
    Returns:
        df: Processed DataFrame
        label_encoders: Dictionary of label encoders for categorical columns
    """
    df = df.copy()
    
    # Check if target column exists
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the dataset")
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna('Unknown', inplace=True)  # Use 'Unknown' for categorical missing values
        else:
            # For numerical columns, use median for missing values
            if df[col].notna().sum() > 0:  # Check if there are non-null values
                df[col].fillna(df[col].median(), inplace=True)
            else:
                # If all values are null, fill with 0
                df[col].fillna(0, inplace=True)
    
    # Check for constant columns and remove them
    constant_columns = [col for col in df.columns if df[col].nunique() == 1]
    if constant_columns:
        print(f"Removing constant columns: {constant_columns}")
        df.drop(columns=constant_columns, inplace=True)
    
    # Check class distribution
    if target_column in df.columns:
        class_counts = df[target_column].value_counts()
        valid_classes = class_counts[class_counts >= min_samples_per_class].index
        
        if len(valid_classes) < len(class_counts):
            # Filter out classes with insufficient samples
            df = df[df[target_column].isin(valid_classes)]
            print(f"Removed {len(class_counts) - len(valid_classes)} classes with fewer than {min_samples_per_class} samples")
            
            if len(valid_classes) < 2:
                raise ValueError(f"After filtering, only {len(valid_classes)} class(es) remain. Need at least 2 classes for classification.")
    
    # Encode categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if target_column in categorical_cols:
        categorical_cols.remove(target_column)
    
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Encode target variable if it's categorical
    if target_column in df.columns and df[target_column].dtype == 'object':
        le_target = LabelEncoder()
        df[target_column] = le_target.fit_transform(df[target_column])
        label_encoders[target_column] = le_target
    
    return df, label_encoders

def prepare_features(df, target_column='churn'):
    """Prepare features and target variable"""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Scale numerical features
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    return X, y, scaler

def split_data(X, y, test_size=0.2, random_state=42, min_samples_per_class=2):
    """Split data into training and testing sets with balanced classes
    
    Args:
        X: Features
        y: Target variable
        test_size: Proportion of the dataset to include in the test split
        random_state: Random seed for reproducibility
        min_samples_per_class: Minimum number of samples required per class
        
    Returns:
        X_train, X_test, y_train, y_test: Split datasets
    """
    # Check if any class has fewer samples than the minimum required
    class_counts = y.value_counts()
    valid_classes = class_counts[class_counts >= min_samples_per_class].index
    
    if len(valid_classes) < len(class_counts):
        # Filter out classes with insufficient samples
        valid_indices = y.isin(valid_classes)
        X = X[valid_indices]
        y = y[valid_indices]
        print(f"Warning: Removed {len(class_counts) - len(valid_classes)} classes with fewer than {min_samples_per_class} samples")
    
    # If only one class remains, use simple split without stratification
    if len(valid_classes) < 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    else:
        # Use stratified split if we have at least 2 classes
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    
    return X_train, X_test, y_train, y_test
