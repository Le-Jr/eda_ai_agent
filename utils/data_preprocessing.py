"""
Data preprocessing utilities for the EDA agent.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import chardet
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def detect_encoding(file_path: str) -> str:
    """
    Detect the encoding of a CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        str: Detected encoding
    """
    with open(file_path, 'rb') as f:
        result = chardet.detect(f.read(100000))
    return result['encoding']

def load_csv_with_encoding(file_path: str) -> pd.DataFrame:
    """
    Load a CSV file with automatic encoding detection.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded DataFrame
    """
    try:
        # Try UTF-8 first
        return pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            # Try with detected encoding
            encoding = detect_encoding(file_path)
            logger.info(f"Detected encoding: {encoding}")
            return pd.read_csv(file_path, encoding=encoding)
        except Exception as e:
            logger.error(f"Error loading CSV with detected encoding: {e}")
            # Try with error handling
            return pd.read_csv(file_path, encoding='utf-8', errors='ignore')

def infer_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Intelligently infer and convert data types.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        
    Returns:
        pd.DataFrame: DataFrame with inferred data types
    """
    df_copy = df.copy()
    
    for column in df_copy.columns:
        # Try to convert to numeric
        if df_copy[column].dtype == 'object':
            # Check if it's a numeric column stored as string
            numeric_series = pd.to_numeric(df_copy[column], errors='coerce')
            if not numeric_series.isna().all():
                # If most values are numeric, convert to numeric
                non_nan_count = numeric_series.notna().sum()
                if non_nan_count / len(numeric_series) > 0.8:  # 80% threshold
                    df_copy[column] = numeric_series
                    continue
            
            # Try to convert to datetime
            try:
                if df_copy[column].dtype == 'object':
                    datetime_series = pd.to_datetime(df_copy[column], errors='coerce')
                    if datetime_series.notna().sum() / len(datetime_series) > 0.8:  # 80% threshold
                        df_copy[column] = datetime_series
            except:
                pass
                
    return df_copy

def handle_missing_values(df: pd.DataFrame, strategy: str = 'auto') -> pd.DataFrame:
    """
    Handle missing values in the DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        strategy (str): Strategy for handling missing values ('auto', 'drop', 'fill')
        
    Returns:
        pd.DataFrame: DataFrame with handled missing values
    """
    df_copy = df.copy()
    
    if strategy == 'auto':
        for column in df_copy.columns:
            if df_copy[column].isna().sum() > 0:
                if df_copy[column].dtype in ['int64', 'float64']:
                    # For numeric columns, fill with median
                    df_copy[column] = df_copy[column].fillna(df_copy[column].median())
                else:
                    # For categorical columns, fill with mode
                    mode_value = df_copy[column].mode()
                    if not mode_value.empty:
                        df_copy[column] = df_copy[column].fillna(mode_value[0])
                    else:
                        # If no mode, fill with 'Unknown'
                        df_copy[column] = df_copy[column].fillna('Unknown')
    elif strategy == 'drop':
        df_copy = df_copy.dropna()
    elif strategy == 'fill':
        # Fill numeric with mean, categorical with mode
        for column in df_copy.columns:
            if df_copy[column].isna().sum() > 0:
                if df_copy[column].dtype in ['int64', 'float64']:
                    df_copy[column] = df_copy[column].fillna(df_copy[column].mean())
                else:
                    mode_value = df_copy[column].mode()
                    if not mode_value.empty:
                        df_copy[column] = df_copy[column].fillna(mode_value[0])
    
    return df_copy

def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Generate a summary of the DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        
    Returns:
        dict: Summary information
    """
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isna().sum().to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(exclude=[np.number]).columns.tolist()
    }
    
    return summary