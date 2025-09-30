"""
Visualization helpers for the EDA agent.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, List, Tuple
import numpy as np

def create_histogram(df: pd.DataFrame, column: str, bins: int = 30) -> plt.Figure:
    """
    Create a histogram for a numeric column.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        column (str): Column name
        bins (int): Number of bins
        
    Returns:
        plt.Figure: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df[column].dropna(), bins=bins, edgecolor='black', alpha=0.7)
    ax.set_xlabel(column)
    ax.set_ylabel('Frequency')
    ax.set_title(f'Distribution of {column}')
    ax.grid(True, alpha=0.3)
    return fig

def create_boxplot(df: pd.DataFrame, column: str) -> plt.Figure:
    """
    Create a boxplot for a numeric column.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        column (str): Column name
        
    Returns:
        plt.Figure: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(df[column].dropna())
    ax.set_ylabel(column)
    ax.set_title(f'Boxplot of {column}')
    ax.grid(True, alpha=0.3)
    return fig

def create_scatter_plot(df: pd.DataFrame, x_column: str, y_column: str) -> plt.Figure:
    """
    Create a scatter plot between two numeric columns.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        x_column (str): X-axis column name
        y_column (str): Y-axis column name
        
    Returns:
        plt.Figure: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df[x_column], df[y_column], alpha=0.6)
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)
    ax.set_title(f'{y_column} vs {x_column}')
    ax.grid(True, alpha=0.3)
    return fig

def create_correlation_heatmap(df: pd.DataFrame, columns: Optional[List[str]] = None) -> plt.Figure:
    """
    Create a correlation heatmap for numeric columns.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        columns (List[str], optional): Specific columns to include
        
    Returns:
        plt.Figure: Matplotlib figure
    """
    if columns:
        corr_data = df[columns].corr()
    else:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        corr_data = df[numeric_columns].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, ax=ax)
    ax.set_title('Correlation Matrix')
    return fig

def create_interactive_histogram(df: pd.DataFrame, column: str) -> go.Figure:
    """
    Create an interactive histogram using Plotly.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        column (str): Column name
        
    Returns:
        go.Figure: Plotly figure
    """
    fig = px.histogram(df, x=column, title=f'Distribution of {column}')
    fig.update_layout(
        xaxis_title=column,
        yaxis_title='Frequency',
        showlegend=False
    )
    return fig

def create_interactive_scatter(df: pd.DataFrame, x_column: str, y_column: str, 
                              color_column: Optional[str] = None) -> go.Figure:
    """
    Create an interactive scatter plot using Plotly.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        x_column (str): X-axis column name
        y_column (str): Y-axis column name
        color_column (str, optional): Column to use for coloring points
        
    Returns:
        go.Figure: Plotly figure
    """
    if color_column:
        fig = px.scatter(df, x=x_column, y=y_column, color=color_column,
                        title=f'{y_column} vs {x_column}')
    else:
        fig = px.scatter(df, x=x_column, y=y_column,
                        title=f'{y_column} vs {x_column}')
    
    fig.update_layout(
        xaxis_title=x_column,
        yaxis_title=y_column
    )
    return fig

def create_time_series_plot(df: pd.DataFrame, time_column: str, value_column: str) -> plt.Figure:
    """
    Create a time series plot.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        time_column (str): Time column name
        value_column (str): Value column name
        
    Returns:
        plt.Figure: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df[time_column], df[value_column], marker='o', linestyle='-', markersize=3)
    ax.set_xlabel(time_column)
    ax.set_ylabel(value_column)
    ax.set_title(f'{value_column} over time')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig