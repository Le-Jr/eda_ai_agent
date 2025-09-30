"""
EDA Analyzer Agent for the EDA system.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import logging
from utils.prompt_templates import (
    EDA_ANALYZER_PROMPT,
    OUTLIER_DETECTION_PROMPT,
    CORRELATION_ANALYSIS_PROMPT
)
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from scipy import stats
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EDAAnalyzerAgent:
    """
    Agent responsible for performing exploratory data analysis.
    """

    def __init__(self, llm: ChatGroq):
        """
        Initialize the EDA Analyzer Agent.

        Args:
            llm (ChatGroq): Language model for generating analyses
        """
        self.llm = llm
        
        # Initialize prompts and chains
        self.eda_prompt = PromptTemplate(
            input_variables=["summary", "question"],
            template=EDA_ANALYZER_PROMPT
        )
        self.eda_chain = LLMChain(llm=self.llm, prompt=self.eda_prompt)
        
        self.outlier_prompt = PromptTemplate(
            input_variables=["column", "stats"],
            template=OUTLIER_DETECTION_PROMPT
        )
        self.outlier_chain = LLMChain(llm=self.llm, prompt=self.outlier_prompt)
        
        self.correlation_prompt = PromptTemplate(
            input_variables=["corr_matrix"],
            template=CORRELATION_ANALYSIS_PROMPT
        )
        self.correlation_chain = LLMChain(llm=self.llm, prompt=self.correlation_prompt)
    
    def describe_dataset(self, df: pd.DataFrame, summary: Dict[str, Any]) -> str:
        """
        Generate a description of the dataset.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            summary (Dict[str, Any]): Dataset summary
            
        Returns:
            str: Dataset description
        """
        question = "Describe the structure and main characteristics of this dataset."
        return self.eda_chain.run(summary=str(summary), question=question)
    
    def get_descriptive_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get descriptive statistics for numeric columns.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            Dict[str, Any]: Descriptive statistics
        """
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_columns:
            return {"message": "No numeric columns found in the dataset."}
        
        stats = df[numeric_columns].describe().to_dict()
        
        # Add additional statistics
        for col in numeric_columns:
            stats[col]['skewness'] = float(df[col].skew())
            stats[col]['kurtosis'] = float(df[col].kurtosis())
            
        return stats
    
    def detect_outliers(self, df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """
        Detect outliers in a numeric column.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            column (str): Column name
            
        Returns:
            Dict[str, Any]: Outlier detection results
        """
        if column not in df.columns:
            return {"error": f"Column '{column}' not found in dataset."}
        
        if df[column].dtype not in ['int64', 'float64']:
            return {"error": f"Column '{column}' is not numeric."}
        
        # Basic statistics
        stats = {
            'mean': float(df[column].mean()),
            'median': float(df[column].median()),
            'std': float(df[column].std()),
            'min': float(df[column].min()),
            'max': float(df[column].max()),
            'q1': float(df[column].quantile(0.25)),
            'q3': float(df[column].quantile(0.75))
        }
        
        # Calculate IQR
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        
        # Define outlier bounds
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Identify outliers
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)][column].tolist()
        
        stats['outlier_bounds'] = {
            'lower': float(lower_bound),
            'upper': float(upper_bound)
        }
        stats['outlier_count'] = len(outliers)
        stats['outlier_percentage'] = len(outliers) / len(df) * 100
        
        # Get AI analysis of outliers
        ai_analysis = self.outlier_chain.run(column=column, stats=str(stats))
        
        return {
            'statistics': stats,
            'outliers': outliers[:10],  # Limit to first 10 for display
            'ai_analysis': ai_analysis
        }
    
    def analyze_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze missing values in the dataset.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            Dict[str, Any]: Missing value analysis
        """
        missing_data = df.isnull().sum()
        missing_percent = 100 * missing_data / len(df)
        
        missing_df = pd.DataFrame({
            'missing_count': missing_data,
            'missing_percentage': missing_percent
        }).sort_values('missing_percentage', ascending=False)
        
        missing_df = missing_df[missing_df['missing_count'] > 0]
        
        return {
            'missing_data': missing_df.to_dict(),
            'total_missing': int(missing_data.sum()),
            'columns_with_missing': missing_df.index.tolist()
        }
    
    def analyze_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze correlations between numeric variables.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            Dict[str, Any]: Correlation analysis
        """
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_columns) < 2:
            return {"message": "Need at least 2 numeric columns to compute correlations."}
        
        # Compute correlation matrix
        corr_matrix = df[numeric_columns].corr()
        
        # Get AI analysis of correlations
        ai_analysis = self.correlation_chain.run(corr_matrix=corr_matrix.to_string())
        
        # Find strongest correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                correlation = corr_matrix.iloc[i, j]
                corr_pairs.append({
                    'column1': col1,
                    'column2': col2,
                    'correlation': float(correlation)
                })
        
        # Sort by absolute correlation value
        corr_pairs.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        return {
            'correlation_matrix': corr_matrix.to_dict(),
            'strongest_correlations': corr_pairs[:10],  # Top 10 correlations
            'ai_analysis': ai_analysis
        }
    
    def analyze_temporal_patterns(self, df: pd.DataFrame, time_column: str) -> Dict[str, Any]:
        """
        Analyze temporal patterns in the dataset.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            time_column (str): Time column name
            
        Returns:
            Dict[str, Any]: Temporal pattern analysis
        """
        if time_column not in df.columns:
            return {"error": f"Column '{time_column}' not found in dataset."}
        
        try:
            # Convert to datetime if not already
            if df[time_column].dtype != 'datetime64[ns]':
                df[time_column] = pd.to_datetime(df[time_column])
            
            # Sort by time
            df_sorted = df.sort_values(time_column)
            
            # Extract time components
            df_sorted['year'] = df_sorted[time_column].dt.year
            df_sorted['month'] = df_sorted[time_column].dt.month
            df_sorted['day'] = df_sorted[time_column].dt.day
            df_sorted['hour'] = df_sorted[time_column].dt.hour
            
            # Analyze patterns
            temporal_patterns = {
                'yearly_counts': df_sorted['year'].value_counts().to_dict(),
                'monthly_counts': df_sorted['month'].value_counts().to_dict(),
                'daily_counts': df_sorted['day'].value_counts().to_dict()
            }
            
            # If there are numeric columns, analyze their trends over time
            numeric_columns = df_sorted.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_columns:
                numeric_columns = [col for col in numeric_columns if col not in ['year', 'month', 'day', 'hour']]
                if numeric_columns:
                    trends = {}
                    for col in numeric_columns[:3]:  # Limit to first 3 for performance
                        # Group by year and calculate mean
                        yearly_avg = df_sorted.groupby('year')[col].mean()
                        trends[col] = {
                            'yearly_average': yearly_avg.to_dict()
                        }
                    temporal_patterns['trends'] = trends
            
            return temporal_patterns
            
        except Exception as e:
            return {"error": f"Error analyzing temporal patterns: {str(e)}"}

# Example usage
if __name__ == "__main__":
    # This would typically be initialized with an actual LLM
    # analyzer_agent = EDAAnalyzerAgent(llm=ChatOpenAI(temperature=0))
    pass