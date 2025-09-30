"""
Visualization Agent for the EDA system.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple, Optional
import logging
from utils.prompt_templates import VISUALIZATION_PROMPT
from utils.visualization_helpers import (
    create_histogram, create_boxplot, create_scatter_plot,
    create_correlation_heatmap, create_interactive_histogram,
    create_interactive_scatter, create_time_series_plot
)
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.chains import LLMChain

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VisualizationAgent:
    """
    Agent responsible for generating visualizations.
    """

    def __init__(self, llm: ChatGroq):
        """
        Initialize the Visualization Agent.

        Args:
            llm (ChatGroq): Language model for generating visualization suggestions
        """
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["summary", "request"],
            template=VISUALIZATION_PROMPT
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)
    
    def suggest_visualization(self, summary: Dict[str, Any], request: str) -> str:
        """
        Suggest appropriate visualizations based on user request.
        
        Args:
            summary (Dict[str, Any]): Dataset summary
            request (str): User's visualization request
            
        Returns:
            str: Suggested visualization approach
        """
        return self.chain.run(summary=str(summary), request=request)
    
    def create_distribution_plot(self, df: pd.DataFrame, column: str, 
                                plot_type: str = 'histogram') -> Tuple[plt.Figure, str]:
        """
        Create a distribution plot for a column.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            column (str): Column name
            plot_type (str): Type of plot ('histogram', 'boxplot', 'interactive_histogram')
            
        Returns:
            Tuple[plt.Figure, str]: Figure and plot description
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in dataset.")
        
        if plot_type == 'histogram':
            fig = create_histogram(df, column)
            description = f"Histogram of {column} showing the distribution of values."
        elif plot_type == 'boxplot':
            fig = create_boxplot(df, column)
            description = f"Boxplot of {column} showing quartiles and outliers."
        elif plot_type == 'interactive_histogram':
            fig = create_interactive_histogram(df, column)
            description = f"Interactive histogram of {column} showing the distribution of values."
        else:
            raise ValueError(f"Unsupported plot type: {plot_type}")
        
        return fig, description
    
    def create_scatter_plot(self, df: pd.DataFrame, x_column: str, y_column: str,
                           color_column: Optional[str] = None) -> Tuple[go.Figure, str]:
        """
        Create a scatter plot between two columns.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            x_column (str): X-axis column
            y_column (str): Y-axis column
            color_column (str, optional): Column to use for coloring points
            
        Returns:
            Tuple[go.Figure, str]: Figure and plot description
        """
        if x_column not in df.columns:
            raise ValueError(f"Column '{x_column}' not found in dataset.")
        if y_column not in df.columns:
            raise ValueError(f"Column '{y_column}' not found in dataset.")
        
        fig = create_interactive_scatter(df, x_column, y_column, color_column)
        if color_column:
            description = f"Scatter plot of {y_column} vs {x_column}, colored by {color_column}."
        else:
            description = f"Scatter plot of {y_column} vs {x_column}."
        
        return fig, description
    
    def create_correlation_heatmap(self, df: pd.DataFrame, 
                                  columns: Optional[List[str]] = None) -> Tuple[plt.Figure, str]:
        """
        Create a correlation heatmap.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            columns (List[str], optional): Specific columns to include
            
        Returns:
            Tuple[plt.Figure, str]: Figure and plot description
        """
        fig = create_correlation_heatmap(df, columns)
        if columns:
            description = f"Correlation heatmap for columns: {', '.join(columns)}."
        else:
            description = "Correlation heatmap for all numeric columns."
        
        return fig, description
    
    def create_time_series_plot(self, df: pd.DataFrame, time_column: str, 
                               value_column: str) -> Tuple[plt.Figure, str]:
        """
        Create a time series plot.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            time_column (str): Time column
            value_column (str): Value column
            
        Returns:
            Tuple[plt.Figure, str]: Figure and plot description
        """
        if time_column not in df.columns:
            raise ValueError(f"Column '{time_column}' not found in dataset.")
        if value_column not in df.columns:
            raise ValueError(f"Column '{value_column}' not found in dataset.")
        
        fig = create_time_series_plot(df, time_column, value_column)
        description = f"Time series plot of {value_column} over {time_column}."
        
        return fig, description
    
    def create_visualization_from_request(self, df: pd.DataFrame, request: str, 
                                         summary: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create visualization based on natural language request.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            request (str): User's visualization request
            summary (Dict[str, Any]): Dataset summary
            
        Returns:
            Dict[str, Any]: Visualization results
        """
        # Get AI suggestion for visualization
        suggestion = self.suggest_visualization(summary, request)
        
        # For now, we'll return the suggestion
        # In a full implementation, this would parse the request and create actual visualizations
        return {
            'suggestion': suggestion,
            'request': request
        }

# Example usage
if __name__ == "__main__":
    # This would typically be initialized with an actual LLM
    # viz_agent = VisualizationAgent(llm=ChatOpenAI(temperature=0))
    pass