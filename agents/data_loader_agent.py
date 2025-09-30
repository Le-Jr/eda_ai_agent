"""
Data Loader Agent for the EDA system.
"""

import pandas as pd
from typing import Dict, Any
import logging
from utils.data_preprocessing import (
    load_csv_with_encoding,
    infer_data_types,
    handle_missing_values,
    get_data_summary
)
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from utils.prompt_templates import DATA_LOADER_PROMPT
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoaderAgent:
    """
    Agent responsible for loading and validating CSV data.
    """

    def __init__(self, llm: ChatGroq):
        """
        Initialize the Data Loader Agent.

        Args:
            llm (ChatGroq): Language model for generating summaries
        """
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["summary"],
            template=DATA_LOADER_PROMPT
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)
    
    def load_and_validate_data(self, file_path: str) -> Dict[str, Any]:
        """
        Load and validate CSV data.
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            Dict[str, Any]: Dictionary containing the loaded data and validation info
        """
        try:
            logger.info(f"Loading data from {file_path}")
            
            # Load CSV with encoding detection
            df = load_csv_with_encoding(file_path)
            
            # Infer data types
            df = infer_data_types(df)
            
            # Handle missing values
            df = handle_missing_values(df)
            
            # Generate data summary
            summary = get_data_summary(df)
            
            # Generate AI summary
            ai_summary = self.chain.run(summary=str(summary))
            
            logger.info(f"Data loaded successfully: {summary['shape'][0]} rows, {summary['shape'][1]} columns")
            
            return {
                'dataframe': df,
                'summary': summary,
                'ai_summary': ai_summary,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            return {
                'dataframe': None,
                'summary': None,
                'ai_summary': None,
                'status': 'error',
                'error_message': str(e)
            }
    
    def get_basic_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get basic information about the dataset.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            Dict[str, Any]: Basic information about the dataset
        """
        return {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isna().sum().to_dict()
        }

# Example usage
if __name__ == "__main__":
    # This would typically be initialized with an actual LLM
    # loader_agent = DataLoaderAgent(llm=ChatOpenAI(temperature=0))
    pass