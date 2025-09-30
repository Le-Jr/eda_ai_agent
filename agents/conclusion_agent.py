"""
Conclusion Agent for the EDA system.
"""

from typing import Dict, Any, List
import logging
from utils.prompt_templates import CONCLUSION_PROMPT
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConclusionAgent:
    """
    Agent responsible for synthesizing insights and generating conclusions.
    """

    def __init__(self, llm: ChatGroq):
        """
        Initialize the Conclusion Agent.

        Args:
            llm (ChatGroq): Language model for generating conclusions
        """
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["summary", "history"],
            template=CONCLUSION_PROMPT
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)
    
    def generate_conclusions(self, summary: Dict[str, Any], 
                           analysis_history: List[Dict[str, Any]]) -> str:
        """
        Generate comprehensive conclusions based on analysis history.
        
        Args:
            summary (Dict[str, Any]): Dataset summary
            analysis_history (List[Dict[str, Any]]): History of analyses performed
            
        Returns:
            str: Generated conclusions and recommendations
        """
        # Format analysis history for the prompt
        history_str = "\n".join([
            f"Question: {analysis.get('question', 'N/A')}\n"
            f"Analysis: {analysis.get('result', 'N/A')[:200]}..."  # Truncate for prompt length
            for analysis in analysis_history
        ])
        
        try:
            conclusions = self.chain.run(summary=str(summary), history=history_str)
            return conclusions
        except Exception as e:
            logger.error(f"Error generating conclusions: {str(e)}")
            return f"Unable to generate conclusions due to an error: {str(e)}"
    
    def generate_executive_summary(self, summary: Dict[str, Any]) -> str:
        """
        Generate an executive summary of the dataset.
        
        Args:
            summary (Dict[str, Any]): Dataset summary
            
        Returns:
            str: Executive summary
        """
        shape = summary.get('shape', ('Unknown', 'Unknown'))
        numeric_cols = len(summary.get('numeric_columns', []))
        categorical_cols = len(summary.get('categorical_columns', []))
        
        return (
            f"Dataset Summary:\n"
            f"- Size: {shape[0]} rows × {shape[1]} columns\n"
            f"- Numeric Columns: {numeric_cols}\n"
            f"- Categorical Columns: {categorical_cols}\n"
            f"- Missing Values: {sum(summary.get('missing_values', {}).values())}\n\n"
            f"This dataset has been analyzed for patterns, relationships, and insights. "
            f"Use the EDA agent to explore specific aspects of the data."
        )
    
    def identify_key_insights(self, summary: Dict[str, Any], 
                            analysis_results: List[Dict[str, Any]]) -> List[str]:
        """
        Identify key insights from the analysis results.
        
        Args:
            summary (Dict[str, Any]): Dataset summary
            analysis_results (List[Dict[str, Any]]): Analysis results
            
        Returns:
            List[str]: Key insights
        """
        insights = []
        
        # Add insights based on summary
        shape = summary.get('shape', (0, 0))
        if shape[0] > 100000:
            insights.append("Large dataset detected (>100K rows) - sampling may be needed for some visualizations.")
        
        missing_values = summary.get('missing_values', {})
        high_missing = [col for col, count in missing_values.items() if count > shape[0] * 0.5]
        if high_missing:
            insights.append(f"High missing values detected in columns: {', '.join(high_missing)}")
        
        # Add insights from analysis results
        for result in analysis_results:
            if 'outliers' in result and result['outliers'].get('outlier_percentage', 0) > 5:
                insights.append(f"Column '{result['column']}' has a high percentage of outliers ({result['outliers']['outlier_percentage']:.2f}%)")
            
            if 'correlations' in result:
                strong_corrs = [c for c in result['correlations'] if abs(c['correlation']) > 0.7]
                if strong_corrs:
                    insights.append(f"Found {len(strong_corrs)} strong correlations (|r| > 0.7)")
        
        return insights

# Example usage
if __name__ == "__main__":
    # This would typically be initialized with an actual LLM
    # conclusion_agent = ConclusionAgent(llm=ChatOpenAI(temperature=0))
    pass