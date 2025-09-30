"""
Main Streamlit interface for the EDA Agent.
"""
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import streamlit as st
import pandas as pd
import hashlib
import json
from typing import Dict, Any, List
import logging
from dotenv import load_dotenv
# Original ChatOpenAI import replaced by ChatGroq
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import our agents
try:
    from agents.data_loader_agent import DataLoaderAgent
    from agents.eda_analyzer_agent import EDAAnalyzerAgent
    from agents.visualization_agent import VisualizationAgent
    from agents.conclusion_agent import ConclusionAgent
    from memory.conversation_memory import ConversationMemory
    from memory.analysis_cache import analysis_cache
    # from langchain_openai import ChatOpenAI
    from langchain_groq import ChatGroq
    AGENTS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Could not import agents: {e}")
    AGENTS_AVAILABLE = False

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
    st.session_state.df = None
    st.session_state.summary = None
    st.session_state.session_id = hashlib.md5(os.urandom(16)).hexdigest()
    st.session_state.analysis_history = []
    st.session_state.dataset_hash = None
    st.session_state.conversation_memory = None

def initialize_agents():
    """Initialize agents with the LLM."""
    if not AGENTS_AVAILABLE:
        return None, None, None, None

    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.warning("Groq API key not found. Please set GROQ_API_KEY in .env file.")
            return None, None, None, None 

        # llm = ChatOpenAI(temperature=0, openai_api_key=api_key)
        llm = ChatGroq(temperature=0, groq_api_key=api_key, model="openai/gpt-oss-120b")
        data_loader_agent = DataLoaderAgent(llm)
        
        # ADICIONE ESTAS LINHAS:
        if AGENTS_AVAILABLE and st.session_state.conversation_memory is None:
            try:
                st.session_state.conversation_memory = ConversationMemory()
            except Exception as e:
                logger.warning(f"Could not initialize conversation memory: {e}")
                st.session_state.conversation_memory = None
        eda_analyzer_agent = EDAAnalyzerAgent(llm)
        viz_agent = VisualizationAgent(llm)
        conclusion_agent = ConclusionAgent(llm)
        return data_loader_agent, eda_analyzer_agent, viz_agent, conclusion_agent
    except Exception as e:
        logger.error(f"Error initializing agents: {str(e)}")
        st.error(f"Error initializing agents: {str(e)}")
        return None, None, None, None
def main():
    # Configuração da página
    st.set_page_config(
        page_title="EDA Agent",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

   

    # Cabeçalho principal
    st.markdown('<h1 class="main-header">🤖 EDA Agent - Autonomous Data Analysis</h1>', unsafe_allow_html=True)
    st.markdown("---")

    st.title("🤖 EDA Agent - Autonomous Data Analysis")
    st.markdown("---")

    # Initialize sidebar
    with st.sidebar:
        st.header("📁 Data Upload")
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

        st.header("⚙️ Settings")
        temperature = st.slider("Analysis Creativity", 0.0, 1.0, 0.0, 0.1)
        max_rows = st.number_input("Max Rows for Display", 100, 10000, 1000)

        st.header("ℹ️ About")
        st.markdown("""
        This autonomous EDA agent can:
        - Load and validate CSV data
        - Perform statistical analysis
        - Generate visualizations
        - Provide insights and conclusions

        Upload a CSV file to get started!
        """)

    # Initialize agents
    data_loader_agent, eda_analyzer_agent, viz_agent, conclusion_agent = initialize_agents()

    # Handle file upload
    if uploaded_file is not None:
        if not st.session_state.data_loaded:
            with st.spinner("Loading and analyzing your data..."):
                try:
                    # Save uploaded file temporarily
                    with open("temp_uploaded_file.csv", "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    if data_loader_agent:
                        result = data_loader_agent.load_and_validate_data("temp_uploaded_file.csv")
                    else:
                        # Fallback for demo purposes
                        df = pd.read_csv("temp_uploaded_file.csv")
                        result = {
                            'dataframe': df,
                            'summary': {
                                'shape': df.shape,
                                'columns': list(df.columns),
                                'dtypes': df.dtypes.to_dict(),
                                'missing_values': df.isna().sum().to_dict(),
                                'numeric_columns': df.select_dtypes(include=['number']).columns.tolist(),
                                'categorical_columns': df.select_dtypes(exclude=['number']).columns.tolist()
                            },
                            'ai_summary': "Dataset loaded successfully. This is a placeholder summary since OpenAI API key is not configured.",
                            'status': 'success'
                        }

                    if result['status'] == 'success':
                        st.session_state.df = result['dataframe']
                        st.session_state.summary = result['summary']
                        st.session_state.data_loaded = True
                        st.session_state.dataset_hash = hashlib.md5(
                            pd.util.hash_pandas_object(st.session_state.df, index=True).values
                        ).hexdigest()
                        st.success("Data loaded successfully!")
                        os.remove("temp_uploaded_file.csv")
                    else:
                        st.error(f"Error loading data: {result.get('error_message', 'Unknown error')}")
                        if os.path.exists("temp_uploaded_file.csv"):
                            os.remove("temp_uploaded_file.csv")
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
                    logger.error(f"Error processing file: {str(e)}")
                    if os.path.exists("temp_uploaded_file.csv"):
                        os.remove("temp_uploaded_file.csv")

    # Main content area
    if st.session_state.data_loaded and st.session_state.df is not None:
        # Display dataset info
        st.header("📋 Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", st.session_state.summary['shape'][0])
        with col2:
            st.metric("Columns", st.session_state.summary['shape'][1])
        with col3:
            total_missing = sum(st.session_state.summary['missing_values'].values())
            st.metric("Missing Values", total_missing)

        # Display basic info
        with st.expander("Dataset Information", expanded=True):
            st.write("**Column Types:**")
            st.json({k: str(v) for k, v in st.session_state.summary['dtypes'].items()})

            st.write("**Missing Values:**")
            missing_data = {k: v for k, v in st.session_state.summary['missing_values'].items() if v > 0}
            if missing_data:
                st.json(missing_data)
            else:
                st.info("No missing values found.")

        # Display data sample
        st.subheader("Data Sample")
        st.dataframe(st.session_state.df.head(max_rows))

        # Chat interface for asking questions
        st.header("💬 Ask Questions About Your Data")

        # Display chat history
        for i, analysis in enumerate(st.session_state.analysis_history):
            with st.chat_message("user"):
                st.write(analysis['question'])
            with st.chat_message("assistant"):
                st.write(analysis['result'])
                if 'figure' in analysis:
                    st.pyplot(analysis['figure'])

        # User input
        user_question = st.chat_input("Ask a question about your data...")

        if user_question:
            # Display user message
            with st.chat_message("user"):
                st.write(user_question)

            # Process the question
            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    try:
                        if eda_analyzer_agent and data_loader_agent:
                            # Get conversation context
                            conversation_ctx = None
                            if st.session_state.conversation_memory is not None:  # ADICIONE ESTA VERIFICAÇÃO
                            # if "conversation_memory" in st.session_state and st.session_state.conversation_memory:
                                try:
                                    conversation_ctx = st.session_state.conversation_memory.get_conversation_history(
                                        st.session_state.session_id, limit=5
                                    )
                                except Exception:
                                    # Fallback if memory backend does not support get_conversation_history
                                    conversation_ctx = []

                            if conversation_ctx:
                                # Prepend conversation context to the user question so downstream
                                # agents and cache keys include it.
                                # Build a single string representation of recent messages.
                                try:
                                    if isinstance(conversation_ctx, (list, tuple)):
                                        ctx_text = "\n".join(
                                            f"{m.get('role', m[0])}: {m.get('content', m[1])}" if isinstance(m, dict) else f"{m[0]}: {m[1]}"
                                            for m in conversation_ctx
                                        )
                                    else:
                                        ctx_text = str(conversation_ctx)
                                except Exception:
                                    ctx_text = str(conversation_ctx)

                                # update the user_question used for processing/cache to include context
                                user_question = f"[Conversation Context]\n{ctx_text}\n\n[User Question]\n{user_question}"

                            # Check if we have a cached result
                            cached_result = analysis_cache.get_cached_result(
                                st.session_state.dataset_hash,
                                f"question_{user_question}"
                            )

                            if cached_result:
                                response = cached_result
                                st.write("*(Retrieved from cache)*")
                            else:
                                # Generate new analysis
                                if "describe" in user_question.lower() or "structure" in user_question.lower():
                                    response = eda_analyzer_agent.describe_dataset(
                                        st.session_state.df,
                                        st.session_state.summary
                                    )
                                elif "statistic" in user_question.lower():
                                    stats = eda_analyzer_agent.get_descriptive_statistics(st.session_state.df)
                                    response = f"Descriptive Statistics:\n\n{json.dumps(stats, indent=2)}"
                                elif "missing" in user_question.lower():
                                    missing_analysis = eda_analyzer_agent.analyze_missing_values(st.session_state.df)
                                    response = f"Missing Value Analysis:\n\n{json.dumps(missing_analysis, indent=2)}"
                                elif "correlat" in user_question.lower():
                                    corr_analysis = eda_analyzer_agent.analyze_correlations(st.session_state.df)
                                    response = f"Correlation Analysis:\n\n{json.dumps(corr_analysis, indent=2)}"
                                elif "outlier" in user_question.lower():
                                    # Try to extract column name from question
                                    numeric_cols = st.session_state.summary['numeric_columns']
                                    column = None
                                    for col in numeric_cols:
                                        if col.lower() in user_question.lower():
                                            column = col
                                            break
                                    if not column and numeric_cols:
                                        column = numeric_cols[0]  # Default to first numeric column

                                    if column:
                                        outlier_analysis = eda_analyzer_agent.detect_outliers(st.session_state.df, column)
                                        response = f"Outlier Analysis for {column}:\n\n{json.dumps(outlier_analysis, indent=2)}"
                                    else:
                                        response = "Please specify a numeric column for outlier analysis."
                                else:
                                    # General question
                                    response = "I'm an EDA agent specialized in data analysis. Please ask specific questions about your data such as:\n- 'Describe the dataset structure'\n- 'Show descriptive statistics'\n- 'Analyze missing values'\n- 'Find correlations'\n- 'Detect outliers in [column name]'"

                            # Cache the result
                            analysis_cache.cache_result(
                                st.session_state.dataset_hash,
                                f"question_{user_question}",
                                response
                            )
                        else:
                            # Fallback for demo purposes
                            response = f"This is a placeholder response to your question: '{user_question}'. In a full implementation with OpenAI API key configured, the EDA agent would provide a detailed analysis."

                        st.write(response)

                        # Add to history
                        st.session_state.analysis_history.append({
                            'question': user_question,
                            'result': response
                        })
                        if st.session_state.conversation_memory is not None:  # ADICIONE ESTA VERIFICAÇÃO
                            # Save to conversation memory
                            st.session_state.conversation_memory.add_message(
                                st.session_state.session_id, "user", user_question
                            )
                            st.session_state.conversation_memory.add_message(
                                st.session_state.session_id, "assistant", response
                            )

                    except Exception as e:
                        st.error(f"Error processing question: {str(e)}")
                        logger.error(f"Error processing question: {str(e)}")

        # Visualization section
        st.header("📊 Visualizations")

        # Check if we have visualization agent
        if viz_agent:
            viz_tab1, viz_tab2 = st.tabs(["Quick Visualizations", "Custom Requests"])

            with viz_tab1:
                viz_option = st.selectbox(
                    "Select Visualization Type",
                    ["Distribution Plot", "Correlation Heatmap", "Scatter Plot", "Time Series"]
                )

                if viz_option == "Distribution Plot":
                    column = st.selectbox("Select Column", st.session_state.df.columns)
                    plot_type = st.selectbox("Plot Type", ["histogram", "boxplot"])
                    if st.button("Generate Distribution Plot"):
                        try:
                            with st.spinner("Generating plot..."):
                                fig, desc = viz_agent.create_distribution_plot(
                                    st.session_state.df, column, plot_type
                                )
                                st.pyplot(fig)
                                st.write(desc)
                        except Exception as e:
                            st.error(f"Error generating plot: {str(e)}")

                elif viz_option == "Correlation Heatmap":
                    if st.button("Generate Correlation Heatmap"):
                        try:
                            with st.spinner("Generating plot..."):
                                fig, desc = viz_agent.create_correlation_heatmap(st.session_state.df)
                                st.pyplot(fig)
                                st.write(desc)
                        except Exception as e:
                            st.error(f"Error generating plot: {str(e)}")

                elif viz_option == "Scatter Plot":
                    numeric_cols = st.session_state.summary['numeric_columns']
                    if len(numeric_cols) >= 2:
                        x_col = st.selectbox("X-axis", numeric_cols, key="scatter_x")
                        y_col = st.selectbox("Y-axis", [col for col in numeric_cols if col != x_col], key="scatter_y")
                        if st.button("Generate Scatter Plot"):
                            try:
                                with st.spinner("Generating plot..."):
                                    fig, desc = viz_agent.create_scatter_plot(
                                        st.session_state.df, x_col, y_col
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                                    st.write(desc)
                            except Exception as e:
                                st.error(f"Error generating plot: {str(e)}")
                    else:
                        st.warning("Need at least 2 numeric columns for scatter plot.")

                elif viz_option == "Time Series":
                    all_cols = list(st.session_state.df.columns)
                    time_cols = [col for col in all_cols if 'date' in col.lower() or 'time' in col.lower()]
                    numeric_cols = st.session_state.summary['numeric_columns']

                    if time_cols and numeric_cols:
                        time_col = st.selectbox("Time Column", time_cols)
                        value_col = st.selectbox("Value Column", numeric_cols)
                        if st.button("Generate Time Series Plot"):
                            try:
                                with st.spinner("Generating plot..."):
                                    fig, desc = viz_agent.create_time_series_plot(
                                        st.session_state.df, time_col, value_col
                                    )
                                    st.pyplot(fig)
                                    st.write(desc)
                            except Exception as e:
                                st.error(f"Error generating plot: {str(e)}")
                    else:
                        st.warning("Need time and numeric columns for time series plot.")

            with viz_tab2:
                viz_request = st.text_input("Describe the visualization you want")
                if st.button("Generate Visualization"):
                    if viz_request:
                        try:
                            with st.spinner("Processing visualization request..."):
                                viz_result = viz_agent.create_visualization_from_request(
                                    st.session_state.df, viz_request, st.session_state.summary
                                )
                                st.write(viz_result['suggestion'])
                        except Exception as e:
                            st.error(f"Error processing visualization request: {str(e)}")
                    else:
                        st.warning("Please describe what visualization you want.")
        else:
            st.info("Visualization features will be available when OpenAI API key is configured.")

        # Conclusions section
        st.header("🔍 Key Insights")
        if conclusion_agent:
            if st.button("Generate Comprehensive Analysis"):
                with st.spinner("Generating comprehensive analysis..."):
                    try:
                        conclusions = conclusion_agent.generate_conclusions(
                            st.session_state.summary,
                            st.session_state.analysis_history
                        )
                        st.write(conclusions)

                        # Also show executive summary
                        st.subheader("Executive Summary")
                        exec_summary = conclusion_agent.generate_executive_summary(st.session_state.summary)
                        st.write(exec_summary)
                    except Exception as e:
                        st.error(f"Error generating conclusions: {str(e)}")
        else:
            st.info("Comprehensive analysis will be available when OpenAI API key is configured.")
    else:
        # Welcome message
        st.info("👈 Upload a CSV file to get started with autonomous data analysis!")
        st.markdown("""
        ### Features:
        - **Data Loading**: Automatic CSV parsing with encoding detection
        - **Statistical Analysis**: Comprehensive descriptive statistics
        - **Visualization**: Interactive charts and plots
        - **Insight Generation**: AI-powered conclusions and recommendations

        ### How to Use:
        1. Upload a CSV file using the sidebar
        2. Ask questions about your data in the chat interface
        3. Generate visualizations with the visualization tools
        4. Get comprehensive insights and recommendations
        """)

        # Show demo instructions if API key is missing
        if not os.getenv("OPENAI_API_KEY"):
            st.warning("""
            **API Key Not Configured**: To use the full AI-powered features, please:
            1. Get a Groq API key from https://console.groq.com/
            2. Add it to your `.env` file as `OPENAI_API_KEY=your_key_here`
            3. Restart the application
            """)
            """API Key Not Configured**: To use the full AI-powered features, please:
            1. Get an OpenAI API key from https://platform.openai.com/
            2. Add it to your `.env` file as `OPENAI_API_KEY=your_key_here`
            3. Restart the application
            """

if __name__ == "__main__":
    main()