# EDA Agent - Autonomous Exploratory Data Analysis

An intelligent agent powered by LangChain and OpenAI GPT-4 that performs automated exploratory data analysis on any CSV dataset.

## Features

- **Data Loading**: Automatic CSV loading with encoding detection and data validation
- **Statistical Analysis**: Comprehensive statistical analysis and pattern detection
- **Visualization**: Automatic generation of relevant charts and plots
- **Insight Generation**: AI-powered conclusions and recommendations
- **Memory System**: Persistent analysis history and conversation context

## Requirements

- Python 3.8+
- OpenAI API key (for full AI-powered features)

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/Le-Jr/eda_ai_agent.git
   cd eda_agent
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up your OpenAI API key:
   ```bash
   cp .env.example .env
   # Edit .env file and add your OpenAI API key
   ```

## Usage

### Quick Start

Run the application using the startup script:

**On macOS/Linux:**
```bash
./start.sh
```

**On Windows:**
```bash
start.bat
```

Or run manually:
```bash
streamlit run interface/streamlit_app.py
```

### Testing

Create sample data and test the components:
```bash
python test_eda_agent.py
```

## Project Structure

```
eda_agent/
├── agents/
│   ├── data_loader_agent.py     # Data loading and validation
│   ├── eda_analyzer_agent.py    # Statistical analysis
│   ├── visualization_agent.py   # Chart generation
│   └── conclusion_agent.py      # Insight synthesis
├── memory/
│   ├── conversation_memory.py   # Conversation context
│   └── analysis_cache.py        # Analysis caching
├── utils/
│   ├── data_preprocessing.py    # Data preprocessing utilities
│   ├── prompt_templates.py      # Prompt templates
│   └── visualization_helpers.py # Visualization helpers
├── interface/
│   └── streamlit_app.py         # Main Streamlit interface
├── requirements.txt
├── README.md
├── .env.example
├── start.sh
└── start.bat
```

## Configuration

Set the following environment variables in your `.env` file:

```
OPENAI_API_KEY=your_openai_api_key
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
LOG_LEVEL=INFO
DATABASE_PATH=./memory/eda_memory.db
```

## Features in Detail

### Data Loader Agent
- Automatic CSV encoding detection
- Intelligent data type inference
- Missing value handling
- Data validation and summary generation

### EDA Analyzer Agent
- Descriptive statistics
- Outlier detection
- Correlation analysis
- Missing value analysis
- Temporal pattern detection

### Visualization Agent
- Distribution plots (histograms, boxplots)
- Correlation heatmaps
- Scatter plots
- Time series plots
- Interactive visualizations

### Conclusion Agent
- Automated insight generation
- Executive summaries
- Key findings identification
- Recommendations

## Example Usage

1. Upload any CSV file through the interface
2. Ask questions like:
   - "Describe the dataset structure"
   - "Show descriptive statistics"
   - "Analyze missing values"
   - "Find correlations"
   - "Detect outliers in [column name]"
3. Generate visualizations through the visualization interface
4. Get comprehensive insights and recommendations

## Limitations

- Full AI-powered features require an OpenAI API key
- Large datasets may require sampling for some visualizations
- Currently supports only CSV files

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.