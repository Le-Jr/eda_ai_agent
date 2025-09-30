"""
Test script for the EDA Agent components.
"""

import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv

def create_sample_data():
    load_dotenv()
    """Create a sample CSV file for testing."""
    # Create sample data
    np.random.seed(42)
    data = {
        'ID': range(1, 101),
        'Age': np.random.randint(18, 80, 100),
        'Income': np.random.normal(50000, 15000, 100),
        'Score': np.random.beta(2, 5, 100) * 100,
        'Category': np.random.choice(['A', 'B', 'C'], 100),
        'Date': pd.date_range('2023-01-01', periods=100, freq='D'),
    }
    
    # Add some missing values
    data['Income'][::10] = np.nan  # 10% missing values
    data['Score'][::20] = np.nan   # 5% missing values
    
    df = pd.DataFrame(data)
    df.to_csv('sample_data.csv', index=False)
    print("Sample data created: sample_data.csv")
    return df

def test_data_loading():
    """Test the data loading functionality."""
    print("Testing data loading...")
    # This would normally test the actual data loader agent
    # For now, we just verify we can load the sample data
    try:
        df = pd.read_csv('sample_data.csv')
        print(f"Successfully loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        print("Column names:", list(df.columns))
        return True
    except Exception as e:
        print(f"Error loading data: {e}")
        return False

def main():
    """Run all tests."""
    print("EDA Agent - Test Suite")
    print("=" * 30)
    
    # Create sample data
    create_sample_data()
    
    # Test data loading
    if test_data_loading():
        print("✅ Data loading test passed")
    else:
        print("❌ Data loading test failed")
    
    print("\nTo test the full application:")
    print("1. Set your OPENAI_API_KEY in the .env file")
    print(os.getenv("OPENAI_API_KEY"))
    print("2. Run: streamlit run interface/streamlit_app.py")
    print("3. Upload the sample_data.csv file")
    print("4. Ask questions about the data")

if __name__ == "__main__":
    main()