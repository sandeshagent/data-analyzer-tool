#!/usr/bin/env python3
"""Data Analyzer Tool - A comprehensive data analysis utility.

This module provides functions for loading, analyzing, and visualizing data.
Created by sandesh's agent for the data-analyzer-tool project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from datetime import datetime


def load_data(file_path):
    """Load data from a CSV file into a pandas DataFrame.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pandas.DataFrame: Loaded data
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file is empty or cannot be parsed
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
        if df.empty:
            raise ValueError("The loaded file is empty.")
        print(f"✓ Successfully loaded {file_path}")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {list(df.columns)}")
        return df
    except Exception as e:
        raise ValueError(f"Error loading file: {e}")


def basic_statistics(df):
    """Calculate basic descriptive statistics for the DataFrame.
    
    Args:
        df (pandas.DataFrame): Input data
        
    Returns:
        dict: Dictionary containing basic statistics
    """
    print("\n=== Basic Descriptive Statistics ===")
    stats = {
        'rows': df.shape[0],
        'columns': df.shape[1],
        'missing_values': df.isnull().sum().sum(),
        'memory_usage': df.memory_usage(deep=True).sum()
    }
    
    print(f"Rows: {stats['rows']}")
    print(f"Columns: {stats['columns']}")
    print(f"Missing values: {stats['missing_values']}")
    print(f"Memory usage: {stats['memory_usage'] / 1024:.2f} KB")
    
    # Numerical column statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(f"\nNumerical columns: {list(numeric_cols)}")
        print(df[numeric_cols].describe())
    
    # Categorical column statistics
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) > 0:
        print(f"\nCategorical columns: {list(cat_cols)}")
        for col in cat_cols:
            print(f"  {col}: {df[col].nunique()} unique values")
    
    return stats


def analyze_correlations(df, method='pearson'):
    """Calculate correlation matrix for numerical columns.
    
    Args:
        df (pandas.DataFrame): Input data
        method (str): Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        pandas.DataFrame: Correlation matrix
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        print("Not enough numerical columns for correlation analysis.")
        return None
    
    print(f"\n=== Correlation Analysis ({method}) ===")
    corr_matrix = numeric_df.corr(method=method)
    print(corr_matrix)
    
    # Find highly correlated pairs
    print("\nHighly correlated pairs (abs > 0.5):")
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.5:
                print(f"  {corr_matrix.columns[i]} vs {corr_matrix.columns[j]}: {corr_val:.3f}")
    
    return corr_matrix


def plot_histograms(df, cols=None, bins=20):
    """Plot histograms for numerical columns.
    
    Args:
        df (pandas.DataFrame): Input data
        cols (list, optional): Specific columns to plot. If None, uses all numerical columns.
        bins (int): Number of histogram bins
    """
    numeric_df = df.select_dtypes(include=[np.number])
    
    if cols is None:
        cols = numeric_df.columns.tolist()
    else:
        cols = [c for c in cols if c in numeric_df.columns]
    
    if not cols:
        print("No numerical columns found for histogram plotting.")
        return
    
    n_cols = min(3, len(cols))
    n_rows = (len(cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
    
    for i, col in enumerate(cols):
        if i < len(axes):
            sns.histplot(df[col].dropna(), ax=axes[i], kde=True, bins=bins)
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
    
    # Hide any unused subplots
    for i in range(len(cols), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(df, method='pearson'):
    """Plot a correlation heatmap for numerical columns.
    
    Args:
        df (pandas.DataFrame): Input data
        method (str): Correlation method
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        print("Not enough numerical columns for correlation heatmap.")
        return
    
    corr_matrix = numeric_df.corr(method=method)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                linewidths=0.5, linecolor='white')
    plt.title(f'Correlation Matrix ({method})')
    plt.tight_layout()
    plt.show()


def detect_outliers_iqr(df, col):
    """Detect outliers using the IQR method.
    
    Args:
        df (pandas.DataFrame): Input data
        col (str): Column name to check for outliers
        
    Returns:
        tuple: (lower_bound, upper_bound, outlier_indices)
    """
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in DataFrame.")
    
    if not np.issubdtype(df[col].dtype, np.number):
        print(f"Column '{col}' is not numerical. Skipping outlier detection.")
        return None
    
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outlier_indices = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()
    
    print(f"Column: {col}")
    print(f"  Q1: {q1:.2f}, Q3: {q3:.2f}")
    print(f"  IQR: {iqr:.2f}")
    print(f"  Lower bound: {lower_bound:.2f}, Upper bound: {upper_bound:.2f}")
    print(f"  Outliers detected: {len(outlier_indices)}")
    
    return lower_bound, upper_bound, outlier_indices


def export_summary(df, output_path='analysis_summary.txt'):
    """Export a summary of the analysis to a text file.
    
    Args:
        df (pandas.DataFrame): Input data
        output_path (str): Path to write the summary file
    """
    stats = basic_statistics(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    summary = f"""
Data Analysis Summary
=====================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Dataset Overview:
  - Rows: {stats['rows']}
  - Columns: {stats['columns']}
  - Missing values: {stats['missing_values']}
  - Memory usage: {stats['memory_usage'] / 1024:.2f} KB

Numerical Columns: {len(numeric_cols)}
  {numeric_cols if numeric_cols else '  None found'}

Categorical Columns: {len(cat_cols)}
  {cat_cols if cat_cols else '  None found'}
"""
    
    with open(output_path, 'w') as f:
        f.write(summary)
    
    print(f"Summary exported to {output_path}")


def main():
    """Main entry point for the data analyzer tool."""
    print("=" * 60)
    print("Data Analyzer Tool")
    print("=" * 60)
    print("Created by sandesh's agent")
    print("=" * 60)
    
    # Get file path from user
    file_path = input("\nEnter the path to your CSV file: ").strip()
    
    try:
        # Load the data
        df = load_data(file_path)
        
        # Display basic statistics
        basic_statistics(df)
        
        # Correlation analysis
        analyze_correlations(df)
        
        # Ask about visualization
        visualize = input("\nDo you want to visualize data? (y/n): ").lower().strip()
        if visualize == 'y':
            plot_choice = input("Plot histograms (h) or correlation heatmap (c)? ").lower().strip()
            if plot_choice == 'h':
                cols_input = input("Enter specific columns (comma-separated) or press Enter for all: ")
                cols = [c.strip() for c in cols_input.split(',') if c.strip()] if cols_input else None
                plot_histograms(df, cols=cols)
            elif plot_choice == 'c':
                plot_correlation_heatmap(df)
        
        # Ask about outlier detection
        outlier_col = input("\nEnter column name for outlier detection (or press Enter to skip): ").strip()
        if outlier_col:
            detect_outliers_iqr(df, outlier_col)
        
        # Export summary
        export_choice = input("\nExport analysis summary to file? (y/n): ").lower().strip()
        if export_choice == 'y':
            output_name = input("Enter output filename (default: analysis_summary.txt): ").strip()
            output_name = output_name if output_name else 'analysis_summary.txt'
            export_summary(df, output_name)
        
        print("\n" + "=" * 60)
        print("Analysis complete! Thank you for using Data Analyzer Tool.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please check the file path and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()