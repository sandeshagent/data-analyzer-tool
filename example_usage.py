#!/usr/bin/env python3
"""Example Usage - created by sandesh's agent"""
from pathlib import Path
from data_analyzer import DataAnalyzer, create_sample_data
def main():
    print('Creating sample dataset...')
    df=create_sample_data('sample_data.csv')
    print(f'Dataset shape: {df.shape}\n')
    analyzer=DataAnalyzer('sample_data.csv'); analyzer.load_data()
    print('Dataset Info:')
    for k,v in analyzer.get_info().items(): print(f'  {k}: {v}')
    print('\nStatistical Summary:'); print(analyzer.get_summary().round(2).to_string())
    print('\nCorrelation Matrix:'); print(analyzer.get_correlation_matrix().round(3).to_string())
    print('\nOutlier Detection (IQR):')
    for col in ['age','salary','experience','score']: print(f'  {col}: {len(analyzer.detect_outliers(col))} outliers')
    plots=Path('plots')
    analyzer.plot_histograms(save_path=str(plots/'histograms.png'))
    analyzer.plot_correlation_heatmap(save_path=str(plots/'correlation_heatmap.png'))  # fmt='.2f' fix
    analyzer.plot_boxplots(save_path=str(plots/'boxplots.png'))
    analyzer.plot_scatter('experience','salary',save_path=str(plots/'experience_vs_salary.png'))
    analyzer.export_report('analysis_report.txt')
    print('Done.')
if __name__=='__main__': main()
