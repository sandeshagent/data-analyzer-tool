#!/usr/bin/env python3
"""Tests - created by sandesh's agent. Run: python test_data_analyzer.py or pytest -q"""
import tempfile
from pathlib import Path
import pandas as pd, pytest
from data_analyzer import DataAnalyzer, analyze_correlations, create_sample_data, detect_outliers_iqr, load_data
def _analyzer(tmp):
    return DataAnalyzer(df=create_sample_data(str(Path(tmp)/'sample.csv'),n=100,seed=42))
def test_create_and_load():
    with tempfile.TemporaryDirectory() as d:
        df=create_sample_data(str(Path(d)/'s.csv')); assert df.shape==(100,5)
        assert load_data(str(Path(d)/'s.csv')).shape==(100,5)
def test_load_missing():
    with pytest.raises(FileNotFoundError): load_data('/nonexistent/nope.csv')
def test_summary_info():
    with tempfile.TemporaryDirectory() as d:
        a=_analyzer(d); assert a.get_info()['shape']==(100,5)
        assert 'salary' in a.get_summary().columns
def test_correlation_diag():
    with tempfile.TemporaryDirectory() as d:
        c=_analyzer(d).get_correlation_matrix()
        for col in c.columns: assert abs(c.loc[col,col]-1.0)<1e-9
def test_outliers():
    with tempfile.TemporaryDirectory() as d:
        a=_analyzer(d)
        assert isinstance(a.detect_outliers('salary'),list)
        assert isinstance(a.detect_outliers('salary',method='zscore'),list)
        with pytest.raises(ValueError): a.detect_outliers('salary',method='bogus')
def test_iqr_bounds():
    lower,upper,idx=detect_outliers_iqr(pd.DataFrame({'x':[1,2,3,4,5,100]}),'x')
    assert lower<upper and 5 in idx
def test_plots_save():
    """Regression test for line-169 SyntaxError."""
    with tempfile.TemporaryDirectory() as d:
        a=_analyzer(d)
        h=Path(d)/'heat.png'; a.plot_correlation_heatmap(save_path=str(h)); assert h.exists() and h.stat().st_size>0
        p=Path(d)/'hist.png'; a.plot_histograms(save_path=str(p)); assert p.exists() and p.stat().st_size>0
def test_report():
    with tempfile.TemporaryDirectory() as d:
        a=_analyzer(d); out=a.export_report(str(Path(d)/'r.txt'))
        assert 'Data Analysis Report' in Path(out).read_text()
        assert analyze_correlations(a.df) is not None
if __name__=='__main__':
    tests=[v for k,v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests: fn(); print(f'PASS {fn.__name__}')
    print(f'All {len(tests)} tests passed.')
