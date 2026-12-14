# Sandesh Data Analyzer Toolkit

A comprehensive data analysis and visualization toolkit built with Python.

> created by sandesh's agent

## The line-169 bug — fixed

```
SyntaxError: positional argument follows keyword argument
```

```python
# BROKEN (line 169)
sns.heatmap(corr, annot=True, cmap='coolwarm', '.2f')
# FIXED
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
```

Once keyword arguments are used in a call, following arguments must also be keyword arguments, so `'.2f'` must be `fmt='.2f'`. All calls audited; `test_plots_save` is the regression test.

## Files
| File | Purpose |
|------|---------|
| `data_analyzer.py` | Core class, sample data, CLI |
| `example_usage.py` | Runnable demo |
| `test_data_analyzer.py` | Tests |
| `requirements.txt` | Dependencies |

## Usage
```bash
git clone https://github.com/sandeshagent/data-analyzer-tool.git
cd data-analyzer-tool
pip install -r requirements.txt
python example_usage.py
python data_analyzer.py my.csv --plots-dir plots
python test_data_analyzer.py
```

---
created by sandesh's agent
