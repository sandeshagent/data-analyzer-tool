#!/usr/bin/env python3
"""
Data Analyzer Tool - a comprehensive data analysis utility.
created by sandesh's agent

FIX NOTE (line 169 bug): sns.heatmap(..., annot=True, cmap='coolwarm', '.2f')
raised SyntaxError: positional argument follows keyword argument.
Fix: pass fmt='.2f' as a keyword argument. All calls audited.
"""
from __future__ import annotations
import argparse, os, sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
__all__=["DataAnalyzer","create_sample_data","load_data","basic_statistics","analyze_correlations","plot_histograms","plot_correlation_heatmap","detect_outliers_iqr","export_summary","main"]
class DataAnalyzer:
    """Explore, summarise, visualise and report on a pandas DataFrame."""
    def __init__(self, file_path: Optional[str]=None, df: Optional[pd.DataFrame]=None):
        self.file_path=file_path
        self.df=df.copy() if df is not None else pd.DataFrame()
        self.summary_stats: Dict={}
    def load_data(self, file_path: Optional[str]=None) -> pd.DataFrame:
        path=file_path or self.file_path
        if path:
            if not os.path.exists(path): raise FileNotFoundError(f"File not found: {path}")
            self.df=pd.read_csv(path); self.file_path=path
            if self.df.empty: raise ValueError("The loaded file is empty.")
        return self.df
    def _require_data(self):
        if self.df.empty: raise ValueError("No data loaded. Call load_data() first.")
    def get_info(self) -> Dict:
        self._require_data()
        return {"shape": tuple(int(x) for x in self.df.shape), "columns": list(self.df.columns), "dtypes": self.df.dtypes.astype(str).to_dict(), "missing_values": {str(k): int(v) for k,v in self.df.isnull().sum().items()}, "memory_usage": int(self.df.memory_usage(deep=True).sum())}
    def get_summary(self) -> pd.DataFrame:
        self._require_data()
        numeric_df=self.df.select_dtypes(include=[np.number])
        self.summary_stats=numeric_df.describe().to_dict()
        return numeric_df.describe()
    def get_correlation_matrix(self, method: str="pearson") -> pd.DataFrame:
        self._require_data()
        numeric_df=self.df.select_dtypes(include=[np.number])
        return numeric_df.corr(method=method) if numeric_df.shape[1]>=2 else pd.DataFrame()
    def detect_outliers(self, column: str, method: str="iqr") -> List:
        self._require_data()
        if column not in self.df.columns: raise ValueError(f"Column '{column}' not found in DataFrame.")
        data=self.df[column].dropna()
        if method=="iqr":
            q1=data.quantile(0.25); q3=data.quantile(0.75); iqr=q3-q1
            outliers=data[(data<q1-1.5*iqr)|(data>q3+1.5*iqr)]
        elif method=="zscore":
            std=data.std()
            if std==0 or pd.isna(std): return []
            outliers=data[np.abs((data-data.mean())/std)>3]
        else: raise ValueError("Method must be 'iqr' or 'zscore'")
        return outliers.tolist()
    @staticmethod
    def _finish(fig, save_path):
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, bbox_inches="tight", dpi=120); plt.close(fig)
        return fig
    def plot_histograms(self, columns=None, figsize=(12,8), bins=30, save_path=None):
        self._require_data()
        if columns is None: columns=self.df.select_dtypes(include=[np.number]).columns.tolist()
        columns=[c for c in columns if c in self.df.columns]
        if not columns: raise ValueError("No numeric columns to plot.")
        n_cols=min(3,len(columns)); n_rows=(len(columns)+n_cols-1)//n_cols
        fig, axes=plt.subplots(n_rows,n_cols,figsize=figsize)
        axes=np.atleast_1d(axes).flatten()
        for i,col in enumerate(columns):
            axes[i].hist(self.df[col].dropna(), bins=bins, edgecolor="black", alpha=0.7)
            axes[i].set_title(f"Histogram of {col}"); axes[i].set_xlabel(col); axes[i].set_ylabel("Frequency")
        for j in range(len(columns),len(axes)): axes[j].set_visible(False)
        return self._finish(fig, save_path)
    def plot_correlation_heatmap(self, figsize=(10,8), method="pearson", save_path=None):
        """FIX: fmt='.2f' must be keyword arg; bare '.2f' after kwargs = SyntaxError (line 169)."""
        corr_matrix=self.get_correlation_matrix(method=method)
        if corr_matrix.empty: raise ValueError("Need at least two numeric columns for a heatmap.")
        fig, ax=plt.subplots(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, square=True, linewidths=0.5, fmt=".2f", ax=ax)
        ax.set_title("Correlation Heatmap")
        return self._finish(fig, save_path)
    def plot_scatter(self, x_col, y_col, figsize=(8,6), save_path=None):
        self._require_data()
        fig, ax=plt.subplots(figsize=figsize)
        ax.scatter(self.df[x_col], self.df[y_col], alpha=0.6, edgecolors="black")
        ax.set_xlabel(x_col); ax.set_ylabel(y_col); ax.set_title(f"Scatter Plot: {x_col} vs {y_col}"); ax.grid(True, alpha=0.3)
        return self._finish(fig, save_path)
    def plot_boxplots(self, columns=None, figsize=(12,6), save_path=None):
        self._require_data()
        if columns is None: columns=self.df.select_dtypes(include=[np.number]).columns.tolist()
        fig, ax=plt.subplots(figsize=figsize)
        self.df[columns].boxplot(ax=ax); ax.set_title("Box Plots")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        return self._finish(fig, save_path)
    def export_report(self, output_path="analysis_report.txt") -> str:
        self._require_data()
        info=self.get_info(); summary=self.get_summary(); corr=self.get_correlation_matrix()
        lines=["Data Analysis Report","="*50,f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}","",f"Dataset Shape: {info['shape']}",f"Columns: {info['columns']}","","Missing Values:"]
        lines+=[f"  {c}: {n}" for c,n in info["missing_values"].items()]
        lines+=["","Statistical Summary:",summary.to_string()]
        if not corr.empty: lines+=["","Correlation Matrix:",corr.round(3).to_string()]
        lines+=["","Outliers (IQR method):"]
        for col in self.df.select_dtypes(include=[np.number]).columns: lines.append(f"  {col}: {len(self.detect_outliers(col))}")
        Path(output_path).write_text("\n".join(lines)+"\n", encoding="utf-8")
        print(f"Report exported to {output_path}")
        return output_path
def create_sample_data(output_path="sample_data.csv", n=100, seed=42) -> pd.DataFrame:
    rng=np.random.default_rng(seed)
    experience=rng.integers(0,45,n)
    age=np.clip(experience+rng.integers(21,35,n),18,70)
    salary=np.clip(40000+experience*1800+rng.normal(0,8000,n),25000,None).round(2)
    score=np.clip(rng.normal(75,15,n),0,100).round(2)
    df=pd.DataFrame({"age":age,"salary":salary,"experience":experience,"score":score,"department":rng.choice(["HR","Engineering","Sales","Marketing"],n)})
    if output_path: df.to_csv(output_path,index=False); print(f"Sample data created at {output_path}")
    return df
def load_data(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path): raise FileNotFoundError(f"File not found: {file_path}")
    df=pd.read_csv(file_path)
    if df.empty: raise ValueError("The loaded file is empty.")
    print(f"Successfully loaded {file_path}: shape={df.shape}"); return df
def basic_statistics(df: pd.DataFrame) -> Dict:
    stats={"rows":int(df.shape[0]),"columns":int(df.shape[1]),"missing_values":int(df.isnull().sum().sum()),"memory_usage":int(df.memory_usage(deep=True).sum())}
    print(f"Rows: {stats['rows']}  Columns: {stats['columns']}")
    numeric=df.select_dtypes(include=[np.number]).columns
    if len(numeric): print(df[numeric].describe())
    return stats
def analyze_correlations(df: pd.DataFrame, method: str="pearson"):
    corr=DataAnalyzer(df=df).get_correlation_matrix(method=method)
    if corr.empty: print("Not enough numerical columns."); return None
    print(corr.round(3))
    for i in range(len(corr.columns)):
        for j in range(i):
            v=corr.iloc[i,j]
            if abs(v)>0.5: print(f"  {corr.columns[i]} vs {corr.columns[j]}: {v:.3f}")
    return corr
def plot_histograms(df, cols=None, bins=20, save_path=None):
    return DataAnalyzer(df=df).plot_histograms(columns=cols,bins=bins,save_path=save_path)
def plot_correlation_heatmap(df, method="pearson", save_path=None):
    return DataAnalyzer(df=df).plot_correlation_heatmap(method=method,save_path=save_path)
def detect_outliers_iqr(df: pd.DataFrame, col: str):
    if col not in df.columns: raise ValueError(f"Column '{col}' not found in DataFrame.")
    if not np.issubdtype(df[col].dtype,np.number): return None
    q1,q3=df[col].quantile(0.25),df[col].quantile(0.75); iqr=q3-q1
    lower,upper=q1-1.5*iqr,q3+1.5*iqr
    idx=df[(df[col]<lower)|(df[col]>upper)].index.tolist()
    return float(lower),float(upper),idx
def export_summary(df: pd.DataFrame, output_path="analysis_summary.txt") -> str:
    return DataAnalyzer(df=df).export_report(output_path)
def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description="Data Analyzer Tool - created by sandesh's agent")
    parser.add_argument("file",nargs="?",help="CSV file to analyse (default: generate sample_data.csv)")
    parser.add_argument("--report",default="analysis_report.txt")
    parser.add_argument("--plots-dir",default=None)
    args=parser.parse_args(argv)
    print("Data Analyzer Tool - created by sandesh's agent")
    path=args.file or "sample_data.csv"
    if not args.file: create_sample_data(path)
    a=DataAnalyzer(path); a.load_data()
    print(f"Shape: {a.get_info()['shape']}")
    print(a.get_summary().round(2).to_string())
    analyze_correlations(a.df)
    if args.plots_dir:
        p=Path(args.plots_dir)
        a.plot_histograms(save_path=str(p/"histograms.png"))
        a.plot_correlation_heatmap(save_path=str(p/"correlation_heatmap.png"))
        a.plot_boxplots(save_path=str(p/"boxplots.png"))
    a.export_report(args.report)
    return 0
if __name__=="__main__": sys.exit(main())
