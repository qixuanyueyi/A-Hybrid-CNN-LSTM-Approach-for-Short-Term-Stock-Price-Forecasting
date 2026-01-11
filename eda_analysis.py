"""
探索性数据分析 (EDA) - 与Kaggle风格一致

生成以下图表:
1. 数据概览和时序图
2. 移动平均线
3. 日收益率分布
4. 箱线图和分布图
5. 相关性热力图
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置样式
plt.style.use("ggplot")
sns.set_style("whitegrid")


def load_data(file_path):
    """加载数据"""
    df = pd.read_csv(file_path)
    
    # 检测日期列
    for col in ["Date", "date", "timestamp", "Timestamp"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
            df = df.sort_values(col)
            break
    
    df.reset_index(drop=True, inplace=True)
    df.fillna(df.mean(numeric_only=True), inplace=True)
    
    return df


def add_features(df, close_col='Close'):
    """添加技术指标"""
    # 移动平均线
    ma_days = [10, 50, 100]
    for ma in ma_days:
        col_name = f"MA for {ma} days"
        df[col_name] = df[close_col].rolling(ma).mean()
    
    # 日收益率
    df['Daily Return'] = df[close_col].pct_change()
    
    # 填充NaN
    df.fillna(df.mean(numeric_only=True), inplace=True)
    
    return df


def plot_basic_info(df, output_dir):
    """基本信息输出"""
    info_path = os.path.join(output_dir, 'data_info.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("数据基本信息\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"数据形状: {df.shape}\n\n")
        
        f.write("数据类型:\n")
        for col, dtype in df.dtypes.items():
            f.write(f"  {col}: {dtype}\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("描述性统计:\n")
        f.write("="*60 + "\n")
        f.write(df.describe().T.to_string())
        
        f.write("\n\n" + "="*60 + "\n")
        f.write("缺失值:\n")
        f.write("="*60 + "\n")
        f.write(df.isnull().sum().to_string())
        
        f.write("\n\n" + "="*60 + "\n")
        f.write("唯一值数量:\n")
        f.write("="*60 + "\n")
        f.write(df.nunique().to_string())
    
    print(f"数据信息已保存到: {info_path}")


def plot_time_series(df, output_dir):
    """时序图"""
    # 1. 所有列的子图
    fig, axes = plt.subplots(len(df.columns), 1, figsize=(12, 2*len(df.columns)))
    if len(df.columns) == 1:
        axes = [axes]
    
    for i, col in enumerate(df.select_dtypes(include=[np.number]).columns):
        axes[i].plot(df[col].values, linewidth=0.8)
        axes[i].set_ylabel(col, fontsize=10)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_01_all_columns.png'), dpi=150)
    plt.close()
    
    # 2. OHLC + Volume
    cols_plot = ['Open', 'High', 'Low', 'Close', 'Volume']
    cols_exist = [c for c in cols_plot if c in df.columns]
    
    fig, axes = plt.subplots(len(cols_exist), 1, figsize=(12, 10))
    if len(cols_exist) == 1:
        axes = [axes]
    
    for i, col in enumerate(cols_exist):
        axes[i].plot(df[col].values, marker='.', alpha=0.7, linestyle='None', markersize=2)
        axes[i].set_ylabel(col)
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle('Price and Volume Over Time', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_02_ohlcv.png'), dpi=150)
    plt.close()
    
    print("时序图已保存")


def plot_close_price(df, close_col, output_dir):
    """收盘价趋势"""
    plt.figure(figsize=(12, 6))
    plt.plot(df[close_col].values, label="Close price", linewidth=1)
    plt.xlabel("Timestamp")
    plt.ylabel("Closing price")
    plt.title("Stock Close Price Over Time")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_03_close_price.png'), dpi=150)
    plt.close()
    
    print("收盘价图已保存")


def plot_moving_averages(df, close_col, output_dir):
    """移动平均线"""
    ma_cols = ['MA for 10 days', 'MA for 50 days', 'MA for 100 days']
    ma_exist = [c for c in ma_cols if c in df.columns]
    
    if not ma_exist:
        return
    
    plt.figure(figsize=(14, 7))
    plt.plot(df[close_col].values, label='Close', linewidth=1, alpha=0.8)
    
    colors = ['orange', 'green', 'red']
    for i, col in enumerate(ma_exist):
        plt.plot(df[col].values, label=col, linewidth=1.5, color=colors[i % len(colors)])
    
    plt.xlabel("Timestamp")
    plt.ylabel("Price")
    plt.title("Close Price with Moving Averages")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_04_moving_averages.png'), dpi=150)
    plt.close()
    
    print("移动平均线图已保存")


def plot_daily_return(df, output_dir):
    """日收益率分析"""
    if 'Daily Return' not in df.columns:
        return
    
    # 1. 日收益率时序
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    axes[0].plot(df['Daily Return'].values, linestyle=':', marker='o', markersize=2, alpha=0.7)
    axes[0].axhline(y=0, color='r', linestyle='--', linewidth=1)
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Daily Return')
    axes[0].set_title('Daily Return Over Time')
    axes[0].grid(True, alpha=0.3)
    
    # 2. 日收益率分布
    df['Daily Return'].dropna().hist(ax=axes[1], bins=100, color='green', alpha=0.7, edgecolor='black')
    axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Daily Return')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Daily Return Distribution')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_05_daily_return.png'), dpi=150)
    plt.close()
    
    print("日收益率图已保存")


def plot_boxplots(df, output_dir):
    """箱线图和分布图"""
    cols = ['Open', 'High', 'Low', 'Close']
    cols_exist = [c for c in cols if c in df.columns]
    
    if not cols_exist:
        return
    
    fig, axes = plt.subplots(len(cols_exist), 2, figsize=(15, 3*len(cols_exist)))
    
    for i, col in enumerate(cols_exist):
        # 箱线图
        sns.boxplot(x=df[col], ax=axes[i, 0], color='steelblue')
        axes[i, 0].set_xlabel(col)
        
        # 分布图
        sns.histplot(df[col], ax=axes[i, 1], kde=True, color='steelblue', alpha=0.7)
        axes[i, 1].set_xlabel(col)
    
    plt.suptitle('Boxplots and Distributions', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_06_boxplots.png'), dpi=150)
    plt.close()
    
    print("箱线图已保存")


def plot_correlation_heatmap(df, output_dir, title_suffix=""):
    """相关性热力图"""
    # 选择数值列
    numeric_df = df.select_dtypes(include=[np.number])
    
    # 计算相关性矩阵
    corr = numeric_df.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap=plt.cm.Reds, annot=True, fmt='.2f', 
                square=True, linewidths=0.5)
    plt.title(f'Correlation Heatmap {title_suffix}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'eda_07_correlation{title_suffix.replace(" ", "_")}.png'), dpi=150)
    plt.close()
    
    print(f"相关性热力图已保存 {title_suffix}")


def plot_comparison(df1, df2, close_col, label1, label2, output_dir):
    """
    两个时期的数据对比（如COVID前后）
    """
    # 收盘价分布对比
    plt.figure(figsize=(12, 5))
    
    sns.histplot(df1[close_col], kde=True, label=label1, alpha=0.6, color='blue')
    sns.histplot(df2[close_col], kde=True, label=label2, alpha=0.6, color='red')
    
    plt.xlabel('Close Price')
    plt.ylabel('Frequency')
    plt.title(f'Close Price Distribution: {label1} vs {label2}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_08_comparison.png'), dpi=150)
    plt.close()
    
    # 分别绘制相关性热力图
    plot_correlation_heatmap(df1, output_dir, f"({label1})")
    plot_correlation_heatmap(df2, output_dir, f"({label2})")
    
    print("对比图已保存")


def run_eda(data_path, output_dir=None):
    """运行完整的EDA分析"""
    # 创建输出目录
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("outputs", f"{timestamp}_eda")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("探索性数据分析 (EDA)")
    print(f"{'='*60}")
    print(f"数据路径: {data_path}")
    print(f"输出目录: {output_dir}")
    
    # 加载数据
    df = load_data(data_path)
    print(f"\n数据形状: {df.shape}")
    print(f"列: {list(df.columns)}")
    
    # 检测收盘价列
    close_col = None
    for name in ["Close", "close", "Adj Close"]:
        if name in df.columns:
            close_col = name
            break
    
    if close_col is None:
        print("警告: 未找到收盘价列，使用第一个数值列")
        close_col = df.select_dtypes(include=[np.number]).columns[0]
    
    print(f"收盘价列: {close_col}")
    
    # 添加技术指标
    df = add_features(df, close_col)
    
    # 打印数据信息
    print("\n数据统计:")
    print(df.describe().T)
    
    # 生成所有图表
    print("\n生成图表...")
    plot_basic_info(df, output_dir)
    plot_time_series(df, output_dir)
    plot_close_price(df, close_col, output_dir)
    plot_moving_averages(df, close_col, output_dir)
    plot_daily_return(df, output_dir)
    plot_boxplots(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    
    print(f"\n{'='*60}")
    print(f"EDA完成！所有图表已保存到: {output_dir}")
    print(f"{'='*60}")
    
    return df


def run_eda_with_comparison(data_path, start_date1, end_date1, start_date2, end_date2, 
                            label1="Period 1", label2="Period 2", output_dir=None):
    """
    运行带时期对比的EDA（如COVID前后对比）
    """
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("outputs", f"{timestamp}_eda_comparison")
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载完整数据
    df = load_data(data_path)
    
    # 检测日期列
    date_col = None
    for col in ["Date", "date", "timestamp", "Timestamp"]:
        if col in df.columns:
            date_col = col
            break
    
    if date_col is None:
        print("错误: 未找到日期列，无法进行时期对比")
        return run_eda(data_path, output_dir)
    
    # 检测收盘价列
    close_col = None
    for name in ["Close", "close", "Adj Close"]:
        if name in df.columns:
            close_col = name
            break
    
    # 按时期分割
    mask1 = (df[date_col] >= start_date1) & (df[date_col] <= end_date1)
    mask2 = (df[date_col] >= start_date2) & (df[date_col] <= end_date2)
    
    df1 = df.loc[mask1].copy()
    df2 = df.loc[mask2].copy()
    
    print(f"\n{label1}: {len(df1)} 条记录")
    print(f"{label2}: {len(df2)} 条记录")
    
    # 添加技术指标
    df1 = add_features(df1, close_col)
    df2 = add_features(df2, close_col)
    
    # 先运行基本EDA
    run_eda(data_path, output_dir)
    
    # 添加对比分析
    plot_comparison(df1, df2, close_col, label1, label2, output_dir)
    
    return df1, df2


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="探索性数据分析")
    parser.add_argument("--data", default="data/archive/Stocks/abe.us.txt", help="数据路径")
    parser.add_argument("--output", default=None, help="输出目录")
    args = parser.parse_args()
    
    run_eda(args.data, args.output)
