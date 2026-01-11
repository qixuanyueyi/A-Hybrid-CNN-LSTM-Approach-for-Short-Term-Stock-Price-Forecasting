"""
基于CNN-LSTM的股价预测 - 训练脚本

参考Kaggle实现:
https://www.kaggle.com/code/...

主要特点:
1. 使用相对变化率作为特征和目标（而非绝对价格）
2. CNN提取局部特征 + BiLSTM捕获时序依赖
3. 生成与Kaggle相同的可视化图表
"""
import argparse
import json
import os
import random
from datetime import datetime
import math

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
import yaml
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, explained_variance_score, max_error
from tqdm import tqdm

# 设置matplotlib后端
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.cnn_lstm_model import build_cnn_lstm_model, CNNLSTMModelV2


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_and_preprocess_data(data_path):
    """
    加载并预处理数据
    
    按照Kaggle代码的方式处理数据
    """
    # 加载数据
    df = pd.read_csv(data_path)
    
    # 检测并处理日期列
    date_col = None
    for name in ["Date", "date", "timestamp", "Timestamp"]:
        if name in df.columns:
            date_col = name
            break
    
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)
        df = df.reset_index(drop=True)
    
    # 处理缺失值
    df = df.fillna(df.mean(numeric_only=True))
    
    # 检测价格列
    close_col = None
    for name in ["Close", "close", "Adj Close"]:
        if name in df.columns:
            close_col = name
            break
    
    if close_col is None:
        raise ValueError("未找到收盘价列")
    
    print(f"数据形状: {df.shape}")
    print(f"价格范围: {df[close_col].min():.2f} ~ {df[close_col].max():.2f}")
    
    return df, close_col, date_col


def add_moving_averages(df, close_col):
    """添加移动平均线"""
    ma_days = [10, 50, 100]
    for ma in ma_days:
        col_name = f"MA for {ma} days"
        df[col_name] = df[close_col].rolling(ma).mean()
    
    # 日收益率
    df['Daily Return'] = df[close_col].pct_change()
    
    # 填充NaN
    df = df.fillna(df.mean(numeric_only=True))
    
    return df


def create_sequences_kaggle_style(df, close_col, window_size=100, high_col='High'):
    """
    按照Kaggle代码风格创建序列
    
    特征: 相对于序列起始价格的变化率
    目标: 窗口结束后下一个价格相对于起始价格的变化率
    """
    # 优先使用High列（与Kaggle原代码一致），否则使用Close
    price_col = high_col if high_col in df.columns else close_col
    
    X = []
    Y = []
    
    for i in range(1, len(df) - window_size - 1, 1):
        first = df.iloc[i][price_col]  # 序列起始价格
        temp = []
        temp2 = []
        
        # 特征: 窗口内每个时间步相对于起始价格的变化率
        for j in range(window_size):
            temp.append((df.iloc[i + j][price_col] - first) / first)
        
        # 目标: 窗口结束后的价格相对于起始价格的变化率
        temp2.append((df.iloc[i + window_size][price_col] - first) / first)
        
        X.append(np.array(temp).reshape(window_size, 1))
        Y.append(np.array(temp2).reshape(1, 1))
    
    return np.array(X), np.array(Y)


def create_sequences_multifeature(df, feature_cols, close_col, window_size=100):
    """
    创建多特征序列
    
    可以使用OHLCV等多个特征
    """
    X = []
    Y = []
    
    features = df[feature_cols].values
    close = df[close_col].values
    
    for i in range(1, len(df) - window_size - 1, 1):
        first_close = close[i]
        
        # 特征序列 - 每个特征相对于其起始值的变化率
        feat_seq = []
        for j in range(window_size):
            feat_row = []
            for k, col in enumerate(feature_cols):
                first_val = features[i, k]
                if abs(first_val) > 1e-8:
                    feat_row.append((features[i + j, k] - first_val) / first_val)
                else:
                    feat_row.append(0.0)
            feat_seq.append(feat_row)
        
        # 目标: 收盘价相对变化
        target = (close[i + window_size] - first_close) / first_close
        
        X.append(np.array(feat_seq))
        Y.append(np.array([[target]]))
    
    return np.array(X), np.array(Y)


def plot_data_analysis(df, close_col, output_dir):
    """
    数据分析可视化（与Kaggle类似）
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 价格和成交量时序图
    fig, axes = plt.subplots(7, 1, figsize=(12, 14))
    cols_plot = ['Open', 'High', 'Low', close_col, 'Volume']
    if 'MA for 10 days' in df.columns:
        cols_plot.extend(['MA for 10 days', 'MA for 50 days'])
    
    for i, col in enumerate(cols_plot[:len(axes)]):
        if col in df.columns:
            axes[i].plot(df[col].values, marker='.', alpha=0.7, linestyle='None', markersize=2)
            axes[i].set_ylabel(col)
            axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig0_data_overview.png'), dpi=150)
    plt.close()
    
    # 2. 收盘价趋势
    plt.figure(figsize=(12, 6))
    plt.plot(df[close_col].values, label="Close price", linewidth=1)
    plt.xlabel("Timestamp")
    plt.ylabel("Closing price")
    plt.title("Stock Closing Price Over Time")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig0_close_price.png'), dpi=150)
    plt.close()
    
    # 3. 日收益率分布
    if 'Daily Return' in df.columns:
        plt.figure(figsize=(10, 6))
        df['Daily Return'].dropna().hist(bins=100, color='green', alpha=0.7, edgecolor='black')
        plt.xlabel('Daily Return')
        plt.ylabel('Frequency')
        plt.title('Daily Return Distribution')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fig0_daily_return_dist.png'), dpi=150)
        plt.close()


def plot_training_curves(history, output_dir):
    """
    绘制训练曲线（与Kaggle一致）
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 1. Loss曲线
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], label='train loss', linewidth=2)
    plt.plot(epochs, history['val_loss'], label='val loss', linewidth=2)
    plt.xlabel("epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_loss_curve.png'), dpi=150)
    plt.close()
    
    # 2. MSE曲线
    if 'train_mse' in history:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history['train_mse'], label='train mse', linewidth=2)
        plt.plot(epochs, history['val_mse'], label='val mse', linewidth=2)
        plt.xlabel("epoch")
        plt.ylabel("MSE")
        plt.title("Training and Validation MSE")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fig2_mse_curve.png'), dpi=150)
        plt.close()
    
    # 3. MAE曲线
    if 'train_mae' in history:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history['train_mae'], label='train mae', linewidth=2)
        plt.plot(epochs, history['val_mae'], label='val mae', linewidth=2)
        plt.xlabel("epoch")
        plt.ylabel("MAE")
        plt.title("Training and Validation MAE")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fig3_mae_curve.png'), dpi=150)
        plt.close()


def plot_predictions(y_true, y_pred, df, close_col, train_len, output_dir, title_suffix=""):
    """
    绘制预测结果（与Kaggle一致）
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 将相对变化转换回实际价格
    test_labels = y_true.reshape(-1, 1).copy()
    predictions = y_pred.reshape(-1, 1).copy()
    
    # 获取基准价格用于转换
    price_col = 'High' if 'High' in df.columns else close_col
    
    for j in range(len(y_true)):
        idx = train_len + j
        if idx < len(df):
            temp = df.iloc[idx][price_col]
            test_labels[j] = test_labels[j] * temp + temp
            predictions[j] = predictions[j] * temp + temp
    
    # 绘制预测对比图
    plt.figure(figsize=(14, 6))
    plt.plot(predictions, color='green', label='Predicted Stock Price', linewidth=1.5)
    plt.plot(test_labels, color='red', label='Real Stock Price', linewidth=1.5, alpha=0.7)
    plt.title(f'Stock Price Prediction {title_suffix}')
    plt.xlabel('Time')
    plt.ylabel('Stock Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'fig4_prediction{title_suffix.replace(" ", "_")}.png'), dpi=150)
    plt.close()
    
    return test_labels.flatten(), predictions.flatten()


def plot_scatter_and_residuals(y_true, y_pred, output_dir):
    """
    散点图和残差分析
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 散点图
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, s=20, c='steelblue')
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Real Price')
    plt.ylabel('Predicted Price')
    plt.title('Predicted vs Real Stock Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig5_scatter.png'), dpi=150)
    plt.close()
    
    # 残差分布
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 6))
    plt.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
    plt.axvline(x=residuals.mean(), color='green', linestyle='-', linewidth=2, 
                label=f'Mean={residuals.mean():.4f}')
    plt.xlabel('Residual')
    plt.ylabel('Frequency')
    plt.title('Prediction Residuals Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig6_residuals.png'), dpi=150)
    plt.close()


def plot_model_architecture(model, output_dir):
    """
    打印模型结构
    """
    summary_path = os.path.join(output_dir, 'model_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("CNN-LSTM Model Architecture\n")
        f.write("=" * 60 + "\n\n")
        
        total_params = 0
        trainable_params = 0
        
        for name, param in model.named_parameters():
            f.write(f"{name}: {list(param.shape)}\n")
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"Total params: {total_params:,}\n")
        f.write(f"Trainable params: {trainable_params:,}\n")
        f.write(f"Non-trainable params: {total_params - trainable_params:,}\n")
    
    print(f"模型结构已保存到: {summary_path}")


def train_cnn_lstm(model, train_loader, val_loader, config, device):
    """
    训练CNN-LSTM模型
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"].get("learning_rate", 0.001),
        weight_decay=config["training"].get("weight_decay", 0.0),
    )
    
    epochs = config["training"].get("epochs", 40)
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_mse': [], 'val_mse': [],
        'train_mae': [], 'val_mae': []
    }
    
    best_val_loss = float('inf')
    best_state = None
    
    for epoch in range(1, epochs + 1):
        # 训练
        model.train()
        train_losses = []
        train_maes = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for X, y in pbar:
            X = X.to(device)
            y = y.to(device)
            
            optimizer.zero_grad()
            preds = model(X)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            train_maes.append(torch.mean(torch.abs(preds - y)).item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # 验证
        model.eval()
        val_losses = []
        val_maes = []
        
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = y.to(device)
                preds = model(X)
                loss = criterion(preds, y)
                val_losses.append(loss.item())
                val_maes.append(torch.mean(torch.abs(preds - y)).item())
        
        # 记录历史
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_train_mae = np.mean(train_maes)
        avg_val_mae = np.mean(val_maes)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_mse'].append(avg_train_loss)  # MSE = Loss
        history['val_mse'].append(avg_val_loss)
        history['train_mae'].append(avg_train_mae)
        history['val_mae'].append(avg_val_mae)
        
        print(f"Epoch {epoch}/{epochs}: "
              f"loss={avg_train_loss:.4f}, mse={avg_train_loss:.4f}, mae={avg_train_mae:.4f} - "
              f"val_loss={avg_val_loss:.4f}, val_mse={avg_val_loss:.4f}, val_mae={avg_val_mae:.4f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    # 恢复最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n已恢复最佳模型 (val_loss={best_val_loss:.6f})")
    
    return model, history


def main(config_path):
    """主函数"""
    # 加载配置
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    set_seed(config["training"].get("seed", 42))
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("outputs", f"{timestamp}_cnn_lstm")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n输出目录: {output_dir}")
    
    # ========================
    # 1. 数据加载与预处理
    # ========================
    data_path = config["data"]["path"]
    print(f"\n加载数据: {data_path}")
    
    df, close_col, date_col = load_and_preprocess_data(data_path)
    
    # 添加移动平均线
    df = add_moving_averages(df, close_col)
    
    print("\n数据统计:")
    print(df.describe().T)
    print(f"\n缺失值:\n{df.isnull().sum()}")
    
    # 数据分析可视化
    plot_data_analysis(df, close_col, output_dir)
    
    # ========================
    # 2. 创建序列数据
    # ========================
    window_size = config["data"].get("window_size", 100)
    use_multifeature = config["data"].get("use_multifeature", False)
    
    if use_multifeature:
        # 多特征模式
        feature_cols = config["data"].get("features", ["Open", "High", "Low", "Close", "Volume"])
        feature_cols = [c for c in feature_cols if c in df.columns]
        X, Y = create_sequences_multifeature(df, feature_cols, close_col, window_size)
        input_dim = len(feature_cols)
    else:
        # 单特征模式（与Kaggle一致）
        X, Y = create_sequences_kaggle_style(df, close_col, window_size)
        input_dim = 1
    
    print(f"\n序列数据形状: X={X.shape}, Y={Y.shape}")
    print(f"特征维度: {input_dim}")
    
    # ========================
    # 3. 数据划分
    # ========================
    test_size = config["data"].get("test_size", 0.2)
    shuffle_data = config["data"].get("shuffle", True)
    
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, shuffle=shuffle_data
    )
    
    # 转换为PyTorch张量
    train_X = torch.tensor(x_train, dtype=torch.float32)
    test_X = torch.tensor(x_test, dtype=torch.float32)
    train_Y = torch.tensor(y_train, dtype=torch.float32).squeeze()
    test_Y = torch.tensor(y_test, dtype=torch.float32).squeeze()
    
    print(f"\n训练集: {len(train_X)}, 测试集: {len(test_X)}")
    
    # 数据加载器
    batch_size = config["training"].get("batch_size", 40)
    train_loader = DataLoader(
        TensorDataset(train_X, train_Y), 
        batch_size=batch_size, 
        shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(test_X, test_Y), 
        batch_size=batch_size, 
        shuffle=False
    )
    
    # ========================
    # 4. 构建模型
    # ========================
    device = config["training"].get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n使用设备: {device}")
    
    # 构建CNN-LSTM模型
    model = CNNLSTMModelV2(
        input_dim=input_dim,
        seq_len=window_size,
        cnn_filters=config["model"].get("cnn_filters", [64, 128, 64]),
        lstm_units=config["model"].get("lstm_units", 100),
        dropout=config["model"].get("dropout", 0.5),
    ).to(device)
    
    # 打印模型结构
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_params:,}")
    plot_model_architecture(model, output_dir)
    
    # ========================
    # 5. 训练模型
    # ========================
    print(f"\n开始训练...")
    model, history = train_cnn_lstm(model, train_loader, test_loader, config, device)
    
    # ========================
    # 6. 评估模型
    # ========================
    model.eval()
    with torch.no_grad():
        test_preds = []
        for X, _ in test_loader:
            X = X.to(device)
            preds = model(X)
            test_preds.append(preds.cpu().numpy())
        
        y_pred = np.concatenate(test_preds)
        y_true = test_Y.numpy()
    
    # 评估指标
    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # 计算R²等指标
    var = explained_variance_score(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    max_err = max_error(y_true, y_pred)
    
    print(f"\n{'='*60}")
    print("测试集评估结果:")
    print(f"{'='*60}")
    print(f"Loss (MSE): {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"Variance Score: {var:.6f}")
    print(f"R² Score: {r2:.6f}")
    print(f"Max Error: {max_err:.6f}")
    print(f"{'='*60}")
    
    # ========================
    # 7. 绘制结果图
    # ========================
    # 训练曲线
    plot_training_curves(history, output_dir)
    
    # 预测结果
    train_len = len(x_train)
    real_prices, pred_prices = plot_predictions(
        y_true, y_pred, df, close_col, train_len, output_dir
    )
    
    # 散点图和残差
    plot_scatter_and_residuals(real_prices, pred_prices, output_dir)
    
    # ========================
    # 8. 保存结果
    # ========================
    results = {
        "metrics": {
            "mse": float(mse),
            "mae": float(mae),
            "variance": float(var),
            "r2_score": float(r2),
            "max_error": float(max_err),
        },
        "training": {
            "final_train_loss": float(history['train_loss'][-1]),
            "final_val_loss": float(history['val_loss'][-1]),
            "min_val_loss": float(min(history['val_loss'])),
            "epochs_trained": len(history['train_loss']),
        },
        "data": {
            "train_samples": len(train_X),
            "test_samples": len(test_X),
            "window_size": window_size,
            "input_dim": input_dim,
        },
        "n_params": n_params,
    }
    
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # 保存配置
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)
    
    # 保存模型
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
    
    # 保存完整模型（用于后续加载测试）
    torch.save(model, os.path.join(output_dir, "model_full.pt"))
    
    print(f"\n训练完成！结果已保存到: {output_dir}")
    print(f"生成的图表:")
    print(f"  - fig0_data_overview.png - 数据概览")
    print(f"  - fig0_close_price.png - 收盘价趋势")
    print(f"  - fig0_daily_return_dist.png - 日收益率分布")
    print(f"  - fig1_loss_curve.png - 损失曲线")
    print(f"  - fig2_mse_curve.png - MSE曲线")
    print(f"  - fig3_mae_curve.png - MAE曲线")
    print(f"  - fig4_prediction.png - 预测对比图")
    print(f"  - fig5_scatter.png - 散点图")
    print(f"  - fig6_residuals.png - 残差分布")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN-LSTM Stock Price Prediction")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    args = parser.parse_args()
    main(args.config)
