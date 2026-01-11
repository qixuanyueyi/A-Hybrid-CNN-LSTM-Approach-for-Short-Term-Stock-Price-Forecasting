# 基于CNN-LSTM的股价预测

本项目使用CNN-LSTM混合神经网络模型预测股票价格，参考Kaggle实现。

## 项目结构

```text
├── config.yaml          # 配置文件
├── train.py             # 训练脚本
├── eda_analysis.py      # 探索性数据分析(EDA)
├── requirements.txt     # 依赖
├── data/                # 数据目录
│   └── archive/Stocks/  # 股票数据
└── src/
    └── cnn_lstm_model.py    # CNN-LSTM模型
```

## 模型架构

参考Kaggle实现，使用以下架构：

1. **CNN层**: 3层一维卷积 (64→128→64)，提取局部时序特征
2. **MaxPooling层**: 降采样，减少计算量
3. **Bi-LSTM层**: 2层双向LSTM (100单元)，捕获长程依赖
4. **Dropout**: 0.5比率防止过拟合
5. **Dense层**: 线性输出预测值

```
输入 → Conv1D(64) → Pool → Conv1D(128) → Pool → Conv1D(64) → Pool 
    → BiLSTM(100) → Dropout → BiLSTM(100) → Dropout → Dense(1)
```

## 使用方法

```bash
# 安装依赖
pip install -r requirements.txt

# 运行训练
python train.py --config config.yaml

# 运行EDA分析
python eda_analysis.py --data data/archive/Stocks/abe.us.txt
```

## 配置说明 (config.yaml)

```yaml
data:
  path: data/archive/Stocks/abe.us.txt
  window_size: 100      # 使用100天历史数据
  test_size: 0.2        # 20%测试集
  shuffle: true         # 打乱数据

model:
  cnn_filters: [64, 128, 64]  # CNN卷积核数量
  lstm_units: 100             # LSTM单元数
  dropout: 0.5                # Dropout比率

training:
  epochs: 40
  batch_size: 40
  learning_rate: 0.001
```

## 输出图表

训练完成后在`outputs/`目录生成以下图表：

- `fig0_data_overview.png` - 数据概览
- `fig0_close_price.png` - 收盘价趋势
- `fig0_daily_return_dist.png` - 日收益率分布
- `fig1_loss_curve.png` - 损失曲线
- `fig2_mse_curve.png` - MSE曲线
- `fig3_mae_curve.png` - MAE曲线
- `fig4_prediction.png` - 预测对比图
- `fig5_scatter.png` - 散点图
- `fig6_residuals.png` - 残差分布

## 评估指标

- **MSE**: 均方误差
- **MAE**: 平均绝对误差
- **R²**: 决定系数
- **Variance Score**: 方差解释率
- **Max Error**: 最大误差

## 数据说明

使用美国股票历史数据，包含以下特征：
- Open: 开盘价
- High: 最高价
- Low: 最低价
- Close: 收盘价
- Volume: 成交量

数据处理方式（与Kaggle一致）：
1. 使用相对变化率作为特征（而非绝对价格）
2. 窗口大小100天
3. 预测下一天的价格变化率

## 参考

- [Kaggle: Stock Market Prediction using CNN-LSTM model](https://www.kaggle.com/)
- [Price Volume Data for All US Stocks & ETFs](https://www.kaggle.com/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
