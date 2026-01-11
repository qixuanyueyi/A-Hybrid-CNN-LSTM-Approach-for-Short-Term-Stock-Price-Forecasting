"""
基于CNN-LSTM的股价预测模型

参考Kaggle实现:
- CNN层: 使用TimeDistributed包装Conv1D，提取局部特征
- Bi-LSTM层: 双向LSTM捕获时序依赖
- 结构: CNN(64-128-64) -> BiLSTM(100) -> BiLSTM(100) -> Dense(1)
"""
import torch
from torch import nn
import torch.nn.functional as F


class CNNLSTMModel(nn.Module):
    """
    CNN-LSTM混合模型用于股价预测
    
    架构:
    1. CNN层: 3个卷积层(64->128->64)提取局部时序特征
    2. Bi-LSTM层: 2层双向LSTM捕获长程依赖
    3. 全连接层: 输出预测值
    
    输入形状: (batch, 1, seq_len, 1) - 模拟TensorFlow的TimeDistributed
    """
    def __init__(self, seq_len=100, hidden_size=100, dropout=0.5):
        super().__init__()
        self.seq_len = seq_len
        
        # CNN层 - 提取局部特征
        # Conv1D: input_channels=1, 使用kernel_size=3
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=0)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=0)
        self.pool3 = nn.MaxPool1d(kernel_size=2)
        
        # 计算CNN输出维度
        # seq_len=100 -> conv1(98) -> pool1(49) -> conv2(47) -> pool2(23) -> conv3(21) -> pool3(10)
        # 最终: 10 * 64 = 640
        self._compute_cnn_output_size()
        
        # Bi-LSTM层
        self.lstm1 = nn.LSTM(
            input_size=self.cnn_output_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout)
        
        self.lstm2 = nn.LSTM(
            input_size=hidden_size * 2,  # 双向所以*2
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout2 = nn.Dropout(dropout)
        
        # 输出层
        self.fc = nn.Linear(hidden_size * 2, 1)  # 双向所以*2
        
    def _compute_cnn_output_size(self):
        """计算CNN层输出大小"""
        # 模拟前向传播计算输出维度
        x = torch.zeros(1, 1, self.seq_len)
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        
        # conv3 输入通道需要是128，这里调整
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=3, padding=0)
        x = self.pool3(F.relu(self.conv3(x)))
        
        self.cnn_output_size = x.shape[1] * x.shape[2]  # channels * length
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (batch, 1, seq_len, 1) 或 (batch, seq_len, 1)
        Returns:
            output: (batch,) 预测值
        """
        batch_size = x.shape[0]
        
        # 处理输入形状
        if x.dim() == 4:
            # (batch, 1, seq_len, 1) -> (batch, seq_len)
            x = x.squeeze(1).squeeze(-1)
        elif x.dim() == 3:
            # (batch, seq_len, 1) -> (batch, seq_len)
            x = x.squeeze(-1)
        
        # CNN期望 (batch, channels, seq_len)
        x = x.unsqueeze(1)  # (batch, 1, seq_len)
        
        # CNN层
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        
        # Flatten CNN输出: (batch, channels, length) -> (batch, 1, channels*length)
        x = x.view(batch_size, 1, -1)
        
        # Bi-LSTM层
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        
        # 取最后时间步
        x = x[:, -1, :]  # (batch, hidden*2)
        
        # 输出层
        output = self.fc(x).squeeze(-1)  # (batch,)
        
        return output


class CNNLSTMModelV2(nn.Module):
    """
    CNN-LSTM模型 - 更接近Kaggle原始实现
    
    使用多特征输入，适配当前项目的数据格式
    输入: (batch, seq_len, num_features)
    """
    def __init__(self, input_dim, seq_len=100, cnn_filters=[64, 128, 64], 
                 lstm_units=100, dropout=0.5):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        
        # CNN层 - 对时间维度进行卷积
        self.conv1 = nn.Conv1d(input_dim, cnn_filters[0], kernel_size=3, padding=0)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(cnn_filters[0], cnn_filters[1], kernel_size=3, padding=0)
        self.pool2 = nn.MaxPool1d(2)
        self.conv3 = nn.Conv1d(cnn_filters[1], cnn_filters[2], kernel_size=3, padding=0)
        self.pool3 = nn.MaxPool1d(2)
        
        # 计算CNN输出
        self._cnn_out_len = self._calc_cnn_output_len(seq_len)
        
        # Bi-LSTM
        self.lstm1 = nn.LSTM(
            input_size=cnn_filters[2],
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout)
        
        self.lstm2 = nn.LSTM(
            input_size=lstm_units * 2,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout2 = nn.Dropout(dropout)
        
        # 输出层
        self.fc = nn.Linear(lstm_units * 2, 1)
        
    def _calc_cnn_output_len(self, seq_len):
        """计算经过CNN后的序列长度"""
        length = seq_len
        # conv1: kernel=3, no padding
        length = length - 2
        # pool1: kernel=2
        length = length // 2
        # conv2: kernel=3
        length = length - 2
        # pool2: kernel=2
        length = length // 2
        # conv3: kernel=3
        length = length - 2
        # pool3: kernel=2
        length = length // 2
        return length
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            output: (batch,)
        """
        # (batch, seq_len, input_dim) -> (batch, input_dim, seq_len)
        x = x.transpose(1, 2)
        
        # CNN
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        
        # (batch, filters, length) -> (batch, length, filters)
        x = x.transpose(1, 2)
        
        # LSTM
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        
        # 最后时间步
        x = x[:, -1, :]
        
        output = self.fc(x).squeeze(-1)
        return output


def build_cnn_lstm_model(config, input_dim, seq_len):
    """构建CNN-LSTM模型"""
    model_cfg = config.get("model", {}).get("cnn_lstm", {})
    return CNNLSTMModelV2(
        input_dim=input_dim,
        seq_len=seq_len,
        cnn_filters=model_cfg.get("cnn_filters", [64, 128, 64]),
        lstm_units=model_cfg.get("lstm_units", 100),
        dropout=model_cfg.get("dropout", 0.5),
    )
