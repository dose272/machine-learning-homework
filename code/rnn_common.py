# 附加题共用的函数：构造时间窗口样本、搭建 LSTM 网络、训练和评估
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error

TARGET = "x7"  # 要预测的变量：XMEAS(7) 反应器压力
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- 1. 把时间序列切成 样本-标签 对 ----------------
# 每个样本是连续 window 个时刻的变量值（shape: window x 特征数）
# 标签是下一个时刻的 x7：
#   predict_delta=False 时，标签直接是 x7 的下一个值
#   predict_delta=True 时，标签是 x7 下一个值 减去 当前值（即变化量），预测时再加上当前值
# 每个故障的数据是单独一段，不能跨段取窗口，所以按 fault 分组处理
def make_sequences(data, window, feature_names=None, predict_delta=False):
    if feature_names is None:
        feature_names = [c for c in data.columns if c != "fault"]
    xs = []
    ys = []
    runs = []
    for fault, part in data.groupby("fault", sort=False):
        values = part[feature_names].values.astype(np.float32)
        target = part[TARGET].values.astype(np.float32)
        for i in range(len(part) - window):
            xs.append(values[i:i + window])
            if predict_delta:
                ys.append(target[i + window] - target[i + window - 1])
            else:
                ys.append(target[i + window])
            runs.append(fault)
    return np.array(xs), np.array(ys), np.array(runs)


# 训练集里每个故障段的后 20% 拿来当验证集（按时间顺序切，不随机打乱）
def split_by_time(runs, valid_ratio=0.2):
    train_idx = []
    val_idx = []
    for fault in np.unique(runs):
        idx = np.where(runs == fault)[0]
        cut = int(len(idx) * (1 - valid_ratio))
        train_idx.extend(idx[:cut])
        val_idx.extend(idx[cut:])
    return np.array(train_idx), np.array(val_idx)


# ---------------- 2. LSTM 网络 ----------------
class LstmModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(1)  # 只用最后一个时刻的输出


# ---------------- 3. 训练 ----------------
def train_model(X_train, y_train, X_val, y_val, n_features,
                hidden_size=32, num_layers=1, dropout=0.0, lr=0.001, epochs=50, batch_size=64):
    torch.manual_seed(0)
    # 多层 LSTM 使用 dropout 时，cuDNN 的实现会让程序在退出时报错，所以这种情况改用 PyTorch 自带的实现
    use_cudnn = not (num_layers > 1 and dropout > 0)
    torch.backends.cudnn.enabled = use_cudnn
    model = LstmModel(n_features, hidden_size, num_layers, dropout).to(DEVICE)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train_t = torch.tensor(X_train, device=DEVICE)
    y_train_t = torch.tensor(y_train, device=DEVICE)
    X_val_t = torch.tensor(X_val, device=DEVICE)
    y_val_t = torch.tensor(y_val, device=DEVICE)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    n = len(X_train_t)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pred = model(X_train_t[idx])
            loss = loss_fn(pred, y_train_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_losses.append(total_loss / n)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), y_val_t).item()
        val_losses.append(val_loss)

        # 记住验证集损失最低的那一轮模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
        if (epoch + 1) % 10 == 0:
            print("第 %d 轮  训练损失 %.6f  验证损失 %.6f" % (epoch + 1, train_losses[-1], val_losses[-1]))

    model.load_state_dict(best_state)
    torch.backends.cudnn.enabled = True
    return model, train_losses, val_losses, best_epoch


# ---------------- 4. 评估 ----------------
def predict(model, X):
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), 512):
            preds.append(model(torch.tensor(X[start:start + 512], device=DEVICE)).cpu().numpy())
    return np.concatenate(preds)


# 把标准化后的预测值换回原始单位，再算 MAE、MSE、RMSE
# base 不为空时（预测的是变化量），预测值和真实值都要加上当前时刻的 x7
def evaluate(y_pred_scaled, y_true_scaled, y_mean, y_std, base=None):
    y_pred = y_pred_scaled * y_std + y_mean
    y_true = y_true_scaled * y_std + y_mean
    if base is not None:
        y_pred = y_pred + base
        y_true = y_true + base
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return mae, mse, rmse, y_pred, y_true
