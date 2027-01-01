# 第四步（附加题）：用 RNN（LSTM）对 TE 数据集做预测
# 任务：根据最近 10 个时刻的 52 个过程变量，预测下一个时刻的反应器压力 x7（XMEAS(7)）
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from rnn_common import (DEVICE, TARGET, evaluate, make_sequences, predict,
                        split_by_time, train_model)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")
print("使用的设备：", DEVICE)

# ---------------- 1. 读取数据并构造样本 ----------------
train_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_train.csv"))
test_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_test.csv"))
feature_names = [c for c in train_set.columns if c != "fault"]

WINDOW = 10  # 用最近 10 个时刻来预测下一个时刻
EPOCHS = 50

X_all, y_all, runs = make_sequences(train_set, WINDOW, feature_names)
X_test, y_test, runs_test = make_sequences(test_set, WINDOW, feature_names)
print("训练样本：", X_all.shape, " 测试样本：", X_test.shape)

# 标准化：特征用训练集的均值和标准差，要预测的 y 也按训练集的均值和标准差缩放
scaler = StandardScaler().fit(X_all.reshape(-1, len(feature_names)))
X_all = scaler.transform(X_all.reshape(-1, len(feature_names))).reshape(X_all.shape).astype(np.float32)
X_test = scaler.transform(X_test.reshape(-1, len(feature_names))).reshape(X_test.shape).astype(np.float32)

y_mean = y_all.mean()
y_std = y_all.std()
y_all = ((y_all - y_mean) / y_std).astype(np.float32)
y_test_scaled = ((y_test - y_mean) / y_std).astype(np.float32)

# 训练集按时间顺序分出 20% 当验证集
train_idx, val_idx = split_by_time(runs)
X_train, y_train = X_all[train_idx], y_all[train_idx]
X_val, y_val = X_all[val_idx], y_all[val_idx]
print("训练集：", X_train.shape, " 验证集：", X_val.shape)

# ---------------- 2. 搭建并训练 LSTM ----------------
model, train_losses, val_losses, best_epoch = train_model(
    X_train, y_train, X_val, y_val, len(feature_names),
    hidden_size=32, num_layers=1, dropout=0.0, lr=0.001, epochs=EPOCHS)
print("验证集损失最低的一轮：", best_epoch)

# ---------------- 3. 评估 ----------------
val_mae, val_mse, val_rmse, _, _ = evaluate(predict(model, X_val), y_val, y_mean, y_std)
mae, mse, rmse, y_pred, y_true = evaluate(predict(model, X_test), y_test_scaled, y_mean, y_std)
print("验证集  MAE %.4f  MSE %.4f  RMSE %.4f" % (val_mae, val_mse, val_rmse))
print("测试集  MAE %.4f  MSE %.4f  RMSE %.4f" % (mae, mse, rmse))

# 对比：直接用当前时刻的 x7 当作下一时刻的预测值
x7_index = feature_names.index(TARGET)
current_value = scaler.inverse_transform(X_test[:, -1, :])[:, x7_index]
persist_mae, persist_mse, persist_rmse, _, _ = evaluate(
    (current_value - y_mean) / y_std, y_test_scaled, y_mean, y_std)
print("直接用当前值预测  MAE %.4f  MSE %.4f  RMSE %.4f" % (persist_mae, persist_mse, persist_rmse))

# ---------------- 4. 画图 ----------------
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(range(1, EPOCHS + 1), train_losses, label="训练集损失")
ax.plot(range(1, EPOCHS + 1), val_losses, label="验证集损失")
ax.axvline(best_epoch, color="gray", linestyle="--", label="第%d轮（验证损失最低）" % best_epoch)
ax.set_xlabel("训练轮数 epoch")
ax.set_ylabel("均方误差损失 MSE loss")
ax.set_title("基准 LSTM 训练损失曲线")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "12_LSTM基准损失曲线.png"), dpi=150)
plt.close()

# 测试集里第一段（故障 0，正常工况）的预测曲线
n_show = 500
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(range(n_show), y_true[:n_show], label="真实值", linewidth=1.5)
ax.plot(range(n_show), y_pred[:n_show], label="LSTM预测值", linewidth=1.2, linestyle="--")
ax.set_xlabel("测试样本序号（正常工况段）")
ax.set_ylabel("反应器压力 x7")
ax.set_title("基准 LSTM 预测结果与真实值对比（测试集前 %d 个样本）" % n_show)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "13_LSTM基准预测曲线.png"), dpi=150)
plt.close()

# 预测值和真实值的散点图
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_true, y_pred, s=4, alpha=0.3)
lo = min(y_true.min(), y_pred.min())
hi = max(y_true.max(), y_pred.max())
ax.plot([lo, hi], [lo, hi], "r--", label="y = x")
ax.set_xlabel("真实值")
ax.set_ylabel("预测值")
ax.set_title("基准 LSTM 预测值与真实值散点图（测试集）")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "14_LSTM基准预测散点图.png"), dpi=150)
plt.close()

# ---------------- 5. 保存结果 ----------------
pd.DataFrame({"epoch": range(1, EPOCHS + 1), "train_loss": train_losses, "val_loss": val_losses}).to_csv(
    os.path.join(RESULT_DIR, "LSTM_基准_损失曲线.csv"), index=False)
# 每一段故障的平均绝对误差，方便分析哪些工况预测得不好
abs_error = np.abs(y_pred - y_true)
mae_by_run = pd.DataFrame({"fault": range(22),
                           "MAE": [abs_error[runs_test == f].mean() for f in range(22)]})
mae_by_run.to_csv(os.path.join(RESULT_DIR, "LSTM_基准_各工况MAE.csv"), index=False)
with open(os.path.join(RESULT_DIR, "LSTM_基准结果.txt"), "w", encoding="utf-8") as f:
    f.write("窗口长度: %d\n" % WINDOW)
    f.write("hidden_size: 32, num_layers: 1, dropout: 0.0, lr: 0.001, epochs: %d\n" % EPOCHS)
    f.write("验证损失最低的轮数: %d\n" % best_epoch)
    f.write("验证集 MAE %.4f MSE %.4f RMSE %.4f\n" % (val_mae, val_mse, val_rmse))
    f.write("测试集 MAE %.4f MSE %.4f RMSE %.4f\n" % (mae, mse, rmse))
    f.write("直接用当前值预测 MAE %.4f MSE %.4f RMSE %.4f\n" % (persist_mae, persist_mse, persist_rmse))
torch.save(model.state_dict(), os.path.join(RESULT_DIR, "lstm_base.pt"))
print("结果已保存")
