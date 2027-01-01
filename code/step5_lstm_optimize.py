# 第五步（附加题）：优化 LSTM 的预测效果
# 优化思路：每一项都试几个候选，用验证集的 MAE 来判断，比当前方案好就保留
#   1. 预测目标：直接预测 x7 的值  ->  改为预测 x7 的变化量（下一时刻减去当前时刻）
#   2. 隐藏单元数：16 / 32 / 64
#   3. 窗口长度：5 / 10 / 20
#   4. 网络结构：1 层 LSTM  ->  2 层 LSTM + dropout
#   5. 特征选择：52 个变量  ->  只保留和目标最相关的 16 个变量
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

train_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_train.csv"))
test_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_test.csv"))
feature_names = [c for c in train_set.columns if c != "fault"]
x7_index = feature_names.index(TARGET)
EPOCHS = 50

# ---------------- 1. 特征选择：计算每个变量和 x7 变化量的相关系数，取绝对值最大的 15 个 ----------------
# 因为要预测 x7 的变化量，算完还得把当前时刻的 x7 加回去，所以 x7 自己也要保留，一共 16 个变量
X_tmp, y_tmp, _ = make_sequences(train_set, 10, feature_names, predict_delta=True)
current_values = X_tmp[:, -1, :]
other_features = [c for c in feature_names if c != TARGET]
corr = np.array([abs(np.corrcoef(current_values[:, feature_names.index(c)], y_tmp)[0, 1]) for c in other_features])
selected_features = [TARGET] + [other_features[i] for i in np.argsort(-corr)[:15]]
print("选出的 16 个变量：", selected_features)


# ---------------- 2. 用一组设置训练并评估 ----------------
def run_trial(delta, hidden, window, layers, dropout, n_features):
    feats = feature_names if n_features == len(feature_names) else selected_features
    X_all, y_all, runs = make_sequences(train_set, window, feats, delta)
    X_test, y_test, runs_test = make_sequences(test_set, window, feats, delta)
    # 预测变化量时，最后要把当前时刻的 x7 加回去，这里先把原始值存下来
    current_all = X_all[:, -1, feats.index(TARGET)].copy()
    current_test = X_test[:, -1, feats.index(TARGET)].copy()

    scaler = StandardScaler().fit(X_all.reshape(-1, len(feats)))
    X_all = scaler.transform(X_all.reshape(-1, len(feats))).reshape(X_all.shape).astype(np.float32)
    X_test = scaler.transform(X_test.reshape(-1, len(feats))).reshape(X_test.shape).astype(np.float32)
    y_mean = y_all.mean()
    y_std = y_all.std()
    y_all = ((y_all - y_mean) / y_std).astype(np.float32)
    y_test_scaled = ((y_test - y_mean) / y_std).astype(np.float32)

    train_idx, val_idx = split_by_time(runs)
    model, train_losses, val_losses, best_epoch = train_model(
        X_all[train_idx], y_all[train_idx], X_all[val_idx], y_all[val_idx], len(feats),
        hidden_size=hidden, num_layers=layers, dropout=dropout, lr=0.001, epochs=EPOCHS)

    base_val = current_all[val_idx] if delta else None
    base_test = current_test if delta else None
    val_mae, val_mse, val_rmse, _, _ = evaluate(predict(model, X_all[val_idx]), y_all[val_idx], y_mean, y_std, base_val)
    mae, mse, rmse, y_pred, y_true = evaluate(predict(model, X_test), y_test_scaled, y_mean, y_std, base_test)
    info = (train_losses, val_losses, best_epoch)
    return (val_mae, val_mse, val_rmse), (mae, mse, rmse), info, y_pred, y_true, runs_test


# 当前方案，从基准设置开始
config = {"delta": False, "hidden": 32, "window": 10, "layers": 1, "dropout": 0.0, "n_features": len(feature_names)}
records = []
best_outputs = None

trials = [
    ("0 基准", "基准设置：预测x7的值，隐藏单元32，窗口10，1层LSTM，52个变量", {}),
    ("1 预测目标", "改为预测x7的变化量", {"delta": True}),
    ("2 隐藏单元数", "隐藏单元数 16", {"hidden": 16}),
    ("2 隐藏单元数", "隐藏单元数 64", {"hidden": 64}),
    ("3 窗口长度", "窗口长度 5", {"window": 5}),
    ("3 窗口长度", "窗口长度 20", {"window": 20}),
    ("4 网络结构", "2层LSTM + dropout 0.2", {"layers": 2, "dropout": 0.2}),
    ("5 特征选择", "只保留最相关的 16 个变量", {"n_features": 16}),
]

current_val, current_test, info, y_pred, y_true, runs_test = run_trial(**config)
best_outputs = (info, y_pred, y_true, runs_test)
records.append(["0 基准", trials[0][1], current_val[0], current_test[0], current_test[1], current_test[2], "基准"])
print("基准：验证 MAE %.4f  测试 MAE %.4f" % (current_val[0], current_test[0]))

# 第 1 项（预测目标）是单独试的；后面的每一项都在前面保留下来的设置基础上试
for step, description, change in trials[1:]:
    trial_config = dict(config)
    trial_config.update(change)
    val_m, test_m, info, y_pred, y_true, runs_test = run_trial(**trial_config)
    # 验证集 MAE 更低就保留这个改动
    if val_m[0] < current_val[0]:
        config = trial_config
        current_val, current_test = val_m, test_m
        best_outputs = (info, y_pred, y_true, runs_test)
        keep = "保留"
    else:
        keep = "不保留"
    records.append([step, description, val_m[0], test_m[0], test_m[1], test_m[2], keep])
    print("%s | %s | 验证 MAE %.4f  测试 MAE %.4f  -> %s" % (step, description, val_m[0], test_m[0], keep))

print("\n最终的设置：", config)
print("最终结果：验证 MAE %.4f  测试 MAE %.4f  MSE %.4f  RMSE %.4f" % (current_val[0], *current_test))

# 基准模型的各工况误差（用基准设置重新算一遍，保证和第四步一致）
base_config = {"delta": False, "hidden": 32, "window": 10, "layers": 1, "dropout": 0.0, "n_features": len(feature_names)}
_, _, base_info, y_pred_base, y_true_base, runs_base = run_trial(**base_config)

# ---------------- 3. 保存结果 ----------------
records_df = pd.DataFrame(records, columns=["优化步骤", "尝试的方案", "验证集MAE", "测试集MAE", "测试集MSE", "测试集RMSE", "是否保留"])
records_df.round(4).to_csv(os.path.join(RESULT_DIR, "LSTM_优化过程.csv"), index=False, encoding="utf-8-sig")
print("\n", records_df.round(4).to_string())

info, y_pred, y_true, runs_test = best_outputs
train_losses, val_losses, best_epoch = info
# 直接用当前值预测的误差
X_tmp_test, y_tmp_test, _ = make_sequences(test_set, 10, feature_names, predict_delta=False)
current_test_value = X_tmp_test[:, -1, x7_index]
persist_mae = np.abs(current_test_value - y_tmp_test).mean()
persist_mse = ((current_test_value - y_tmp_test) ** 2).mean()
persist_rmse = np.sqrt(persist_mse)

with open(os.path.join(RESULT_DIR, "LSTM_优化结果.txt"), "w", encoding="utf-8") as f:
    f.write("最终设置: %s\n" % config)
    f.write("选出的16个变量: %s\n" % selected_features)
    f.write("验证损失最低的轮数: %d\n" % best_epoch)
    f.write("验证集 MAE %.4f MSE %.4f RMSE %.4f\n" % current_val)
    f.write("测试集 MAE %.4f MSE %.4f RMSE %.4f\n" % current_test)
    f.write("直接用当前值预测 MAE %.4f MSE %.4f RMSE %.4f\n" % (persist_mae, persist_mse, persist_rmse))

# ---------------- 4. 画图 ----------------
# 优化后模型的损失曲线
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(range(1, EPOCHS + 1), train_losses, label="训练集损失")
ax.plot(range(1, EPOCHS + 1), val_losses, label="验证集损失")
ax.axvline(best_epoch, color="gray", linestyle="--", label="第%d轮（验证损失最低）" % best_epoch)
ax.set_xlabel("训练轮数 epoch")
ax.set_ylabel("均方误差损失 MSE loss")
ax.set_title("优化后 LSTM 训练损失曲线")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "15_LSTM优化后损失曲线.png"), dpi=150)
plt.close()

# 优化前后以及"直接用当前值预测"的指标对比
compare = pd.DataFrame([
    ["基准LSTM", np.abs(y_pred_base - y_true_base).mean(), ((y_pred_base - y_true_base) ** 2).mean()],
    ["优化后LSTM", current_test[0], current_test[1]],
    ["直接用当前值预测", persist_mae, persist_mse],
], columns=["方案", "MAE", "MSE"])
compare["RMSE"] = np.sqrt(compare["MSE"])
compare.round(4).to_csv(os.path.join(RESULT_DIR, "LSTM_优化对比.csv"), index=False, encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(3)
bar_width = 0.25
for i, m in enumerate(["MAE", "MSE", "RMSE"]):
    ax.bar(x + (i - 1) * bar_width, compare[m].values, bar_width, label=m)
    for j, v in enumerate(compare[m].values):
        ax.text(j + (i - 1) * bar_width, v, "%.2f" % v, ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(compare["方案"])
ax.set_ylabel("误差（原始单位）")
ax.set_title("LSTM 优化前后误差指标对比（测试集）")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "16_LSTM优化前后对比.png"), dpi=150)
plt.close()

# 优化后模型的预测曲线：正常工况段 和 故障6段（基准模型在故障6上预测得很差）
n_show = 500
fig, axes = plt.subplots(2, 1, figsize=(12, 8))
axes[0].plot(range(n_show), y_true[:n_show], label="真实值", linewidth=1.5)
axes[0].plot(range(n_show), y_pred[:n_show], label="优化后LSTM预测值", linewidth=1.2, linestyle="--")
axes[0].set_title("优化后 LSTM 预测结果（正常工况段前 %d 个样本）" % n_show)
axes[0].set_ylabel("反应器压力 x7")
axes[0].legend()
idx6 = np.where(runs_test == 6)[0][:n_show]
axes[1].plot(range(n_show), y_true[idx6], label="真实值", linewidth=1.5)
axes[1].plot(range(n_show), y_pred[idx6], label="优化后LSTM预测值", linewidth=1.2, linestyle="--")
axes[1].plot(range(n_show), y_pred_base[np.where(runs_base == 6)[0][:n_show]], label="基准LSTM预测值", linewidth=1.0, color="gray", alpha=0.7)
axes[1].set_title("优化后 LSTM 预测结果（故障 6 段）")
axes[1].set_xlabel("测试样本序号")
axes[1].set_ylabel("反应器压力 x7")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "17_LSTM优化后预测曲线.png"), dpi=150)
plt.close()

# 每个工况的平均绝对误差：基准 vs 优化后
mae_base_by_run = [np.abs(y_pred_base - y_true_base)[runs_base == f].mean() for f in range(22)]
mae_opt_by_run = [np.abs(y_pred - y_true)[runs_test == f].mean() for f in range(22)]
fig, ax = plt.subplots(figsize=(12, 4.5))
x = np.arange(22)
ax.bar(x - 0.2, mae_base_by_run, 0.4, label="基准LSTM", color="#8ecae6")
ax.bar(x + 0.2, mae_opt_by_run, 0.4, label="优化后LSTM", color="#023047")
ax.set_xticks(x)
ax.set_xlabel("故障编号（0 为正常工况）")
ax.set_ylabel("平均绝对误差 MAE")
ax.set_title("各工况的预测误差对比（测试集）")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "18_LSTM各工况误差对比.png"), dpi=150)
plt.close()

# 优化过程中验证集 MAE 的变化
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(records_df["尝试的方案"][::-1], records_df["验证集MAE"][::-1], color="#219ebc")
for i, v in enumerate(records_df["验证集MAE"][::-1]):
    ax.text(v, i, " %.3f" % v, va="center", fontsize=9)
ax.set_xlabel("验证集 MAE")
ax.set_title("各尝试方案的验证集 MAE（数值越小越好）")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "19_LSTM优化过程.png"), dpi=150)
plt.close()

print("\n优化完成，结果已保存")

# 训练了很多个模型，结束前把显存释放掉，避免退出时报错
import gc
gc.collect()
torch.cuda.empty_cache()
