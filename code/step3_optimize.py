# 第三步：对效果最好的随机森林进行优化
# 用到的优化方法：滑动窗口特征提取、特征选择、PCA 降维、网格搜索调参
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")

train_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_train.csv"))
test_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_test.csv"))


# ---------------- 1. 滑动窗口特征提取 ----------------
# 原始数据每个时刻只有 52 个变量，噪声比较大。
# 这里对每个变量取最近 window 个时刻的均值和标准差，特征数变成 52 * 2 = 104 个。
# 每个故障的数据是单独的一段，所以窗口按故障分组来算，不能跨段。
def window_features(data, window):
    groups = data.drop(columns=["fault"]).groupby(data["fault"])
    mean_part = groups.rolling(window, min_periods=window).mean().reset_index(drop=True)
    std_part = groups.rolling(window, min_periods=window).std().reset_index(drop=True)
    X = np.hstack([mean_part.values, std_part.values])
    y = data["fault"].values
    ok = ~np.isnan(X).any(axis=1)  # 每段最前面 window-1 个样本算不出窗口，去掉
    return X[ok], y[ok]


# 用来把数据整理成 标准化后的 训练部分 和 验证部分
# 注意不能随机划分：相邻样本的窗口大部分是重叠的，随机划分会让训练部分和验证部分几乎一样。
# 所以按时间顺序划分，每一段故障数据的前 80% 用来训练，后 20% 用来验证。
def split_and_scale(X, y):
    train_idx = []
    val_idx = []
    for f in range(22):
        idx = np.where(y == f)[0]
        cut = int(len(idx) * 0.8)
        train_idx.extend(idx[:cut])
        val_idx.extend(idx[cut:])
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    scaler = StandardScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(X_val), y_tr, y_val


# ---------------- 2. 比较不同的窗口大小 ----------------
# 从训练集里按时间再分出 20% 当验证集，用来挑选参数，测试集只在最后评估用
window_list = [5, 10, 20, 30, 40]
acc_by_window = []
for w in window_list:
    Xa, ya = window_features(train_set, w)
    Xa_tr, Xa_val, ya_tr, ya_val = split_and_scale(Xa, ya)
    rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
    rf.fit(Xa_tr, ya_tr)
    acc_by_window.append(accuracy_score(ya_val, rf.predict(Xa_val)))
    print("窗口大小", w, "验证集准确率", round(acc_by_window[-1], 4))
best_window = window_list[int(np.argmax(acc_by_window))]
print("最好的窗口大小：", best_window)

# 用最好的窗口重新生成特征
X_all, y_all = window_features(train_set, best_window)
X_tr, X_val, y_tr, y_val = split_and_scale(X_all, y_all)
n_features = X_tr.shape[1]
print("窗口特征个数：", n_features)


def val_accuracy(model, X_tr_part, X_val_part):
    model.fit(X_tr_part, y_tr)
    return accuracy_score(y_val, model.predict(X_val_part))


# ---------------- 3. 特征选择 ----------------
k_list = [10, 20, 40, 60, 80, n_features]
acc_by_k = []
for k in k_list:
    selector = SelectKBest(f_classif, k=k).fit(X_tr, y_tr)
    acc_by_k.append(val_accuracy(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1),
                                selector.transform(X_tr), selector.transform(X_val)))
    print("保留特征数", k, "验证集准确率", round(acc_by_k[-1], 4))

# ---------------- 4. PCA 降维 ----------------
pca_list = [5, 10, 20, 40, 60]
acc_by_pca = []
for n in pca_list:
    pca = PCA(n_components=n, random_state=0).fit(X_tr)
    acc_by_pca.append(val_accuracy(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1),
                                   pca.transform(X_tr), pca.transform(X_val)))
    print("PCA 主成分数", n, "验证集准确率", round(acc_by_pca[-1], 4))

# ---------------- 5. 三种特征处理方式里，选验证集准确率最高的一种 ----------------
best_k = k_list[int(np.argmax(acc_by_k))]
best_n_pca = pca_list[int(np.argmax(acc_by_pca))]
options = [("全部特征", acc_by_k[-1]), ("特征选择", max(acc_by_k)), ("PCA降维", max(acc_by_pca))]
for name, acc in options:
    print("%s 验证集准确率 %.4f" % (name, acc))
feature_method = options[int(np.argmax([o[1] for o in options]))][0]
print("选择的特征处理方式：", feature_method)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].plot(window_list, acc_by_window, "o-")
axes[0].set_xlabel("滑动窗口大小")
axes[0].set_ylabel("验证集准确率")
axes[0].set_title("不同窗口大小的影响")
axes[1].plot(k_list, acc_by_k, "s-", color="orange")
axes[1].set_xlabel("保留的特征个数")
axes[1].set_ylabel("验证集准确率")
axes[1].set_title("SelectKBest 特征选择")
axes[2].plot(pca_list, acc_by_pca, "^-", color="green")
axes[2].set_xlabel("PCA 主成分个数")
axes[2].set_ylabel("验证集准确率")
axes[2].set_title("PCA 降维")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_优化过程曲线.png"), dpi=150)
plt.close()


# 按选好的方式生成特征；如果选的是全部特征，就不做处理
def fit_feature_tool(method, X_fit, y_fit):
    if method == "特征选择":
        return SelectKBest(f_classif, k=best_k).fit(X_fit, y_fit)
    if method == "PCA降维":
        return PCA(n_components=best_n_pca, random_state=0).fit(X_fit)
    return None


def use_feature_tool(tool, X):
    if tool is None:
        return X
    return tool.transform(X)


tool = fit_feature_tool(feature_method, X_tr, y_tr)
X_tr_sel = use_feature_tool(tool, X_tr)
X_val_sel = use_feature_tool(tool, X_val)

# ---------------- 6. 网格搜索调参 ----------------
# 参数候选：树的数量、最大深度、叶子节点最少样本数
# 交叉验证的折也按时间顺序来分，道理和上面一样
def make_time_folds(y, n_folds=3):
    folds = []
    chunks = []
    for f in range(22):
        idx = np.where(y == f)[0]
        chunks.append(np.array_split(idx, n_folds))
    for i in range(n_folds):
        val_idx = np.concatenate([c[i] for c in chunks])
        train_idx = np.concatenate([c[j] for c in chunks for j in range(n_folds) if j != i])
        folds.append((train_idx, val_idx))
    return folds


param_grid = {
    "n_estimators": [100, 300, 500],
    "max_depth": [None, 20, 40],
    "min_samples_leaf": [1, 2, 4],
}
grid = GridSearchCV(RandomForestClassifier(random_state=0, n_jobs=-1), param_grid,
                   cv=make_time_folds(y_tr), n_jobs=-1)
grid.fit(X_tr_sel, y_tr)
print("\n网格搜索最好的参数：", grid.best_params_)
print("网格搜索交叉验证准确率：", round(grid.best_score_, 4))

# ---------------- 7. 用最优设置在测试集上评估 ----------------
# 用全部训练数据重新训练最终模型
scaler_final = StandardScaler().fit(X_all)
X_all_std = scaler_final.transform(X_all)
X_test_final, y_test_final = window_features(test_set, best_window)
X_test_final = scaler_final.transform(X_test_final)
tool_final = fit_feature_tool(feature_method, X_all_std, y_all)
X_all_final = use_feature_tool(tool_final, X_all_std)
X_test_final = use_feature_tool(tool_final, X_test_final)
print("最终训练集", X_all_final.shape, "最终测试集", X_test_final.shape)

# 没有调参的随机森林（只用了窗口特征）
rf_default = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
rf_default.fit(X_all_final, y_all)
acc_default = accuracy_score(y_test_final, rf_default.predict(X_test_final))
print("只用窗口特征的随机森林 测试集准确率：%.4f" % acc_default)

# 最终模型
best_params = dict(grid.best_params_)
best_params.update({"random_state": 0, "n_jobs": -1})
rf_final = RandomForestClassifier(**best_params)
rf_final.fit(X_all_final, y_all)
y_pred_final = rf_final.predict(X_test_final)
acc_final = accuracy_score(y_test_final, y_pred_final)
print("优化后的随机森林 测试集准确率：%.4f" % acc_final)

# ---------------- 8. 保存结果和图 ----------------
# 读入第二步的基准结果，做优化前后的对比
base_results = pd.read_csv(os.path.join(RESULT_DIR, "分类方法对比.csv"))
acc_base = float(base_results.loc[base_results["方法"] == "随机森林", "准确率"].iloc[0])

compare = pd.DataFrame([
    ["原始52个特征 + 默认参数", acc_base],
    ["窗口特征 + 默认参数", acc_default],
    ["窗口特征 + %s + 最优参数" % feature_method, acc_final],
], columns=["方案", "测试集准确率"])
compare.round(4).to_csv(os.path.join(RESULT_DIR, "优化对比.csv"), index=False, encoding="utf-8-sig")
print("\n", compare.round(4).to_string())

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(compare["方案"], compare["测试集准确率"], color=["#8ecae6", "#219ebc", "#023047"])
for i, v in enumerate(compare["测试集准确率"]):
    ax.text(i, v + 0.01, "%.4f" % v, ha="center")
ax.set_ylim(0, 1)
ax.set_ylabel("测试集准确率")
ax.set_title("随机森林优化前后准确率对比")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_优化前后对比.png"), dpi=150)
plt.close()

# 优化后的混淆矩阵
cm = confusion_matrix(y_test_final, y_pred_final)
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(cm, cmap="Blues")
ax.set_title("优化后随机森林混淆矩阵")
ax.set_xlabel("预测标签")
ax.set_ylabel("真实标签")
ax.set_xticks(range(22))
ax.set_yticks(range(22))
ax.set_xticklabels(range(22))
ax.set_yticklabels(range(22))
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "09_优化后混淆矩阵.png"), dpi=150)
plt.close()

# 变量重要性：前 52 个是均值特征，后 52 个是标准差特征，同一个变量的两种特征重要性加在一起
importance = rf_final.feature_importances_
importance_by_variable = importance[:52] + importance[52:]
order = np.argsort(-importance_by_variable)[:15]
names = train_set.columns[:52]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([names[i] for i in order][::-1], importance_by_variable[order][::-1], color="#219ebc")
ax.set_xlabel("重要性")
ax.set_title("优化后随机森林的变量重要性（前 15 个）")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "10_变量重要性.png"), dpi=150)
plt.close()

# 优化后特征的三维 PCA 散点图
pca = PCA(n_components=3, random_state=0).fit(X_all_final)
X_test_pca = pca.transform(X_test_final)
rng = np.random.RandomState(0)
idx = rng.choice(len(X_test_pca), size=3000, replace=False)
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")
sc = ax.scatter(X_test_pca[idx, 0], X_test_pca[idx, 1], X_test_pca[idx, 2],
                c=y_test_final[idx], cmap="tab20", s=8)
ax.set_xlabel("主成分1")
ax.set_ylabel("主成分2")
ax.set_zlabel("主成分3")
ax.set_title("优化后特征的 PCA 三维散点图（测试集）")
fig.colorbar(sc, ax=ax, shrink=0.6, label="故障标签")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "11_优化后特征PCA三维散点图.png"), dpi=150)
plt.close()

precision_final = precision_score(y_test_final, y_pred_final, average="macro")
recall_final = recall_score(y_test_final, y_pred_final, average="macro")
f1_final = f1_score(y_test_final, y_pred_final, average="macro")
with open(os.path.join(RESULT_DIR, "分类报告_优化后随机森林.txt"), "w", encoding="utf-8") as f:
    f.write(classification_report(y_test_final, y_pred_final, digits=4))
with open(os.path.join(RESULT_DIR, "优化结果.txt"), "w", encoding="utf-8") as f:
    f.write("最好的窗口大小: %d\n" % best_window)
    f.write("特征处理方式: %s\n" % feature_method)
    f.write("网格搜索最好的参数: %s\n" % grid.best_params_)
    f.write("只用窗口特征的测试集准确率: %.4f\n" % acc_default)
    f.write("优化后的测试集准确率: %.4f\n" % acc_final)
    f.write("优化后的精确率 %.4f 召回率 %.4f F1 %.4f\n" % (precision_final, recall_final, f1_final))
print("\n优化完成，结果已保存")
