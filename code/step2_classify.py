# 第二步：用 4 种经典机器学习方法（KNN、SVM、随机森林、KMeans）对 TE 数据集做故障分类
# 其中 KNN、SVM、随机森林是有监督方法，KMeans 是无监督方法
import os
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 不弹窗，直接把图保存成文件
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  用来画三维图
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 让图里能显示中文
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------- 1. 读取数据 ----------------
train_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_train.csv"))
test_set = pd.read_csv(os.path.join(BASE_DIR, "data", "TE_test.csv"))

X_train = train_set.drop(columns=["fault"]).values
y_train = train_set["fault"].values
X_test = test_set.drop(columns=["fault"]).values
y_test = test_set["fault"].values
class_names = ["正常"] + ["故障%d" % i for i in range(1, 22)]

# 不同变量的数值范围差别很大（有的变量是 0.25，有的是 4500），所以要先标准化
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

print("训练集：", X_train_std.shape, " 测试集：", X_test_std.shape)

# ---------------- 2. 看一看数据的分布：用 PCA 降到 3 维画三维散点图 ----------------
pca = PCA(n_components=3, random_state=0)
X_test_pca = pca.fit_transform(X_test_std)
print("PCA 前 3 个主成分解释的方差比例：", pca.explained_variance_ratio_.round(3))

# 测试集样本太多，随机抽 3000 个点画图，不然看不清
rng = np.random.RandomState(0)
idx = rng.choice(len(X_test_pca), size=3000, replace=False)


fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")
sc = ax.scatter(X_test_pca[idx, 0], X_test_pca[idx, 1], X_test_pca[idx, 2],
                c=y_test[idx], cmap="tab20", s=8)
ax.set_xlabel("主成分1")
ax.set_ylabel("主成分2")
ax.set_zlabel("主成分3")
ax.set_title("测试集的 PCA 三维散点图（按真实标签着色）")
fig.colorbar(sc, ax=ax, shrink=0.6, label="故障标签")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_PCA三维散点图.png"), dpi=150)
plt.close()

# ---------------- 3. 建立模型并训练 ----------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
    "随机森林": RandomForestClassifier(n_estimators=100, oob_score=True,
                                     random_state=0, n_jobs=-1),
}

results = []
pred_list = {}

for name, model in models.items():
    t0 = time.time()
    model.fit(X_train_std, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test_std)
    pred_time = time.time() - t0
    pred_list[name] = y_pred

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro")
    recall = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")
    results.append([name, acc, precision, recall, f1, train_time, pred_time])

    print("\n==== %s ====" % name)
    print("准确率 %.4f  精确率 %.4f  召回率 %.4f  F1 %.4f" % (acc, precision, recall, f1))

    # 保存分类报告
    report = classification_report(y_test, y_pred, digits=4)
    with open(os.path.join(RESULT_DIR, "分类报告_%s.txt" % name), "w", encoding="utf-8") as f:
        f.write(report)

# ---------------- 4. 无监督方法 KMeans ----------------
# KMeans 不使用任何标签，直接把测试集样本聚成 22 簇
t0 = time.time()
kmeans = KMeans(n_clusters=22, random_state=0, n_init=10)
cluster = kmeans.fit_predict(X_test_std)
train_time = time.time() - t0

# 聚类得到的簇编号和故障编号不是一一对应的，所以把每一簇改成簇里出现最多的真实标签
cluster_to_label = {}
for c in range(22):
    members = y_test[cluster == c]
    if len(members) > 0:
        cluster_to_label[c] = np.bincount(members).argmax()
y_pred_kmeans = np.array([cluster_to_label[c] for c in cluster])
pred_list["KMeans(无监督)"] = y_pred_kmeans

acc = accuracy_score(y_test, y_pred_kmeans)
precision = precision_score(y_test, y_pred_kmeans, average="macro")
recall = recall_score(y_test, y_pred_kmeans, average="macro")
f1 = f1_score(y_test, y_pred_kmeans, average="macro")
results.append(["KMeans(无监督)", acc, precision, recall, f1, train_time, 0.0])
print("\n==== KMeans ====")
print("准确率 %.4f  精确率 %.4f  召回率 %.4f  F1 %.4f" % (acc, precision, recall, f1))
with open(os.path.join(RESULT_DIR, "分类报告_KMeans.txt"), "w", encoding="utf-8") as f:
    f.write(classification_report(y_test, y_pred_kmeans, digits=4))

results_df = pd.DataFrame(results, columns=["方法", "准确率", "精确率", "召回率", "F1", "训练时间(s)", "预测时间(s)"])
results_df.round(4).to_csv(os.path.join(RESULT_DIR, "分类方法对比.csv"), index=False, encoding="utf-8-sig")
print("\n", results_df.round(4).to_string())

# ---------------- 5. 画训练过程曲线 ----------------
# 经典机器学习方法没有逐个 epoch 的曲线，这里画的是：
# KNN 的邻居数 k、SVM 的参数 C 变化时准确率的变化，以及随机森林的袋外误差随树数量的变化
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

k_list = range(1, 21)
acc_list = []
for k in k_list:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_std, y_train)
    acc_list.append(accuracy_score(y_test, knn.predict(X_test_std)))
axes[0].plot(list(k_list), acc_list, "o-")
axes[0].set_xlabel("邻居数 k")
axes[0].set_xticks(range(1, 21, 2))
axes[0].set_ylabel("测试集准确率")
axes[0].set_title("KNN：准确率随 k 的变化")

c_list = [0.01, 0.1, 0.5, 1, 2, 5, 10, 20]
acc_list = []
for c in c_list:
    svm = SVC(C=c)
    svm.fit(X_train_std, y_train)
    acc_list.append(accuracy_score(y_test, svm.predict(X_test_std)))
    print("SVM C =", c, " 准确率 =", round(acc_list[-1], 4))
axes[1].semilogx(c_list, acc_list, "s-", color="orange")
axes[1].set_xlabel("参数 C（对数坐标）")
axes[1].set_ylabel("测试集准确率")
axes[1].set_title("SVM：准确率随 C 的变化")

# 随机森林用 warm_start 一棵一棵地往上加树，看袋外误差怎么变
rf = RandomForestClassifier(n_estimators=1, warm_start=True, oob_score=True,
                           random_state=0, n_jobs=-1)
n_trees = [10, 20, 40, 60, 80, 100, 120, 150, 200, 250, 300]
oob_errors = []
for n in n_trees:
    rf.set_params(n_estimators=n)
    rf.fit(X_train_std, y_train)
    oob_errors.append(1 - rf.oob_score_)
axes[2].plot(n_trees, oob_errors, "^-", color="green")
axes[2].set_xlabel("树的数量")
axes[2].set_ylabel("袋外误差(oob error)")
axes[2].set_title("随机森林：袋外误差随树数量的变化")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_训练过程曲线.png"), dpi=150)
plt.close()

# 学习曲线：训练样本越多，准确率怎么变
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, model) in zip(axes, models.items()):
    sizes, train_scores, test_scores = learning_curve(
        model, X_train_std, y_train, cv=3,
        train_sizes=np.linspace(0.1, 1.0, 6), cv=3, shuffle=True, random_state=0, n_jobs=-1)
    ax.plot(sizes, train_scores.mean(axis=1), "o-", label="训练集准确率")
    ax.plot(sizes, test_scores.mean(axis=1), "s-", label="交叉验证准确率")
    ax.set_xlabel("训练样本数")
    ax.set_ylabel("准确率")
    ax.set_title(name + " 学习曲线")
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_学习曲线.png"), dpi=150)
plt.close()

# ---------------- 6. 画结果对比图和混淆矩阵 ----------------
plot_names = ["KNN", "SVM", "随机森林", "KMeans(无监督)"]
plot_df = results_df.set_index("方法").loc[plot_names]

fig, ax = plt.subplots(figsize=(10, 5.5))
bar_width = 0.2
metric_names = ["准确率", "精确率", "召回率", "F1"]
x = np.arange(len(plot_names))
for i, m in enumerate(metric_names):
    ax.bar(x + (i - 1.5) * bar_width, plot_df[m].values, bar_width, label=m)
ax.set_xticks(x)
ax.set_xticklabels(plot_names)
ax.set_ylim(0, 1)
ax.set_ylabel("数值")
ax.set_title("四种方法的分类指标对比")
ax.legend()
for i, v in enumerate(plot_df["准确率"].values):
    ax.text(i - 1.5 * bar_width, v + 0.01, "%.3f" % v, ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_方法对比柱状图.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(17, 16))
for ax, name in zip(axes.ravel(), plot_names):
    cm = confusion_matrix(y_test, pred_list[name])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(name + " 混淆矩阵")
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_xticks(range(22))
    ax.set_yticks(range(22))
    ax.set_xticklabels(range(22), fontsize=8)
    ax.set_yticklabels(range(22), fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_混淆矩阵.png"), dpi=150)
plt.close()

# 单独把随机森林的混淆矩阵画大一点，看得更清楚
cm = confusion_matrix(y_test, pred_list["随机森林"])
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(cm, cmap="Blues")
ax.set_title("随机森林混淆矩阵")
ax.set_xlabel("预测标签")
ax.set_ylabel("真实标签")
ax.set_xticks(range(22))
ax.set_yticks(range(22))
ax.set_xticklabels(range(22))
ax.set_yticklabels(range(22))
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "06_随机森林混淆矩阵.png"), dpi=150)
plt.close()

print("\n所有图已保存到 results/figures 文件夹")
