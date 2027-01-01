# 第一步：读取 TE 数据集的原始文件，整理成训练集和测试集并保存为 csv
import os
import pandas as pd

# 本文件在 code 文件夹里，数据放在上一级目录的 data 文件夹里
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "TE_raw")

train_list = []
test_list = []

# fault 取 0 到 21，0 表示正常工况，1 到 21 表示 21 种故障
for fault in range(22):
    train_file = os.path.join(RAW_DIR, "d%02d.dat" % fault)
    test_file = os.path.join(RAW_DIR, "d%02d_te.dat" % fault)

    train_data = pd.read_csv(train_file, sep=r"\s+", header=None)
    test_data = pd.read_csv(test_file, sep=r"\s+", header=None)

    # d00.dat 这个文件的存储方式和其他文件相反，是 52 行(变量) x 500 列(时间)，要转置一下
    if train_data.shape[0] == 52:
        train_data = train_data.T

    # 转置后每一行是一个采样时刻，前 41 列是测量变量 XMEAS(1)-(41)，后 11 列是操纵变量 XMV(1)-(11)
    # 测试文件的前 160 行还没有引入故障，标签不准确，所以去掉
    test_data = test_data.iloc[160:]

    # 最后一列是故障标签
    train_data["fault"] = fault
    test_data["fault"] = fault

    train_list.append(train_data)
    test_list.append(test_data)
    print("故障", fault, "训练集", train_data.shape, "测试集", test_data.shape)

train_set = pd.concat(train_list, ignore_index=True)
test_set = pd.concat(test_list, ignore_index=True)

# 给特征列起名字，x1 到 x41 是测量变量，m1 到 m11 是操纵变量
column_names = ["x%d" % i for i in range(1, 42)] + ["m%d" % i for i in range(1, 12)] + ["fault"]
train_set.columns = column_names
test_set.columns = column_names

print("合并后训练集：", train_set.shape)
print("合并后测试集：", test_set.shape)

train_set.to_csv(os.path.join(BASE_DIR, "data", "TE_train.csv"), index=False)
test_set.to_csv(os.path.join(BASE_DIR, "data", "TE_test.csv"), index=False)
print("已保存 data/TE_train.csv 和 data/TE_test.csv")
