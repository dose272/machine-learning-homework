# 第六步：把前面的实验结果整理成 Word 实验报告
import ast
import os

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")

# 代码、数据和结果的 GitHub 下载链接，写在报告摘要里
DOWNLOAD_LINK = "https://github.com/dose272/machine-learning-homework"


# ---------------- 读取结果文件 ----------------
def read_kv(path):
    info = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ": " in line:
                key, value = line.split(": ", 1)
            else:
                # 形如 "测试集 MAE 1.0 MSE 2.0" 的行，把第一个数字前面的文字当作键
                words = line.split()
                first_number = next(i for i, w in enumerate(words) if w.replace(".", "", 1).isdigit())
                key = " ".join(words[:first_number])
                value = " ".join(words[first_number:])
            info[key] = value
    return info


def get_number(text):
    # 从 "MAE 1.2345 MSE 2.3 RMSE 4.5" 这样的字符串里取出所有数字
    return [float(v) for v in text.replace(",", " ").split() if v.replace(".", "", 1).isdigit()]


def pct(x):
    return "%.2f%%" % (x * 100)


method_df = pd.read_csv(os.path.join(RESULT_DIR, "分类方法对比.csv"))
opt_df = pd.read_csv(os.path.join(RESULT_DIR, "优化对比.csv"))
opt_info = read_kv(os.path.join(RESULT_DIR, "优化结果.txt"))
lstm_base = read_kv(os.path.join(RESULT_DIR, "LSTM_基准结果.txt"))
lstm_opt_info = read_kv(os.path.join(RESULT_DIR, "LSTM_优化结果.txt"))
lstm_opt_df = pd.read_csv(os.path.join(RESULT_DIR, "LSTM_优化过程.csv"))

acc_base = float(opt_df.loc[0, "测试集准确率"])
acc_window = float(opt_df.loc[1, "测试集准确率"])
acc_final = float(opt_df.loc[2, "测试集准确率"])
knn_acc = float(method_df.loc[method_df["方法"] == "KNN", "准确率"].iloc[0])
svm_acc = float(method_df.loc[method_df["方法"] == "SVM", "准确率"].iloc[0])
rf_acc = float(method_df.loc[method_df["方法"] == "随机森林", "准确率"].iloc[0])
km_acc = float(method_df.loc[method_df["方法"] == "KMeans(无监督)", "准确率"].iloc[0])
# 把网格搜索得到的参数写成中文
grid_params = ast.literal_eval(opt_info["网格搜索最好的参数"])
grid_text = "树数量 %d、最大深度 %s、叶节点最少样本数 %d" % (
    grid_params["n_estimators"],
    "不限制" if grid_params["max_depth"] is None else str(grid_params["max_depth"]),
    grid_params["min_samples_leaf"])
base_mae, base_mse, base_rmse = get_number(lstm_base["测试集 MAE"])
persist_mae, persist_mse, persist_rmse = get_number(lstm_base["直接用当前值预测 MAE"])
opt_mae, opt_mse, opt_rmse = get_number(lstm_opt_info["测试集 MAE"])
best_row = lstm_opt_df.iloc[-1]
best_val_mae = float(lstm_opt_df["验证集MAE"].min())

# ---------------- 建立文档 ----------------
doc = Document()

# 正文默认字体：中文宋体、西文 Times New Roman、小四号
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
for i in range(1, 4):
    style = doc.styles["Heading %d" % i]
    style.font.name = "Times New Roman"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.font.size = Pt(16 - 2 * i)


def para(text, bold=False, align=None, size=12):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def figure(file_name, caption):
    doc.add_picture(os.path.join(FIG_DIR, file_name), width=Inches(5.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(caption, align="center", size=10.5)


def table(df, caption, float_format="%.4f"):
    para(caption, align="center", size=10.5)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        t.rows[0].cells[j].text = str(c)
        for r in t.rows[0].cells[j].paragraphs[0].runs:
            r.bold = True
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = float_format % v if isinstance(v, float) else str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10.5)
    doc.add_paragraph()


# ---------------- 封面 ----------------
para("机器学习课程大作业实验报告", bold=True, align="center", size=22)
para("基于 TE 工业过程数据集的分类与预测实践", bold=True, align="center", size=16)
para("基础题：基于多类机器学习方法的数据集分类", align="center", size=12)
para("附加题：基于深度学习（LSTM）的数据集预测", align="center", size=12)
doc.add_paragraph()

# ---------------- 摘要 ----------------
doc.add_heading("摘要", level=1)
para("本实验使用 TE（Tennessee Eastman）工业过程数据集完成了分类和预测两部分任务。"
     "基础题中，用 KNN、SVM、随机森林三种有监督方法和 KMeans 一种无监督方法对 22 类工况进行分类，"
     "三种有监督方法的准确率分别为 %s、%s 和 %s，KMeans 的准确率为 %s，随机森林效果最好。"
     "通过滑动窗口特征提取和网格搜索调参，随机森林的准确率提高到 %s。"
     "附加题中，用 LSTM 根据最近若干时刻的 52 个过程变量预测下一时刻的反应器压力，"
     "基准模型的 MAE 为 %.4f；把预测目标改为变化量并调整网络结构后，MAE 降到 %.4f，RMSE 从 %.4f 降到 %.4f。"
     % (pct(knn_acc), pct(svm_acc), pct(rf_acc), pct(km_acc), pct(acc_final),
        base_mae, opt_mae, base_rmse, opt_rmse))
para("全部实验代码、训练和测试数据以及实验结果均已上传到 GitHub，下载链接：%s" % DOWNLOAD_LINK)
para("关键词：机器学习；故障分类；时间序列预测；随机森林；LSTM")

# ---------------- 一、实验概述 ----------------
doc.add_heading("一、实验概述", level=1)
doc.add_heading("1.1 实验任务", level=2)
para("本次实验选用 TE（Tennessee Eastman）工业过程数据集，完成了两部分内容：")
para("（1）基础题：实现基于多类机器学习方法的故障分类。使用了 K 近邻（KNN）、支持向量机（SVM）、随机森林三种有监督方法，"
     "以及 KMeans 一种无监督方法进行对比，比较各方法的准确率、召回率、精确率和 F1 值，可视化训练过程和结果，"
     "然后选择效果最好的随机森林进行优化。")
para("（2）附加题：实现基于深度学习方法的数据集预测。使用 RNN（LSTM）网络，根据最近若干个时刻的过程变量预测下一时刻的反应器压力，"
     "计算 MAE、MSE、RMSE 指标，并对模型进行优化。")

doc.add_heading("1.2 数据集背景", level=2)
para("TE 过程（Tennessee Eastman Process）是由美国 Eastman 化学公司的 Downs 和 Vogel 在 1993 年提出的一个化工过程仿真基准，"
     "被广泛用于过程监控和故障诊断算法的测试。整个过程包括反应器、冷凝器、气液分离器、循环压缩机和汽提塔五个主要单元，"
     "共有 41 个测量变量 XMEAS(1)~XMEAS(41) 和 11 个操纵变量 XMV(1)~XMV(11)，共 52 个变量，采样间隔为 3 分钟。")
para("数据集包含正常工况（编号 0）和 21 种故障（编号 1~21），共 22 类。故障类型包括阶跃变化、随机变化、缓慢漂移、阀门粘滞和常量偏差等。"
     "数据集已经划分好了训练集和测试集，每种工况各有一个训练文件（d00.dat~d21.dat）和一个测试文件（d00_te.dat~d21_te.dat）。"
     "训练文件中正常工况有 500 个采样时刻，各故障工况有 480 个采样时刻；测试文件每种工况都有 960 个采样时刻，"
     "其中故障是在第 160 个采样时刻才引入的，所以测试文件的前 160 个采样时刻实际上仍然是正常工况。")
para("本实验使用的数据来自 GitHub 上的公开数据集（camaramm/tennessee-eastman-profBraatz），在 step1_prepare_data.py 中读取原始文件。")

doc.add_heading("1.3 数据处理", level=2)
para("数据处理在 step1_prepare_data.py 中完成，主要步骤如下：")
para("（1）读取 44 个原始数据文件。其中 d00.dat 的存储方式和其他文件相反（变量在行、时间在列），需要转置。")
para("（2）测试文件的前 160 个采样时刻还没有引入故障，标签不准确，所以去掉每个测试文件的前 160 行。")
para("（3）给每个样本加上故障标签（0~21），再把 22 个工况的数据合并，保存为训练集和测试集两个 csv 文件，"
     "特征列命名为 x1~x41（测量变量）和 m1~m11（操纵变量）。")
para("（4）由于不同变量的数值范围差别很大（有的变量在 0.25 左右，有的在 4500 左右），在建模之前用 StandardScaler 对特征做标准化，"
     "标准化的参数只在训练集上计算，再应用到测试集。")
data_table = pd.DataFrame([
    ["训练集 TE_train.csv", 10580, 52, "0~21，共 22 类"],
    ["测试集 TE_test.csv", 17600, 52, "0~21，共 22 类"],
], columns=["数据文件", "样本数", "特征数", "类别"])
table(data_table, "表 1  处理后的训练集和测试集规模")

doc.add_heading("1.4 提交文件说明", level=2)
para("程序代码（code 文件夹）共 6 个文件，按下面的顺序运行即可复现全部结果：")
para("step1_prepare_data.py：读取原始数据，生成训练集和测试集文件；")
para("step2_classify.py：基础题，四种方法的分类实验；")
para("step3_optimize.py：基础题，对随机森林进行优化；")
para("step4_lstm_predict.py：附加题，基准 LSTM 预测实验；")
para("step5_lstm_optimize.py：附加题，对 LSTM 进行优化；")
para("step6_make_report.py：生成本实验报告。")
para("rnn_common.py 是附加题两个脚本共用的函数文件，不需要单独运行。")
para("数据文件在 data 文件夹（TE_raw 为原始数据，TE_train.csv 和 TE_test.csv 为处理后的训练集和测试集），"
     "可视化结果图在 results/figures 文件夹，各项指标结果在 results 文件夹。")

# ---------------- 二、基础题 ----------------
doc.add_heading("二、基础题：基于多类机器学习的分类", level=1)
doc.add_heading("2.1 所选方法概述", level=2)
para("（1）K 近邻（KNN）：对于一个新的样本，在训练集中找出与它距离最近的 k 个样本，把其中出现最多的类别作为预测结果。"
     "KNN 没有训练过程，计算简单，但预测速度慢，对特征的尺度敏感。本实验取 k=5。")
para("（2）支持向量机（SVM）：通过核函数把样本映射到高维空间，在这个空间中寻找使不同类别间隔最大的分类超平面。"
     "本实验使用 RBF 核，参数 C=1.0。")
para("（3）随机森林：一种集成学习方法，同时训练很多棵决策树，每棵树使用随机抽取的样本和特征，最终由所有树投票决定类别。"
     "随机森林不容易过拟合，还能给出特征重要性。本实验使用 100 棵树。")
para("（4）KMeans（无监督方法）：不使用任何标签，把样本聚成 k 个簇，使每个簇内的样本尽量接近。"
     "本实验设置簇数等于类别数 22。聚类得到的簇编号和故障编号不对应，评估时把每一簇改成簇内出现最多的真实标签，再计算指标。")

doc.add_heading("2.2 实验流程", level=2)
para("实验在 step2_classify.py 中完成，流程为：读取训练集和测试集 -> 标准化 -> 分别用三种有监督方法在训练集上训练 -> "
     "在测试集上预测 -> 用 sklearn 的 accuracy_score、precision_score、recall_score、f1_score 和 classification_report 评估 -> "
     "用 KMeans 对测试集聚类并评估 -> 画训练过程曲线、学习曲线、柱状图和混淆矩阵。")
para("由于原始数据的类别不便于直接观察，先用 PCA 把测试集的 52 个变量降到 3 维，画出三维散点图，如图 1 所示。"
     "前 3 个主成分解释了 64.4% 的方差，可以看到故障 6 和故障 18 对应的点已经和大部分样本明显分开，"
     "但绝大多数类别的点仍然混在中间一团里，说明直接用单个采样时刻的原始变量很难区分类别。")
figure("01_PCA三维散点图.png", "图 1  测试集的 PCA 三维散点图（按真实标签着色）")

doc.add_heading("2.3 实验结果与比较", level=2)
show_df = method_df.copy()
for c in ["准确率", "精确率", "召回率", "F1"]:
    show_df[c] = (show_df[c] * 100)
show_df["训练时间(s)"] = show_df["训练时间(s)"]
show_df["预测时间(s)"] = show_df["预测时间(s)"]
table(show_df, "表 2  四种方法在测试集上的分类指标（百分比）", float_format="%.2f")
para("从表 2 和图 4 可以看出，三种有监督方法中随机森林的效果最好，准确率为 %s，F1 值为 %.4f；"
     "SVM 次之（%s）；KNN 最差（%s）。KNN 效果差的原因是原始变量的噪声较大，单个采样时刻的样本之间区分度不高；"
     "而随机森林对噪声和特征尺度都不敏感，并且能自动组合多个变量进行判断。"
     % (pct(rf_acc), float(method_df.loc[method_df["方法"] == "随机森林", "F1"].iloc[0]), pct(svm_acc), pct(knn_acc)))
para("无监督方法 KMeans 的准确率只有 %s，明显低于有监督方法。这是因为 KMeans 在聚类时完全不知道故障标签，"
     "而 TE 数据集中有很多故障在变量上的表现非常相似（例如故障 3、9、15 和正常工况几乎一样），"
     "仅靠样本之间的距离很难把它们分开。这说明在故障分类任务中，有标签的训练数据是非常重要的。" % pct(km_acc))
para("图 2 是训练过程曲线。经典机器学习方法没有逐轮的损失曲线，所以这里画的是：KNN 的准确率随邻居数 k 的变化、"
     "SVM 的准确率随参数 C 的变化，以及随机森林的袋外误差（OOB error）随树数量的变化。"
     "可以看到 KNN 的准确率随 k 的增大略有提高，SVM 的准确率随 C 的增大先快速提高后趋于稳定，"
     "随机森林的袋外误差在树的数量达到 100 棵以后下降变得很慢。")
figure("02_训练过程曲线.png", "图 2  KNN、SVM 和随机森林的训练过程曲线")
para("图 3 是三种方法的学习曲线，横轴为训练样本数量，纵轴为准确率。三种方法的交叉验证准确率都随训练样本数量的增加而提高，"
     "训练集准确率都明显高于交叉验证准确率，说明在原始特征上模型存在一定的过拟合，也说明特征本身对类别的区分能力有限。")
figure("03_学习曲线.png", "图 3  三种有监督方法的学习曲线")
figure("04_方法对比柱状图.png", "图 4  四种方法的分类指标对比")
para("图 5 是四种方法的混淆矩阵，每一行对应真实标签，每一列对应预测标签，对角线上的数字表示分类正确的样本数。"
     "随机森林的混淆矩阵（图 6）中，大部分类别都被正确分类，但正常工况（0）、故障 3、9、15 之间互相混淆很严重，"
     "故障 8 和 13、故障 10、16 和 20 之间也容易混淆。这是因为这些故障在闭环控制下对过程变量的影响非常接近，"
     "只看一个采样时刻的 52 个变量很难区分，这也是后续优化要解决的问题。")
figure("05_混淆矩阵.png", "图 5  四种方法的混淆矩阵")
figure("06_随机森林混淆矩阵.png", "图 6  随机森林的混淆矩阵")

doc.add_heading("2.4 对随机森林进行优化", level=2)
para("优化实验在 step3_optimize.py 中完成。为了在不使用测试集的情况下选择参数，从训练集中按时间顺序划分出 20% 作为验证集，"
     "所有参数和方案都根据验证集准确率来选择，测试集只在最后评估时使用。"
     "需要注意的是，相邻采样时刻的窗口特征大部分是重叠的，所以不能随机划分训练部分和验证部分，否则两者几乎一样，验证结果会虚高。")
para("优化方法一：滑动窗口特征提取。原始数据每个样本只有一个采样时刻的 52 个变量，噪声较大。"
     "考虑到故障的影响会在一段时间内持续存在，对每个变量计算最近 w 个采样时刻的均值和标准差，"
     "特征数量变为 52×2=104 个。均值反映变量的水平，标准差反映变量的波动程度。窗口是按每种工况分别计算的，不会跨段。"
     "图 7 左图比较了不同窗口大小的影响，验证集准确率随窗口增大而提高，最终选择窗口大小为 %s。" % opt_info["最好的窗口大小"])
para("优化方法二：特征选择和 PCA 降维。在窗口特征的基础上，分别尝试了 SelectKBest 特征选择（保留 10~104 个特征）"
     "和 PCA 降维（保留 5~60 个主成分）。从图 7 的中图和右图可以看出，保留的特征越少，准确率越低，"
     "PCA 降维的效果下降得尤其明显。这说明随机森林本身对特征数量不敏感，减少特征只会丢失有用的信息，"
     "所以最终选择保留全部 104 个特征。")
para("优化方法三：网格搜索调参。使用 GridSearchCV 对随机森林的树数量（100、300、500）、最大深度（不限制、20、40）"
     "和叶节点最少样本数（1、2、4）进行网格搜索，交叉验证的折同样按时间顺序划分。搜索到的最优参数为 %s。"
     % grid_text)
figure("07_优化过程曲线.png", "图 7  窗口大小、特征选择和 PCA 降维对验证集准确率的影响")
opt_show = opt_df.copy()
opt_show["测试集准确率"] = opt_show["测试集准确率"] * 100
table(opt_show, "表 3  随机森林优化前后的测试集准确率（百分比）", float_format="%.2f")
para("从表 3 和图 8 可以看到，直接使用原始 52 个特征时随机森林的测试集准确率为 %s；改用滑动窗口特征后提高到 %s，"
     "提高了 %.2f 个百分点，是优化中最主要的一部分；再经过网格搜索选择参数后，准确率为 %s，与调参前基本持平，"
     "说明随机森林的默认参数已经比较合适。优化后的精确率、召回率和 F1 值分别为 %s、%s 和 %s（宏平均）。"
     % (pct(acc_base), pct(acc_window), (acc_window - acc_base) * 100, pct(acc_final),
        opt_info["优化后的精确率"].split()[0], opt_info["优化后的精确率"].split()[2],
        opt_info["优化后的精确率"].split()[4]))
figure("08_优化前后对比.png", "图 8  随机森林优化前后的测试集准确率对比")
para("图 9 是优化后随机森林的混淆矩阵，与图 6 相比，对角线明显更亮，故障 1、4、5、11、12、21 等类别的召回率提高到接近 1，"
     "故障 0、3、8、10、20 等类别的召回率也有提高，但故障 3、9、15 与正常工况之间的混淆仍然很严重，"
     "这几种故障在闭环控制下对过程变量的影响几乎一样，是该数据集公认的难以区分的类别。")
figure("09_优化后混淆矩阵.png", "图 9  优化后随机森林的混淆矩阵")
para("图 10 是优化后随机森林的变量重要性（均值特征和标准差特征的重要性按变量合并，取前 15 个），"
     "可以看到变量 m10（反应器冷却水流量）、m4（A 和 C 进料流量）、x21（反应器冷却水出口温度）、x9（反应器温度）等对分类的贡献较大，"
     "这些变量都与反应器的运行状态直接相关。"
     "图 11 是优化后特征的三维 PCA 散点图，与图 1 相比，不同类别之间分得更开，说明窗口特征确实提高了数据的可分性。")
figure("10_变量重要性.png", "图 10  优化后随机森林的变量重要性（前 15 个）")
figure("11_优化后特征PCA三维散点图.png", "图 11  优化后特征的 PCA 三维散点图（测试集）")
doc.add_heading("2.5 基础题小结", level=2)
para("本部分用 KNN、SVM、随机森林三种有监督方法和 KMeans 一种无监督方法完成了 TE 数据集 22 类故障的分类。"
     "随机森林效果最好，但只用原始特征时准确率只有 %s。通过滑动窗口特征提取和网格搜索调参，"
     "准确率提高到 %s。无监督方法的效果明显低于有监督方法。" % (pct(acc_base), pct(acc_final)))

# ---------------- 三、附加题 ----------------
doc.add_heading("三、附加题：基于深度学习的预测", level=1)
doc.add_heading("3.1 任务定义与方法概述", level=2)
para("预测任务：把 TE 数据集看成多变量时间序列，用最近 window 个采样时刻的 52 个变量作为输入，预测下一个时刻变量 x7"
     "（XMEAS(7)，反应器压力）的值。训练集和测试集仍然使用第一步生成的训练集和测试集，窗口只在同一段工况内部截取。")
para("所用方法：循环神经网络 RNN 中的 LSTM（长短期记忆网络）。LSTM 内部有输入门、遗忘门和输出门，能够记住较长时间范围内的信息，"
     "适合处理时间序列数据。网络结构为：一层 LSTM（隐藏单元 32 个）后接一个全连接层，取 LSTM 最后一个时刻的输出做预测。"
     "损失函数为均方误差 MSE，优化器为 Adam（学习率 0.001），训练 50 轮，批大小为 64。"
     "训练集按时间顺序划分 20% 作为验证集，训练过程中记录每一轮的训练损失和验证损失，并保留验证损失最低的那一轮模型。"
     "特征和预测目标都用训练集的均值和标准差做标准化，评估时再把预测值换回原始单位。")

doc.add_heading("3.2 基准 LSTM 实验结果", level=2)
para("基准实验在 step4_lstm_predict.py 中完成，窗口长度为 %s。测试集上的评估结果为：MAE = %.4f，MSE = %.4f，RMSE = %.4f。"
     "作为对比，如果不建模型、直接把当前时刻的 x7 当作下一时刻的预测值，MAE 为 %.4f，RMSE 为 %.4f。"
     % (lstm_base["窗口长度"], base_mae, base_mse, base_rmse, persist_mae, persist_rmse))
para("图 12 是基准 LSTM 的损失曲线，训练损失和验证损失都随轮数增加而稳定下降，第 %s 轮时验证损失最低，没有出现明显的过拟合。"
     % lstm_base["验证损失最低的轮数"])
figure("12_LSTM基准损失曲线.png", "图 12  基准 LSTM 的训练损失曲线")
figure("13_LSTM基准预测曲线.png", "图 13  基准 LSTM 在正常工况段的预测结果")
para("但是从整体指标看，基准 LSTM 的 MAE（%.4f）反而比直接用当前值预测（%.4f）更大。分析各工况的误差（图 23 中的浅色柱）发现，"
     "大部分工况的 MAE 在 1~3 之间，预测曲线（图 13）也能很好地跟随真实值；问题主要出在故障 6 和故障 18 这两个工况，"
     "它们的 MAE 分别高达 48 和 28。这两个工况下反应器压力稳定在 2900 以上，比训练集中同一故障的压力水平略高，"
     "而模型在训练时学到的是 x7 的绝对水平，遇到没有见过的水平时就预测错了。" % (base_mae, persist_mae))
figure("14_LSTM基准预测散点图.png", "图 14  基准 LSTM 预测值与真实值散点图")

doc.add_heading("3.3 对 LSTM 进行优化", level=2)
para("优化实验在 step5_lstm_optimize.py 中完成。针对上面的问题，依次尝试了下面几项改动，每项都训练一个模型，"
     "用验证集 MAE 判断，比当前方案更好就保留：")
para("（1）改变预测目标：不再直接预测 x7 的值，而是预测 x7 的变化量（下一时刻的值减去当前时刻的值），预测时再加上当前时刻的值。"
     "这样模型只需要学习压力如何变化，不受压力水平的影响。")
para("（2）隐藏单元数：尝试 16 个和 64 个。")
para("（3）窗口长度：尝试 5 和 20。")
para("（4）网络结构：尝试 2 层 LSTM 并加入 dropout（0.2）。")
para("（5）特征选择：计算每个变量与 x7 变化量的相关系数，只保留最相关的 15 个变量和 x7 本身，共 16 个变量。")
lstm_show = lstm_opt_df.copy()
table(lstm_show, "表 4  LSTM 优化过程中各方案的误差指标（验证集和测试集）", float_format="%.4f")
final_cfg = ast.literal_eval(lstm_opt_info["最终设置"])
layers_text = ("%d 层 LSTM（dropout %.1f）" % (final_cfg["layers"], final_cfg["dropout"])
               if final_cfg["layers"] > 1 else "1 层 LSTM")
kept_items = list(lstm_opt_df.loc[(lstm_opt_df["是否保留"] == "保留") & (lstm_opt_df["优化步骤"] != "1 预测目标"), "尝试的方案"])
dropped_items = list(lstm_opt_df.loc[lstm_opt_df["是否保留"] == "不保留", "尝试的方案"])
kept_text = "、".join(kept_items)
dropped_text = "、".join(dropped_items)
para("从表 4 和图 19 可以看出，把预测目标改为变化量后，验证集 MAE 从 %.4f 降到 %.4f，是优化中最有效的一项；"
     "之后尝试的方案中，%s 的验证集 MAE 更低，被保留下来，验证集 MAE 进一步降到 %.4f；"
     "%s 没有带来改善，没有被保留。"
     "最终保留的方案为：预测 x7 的变化量，隐藏单元数 %d，窗口长度 %d，%s，使用全部 %d 个变量。"
     % (float(lstm_opt_df.loc[0, "验证集MAE"]), float(lstm_opt_df.loc[1, "验证集MAE"]), kept_text, best_val_mae,
        dropped_text, final_cfg["hidden"], final_cfg["window"], layers_text, final_cfg["n_features"]))
figure("19_LSTM优化过程.png", "图 19  各方案的验证集 MAE")
figure("15_LSTM优化后损失曲线.png", "图 20  优化后 LSTM 的训练损失曲线")
para("优化后的模型在测试集上的指标为：MAE = %.4f，MSE = %.4f，RMSE = %.4f。与基准模型相比，MAE 下降了 %.2f%%，"
     "RMSE 下降了 %.2f%%，并且明显优于直接用当前值预测（MAE = %.4f，RMSE = %.4f），见图 21。"
     % (opt_mae, opt_mse, opt_rmse, (1 - opt_mae / base_mae) * 100, (1 - opt_rmse / base_rmse) * 100, persist_mae, persist_rmse))
figure("16_LSTM优化前后对比.png", "图 21  LSTM 优化前后误差指标对比（测试集）")
para("图 22 是优化后模型的预测曲线，上图为正常工况段，下图为故障 6 段。在故障 6 段，基准模型的预测值（灰色）逐渐偏离真实值，"
     "而优化后模型的预测值（橙色虚线）与真实值几乎完全重合。图 23 进一步比较了各工况的 MAE，"
     "可以看到基准模型在故障 6、13、18 上的误差很大，优化后所有工况的 MAE 都降到了 5 以下。")
figure("17_LSTM优化后预测曲线.png", "图 22  优化后 LSTM 的预测结果（正常工况段和故障 6 段）")
figure("18_LSTM各工况误差对比.png", "图 23  基准 LSTM 与优化后 LSTM 在各工况上的 MAE")

doc.add_heading("3.4 附加题小结", level=2)
para("本部分用 LSTM 实现了对 TE 过程反应器压力的单步预测。基准模型的 MAE 为 %.4f，在个别工况上预测很差；"
     "通过把预测目标改为变化量，并逐项尝试隐藏单元数、窗口长度、网络结构和特征选择，测试集 MAE 降到 %.4f，RMSE 从 %.4f 降到 %.4f。"
     % (base_mae, opt_mae, base_rmse, opt_rmse))

# ---------------- 四、总结 ----------------
doc.add_heading("四、实验总结", level=2)
para("本次实验完整地完成了 TE 数据集的下载、数据处理、分类建模、预测建模、模型优化和结果可视化。主要结论如下：")
para("（1）在 22 类故障分类任务中，随机森林、SVM、KNN 三种有监督方法的准确率分别为 %s、%s 和 %s，随机森林效果最好；"
     "无监督方法 KMeans 的准确率只有 %s，说明没有标签信息时很难区分 TE 数据集中的故障。"
     % (pct(rf_acc), pct(svm_acc), pct(knn_acc), pct(km_acc)))
para("（2）对随机森林的优化表明，滑动窗口特征提取是最有效的手段，把准确率从 %s 提高到 %s；"
     "特征选择和 PCA 降维会丢失信息，使准确率下降；网格搜索调参的改善很小。"
     % (pct(acc_base), pct(acc_window)))
para("（3）在预测任务中，基准 LSTM 由于学习了压力的绝对水平，在压力水平偏移的工况上预测很差；"
     "把预测目标改为变化量后，模型对压力水平不再敏感，MAE 从 %.4f 降到 %.4f。这说明针对数据特点设计输入和输出的形式，"
     "往往比单纯调整网络参数更重要。" % (base_mae, opt_mae))

out_path = os.path.join(BASE_DIR, "智能2401-2024040347-黄天石-机器学习大作业报告.docx")
doc.save(out_path)
print("报告已保存：", out_path)
