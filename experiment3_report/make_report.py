from pathlib import Path
import csv,json
P=Path(__file__).resolve().parent

def load(name):
 with (P/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def accuracy(row):return f"{100*float(row['val_accuracy']):.2f}"
def loss(row):return f"{float(row['train_loss']):.3f}"
pre=load('flower_pretrained'); scratch=load('flower_scratch'); mnres=load('mnist_resnet18'); mnlen=load('mnist_lenet'); mnpre=load('mnist_resnet18_pretrained')
with (P.parent/'experiment2_report/full_20_metrics.csv').open() as f: alex=list(csv.DictReader(f))
results=json.loads((P/'mnist_test.json').read_text());results['mnist_resnet18_pretrained']=json.loads((P/'mnist_pretrained_test.json').read_text());samples=json.loads((P/'random_predictions.json').read_text())
indices=[1,2,3,10,20]
rows=[]
for i in indices:
 a=pre[i-1] if i<=len(pre) else None; b=scratch[i-1]; c=alex[i-1]
 fmt=lambda x: loss(x)+' / '+accuracy(x)+r'\%' if x else '--'
 rows.append(f'{i} & {fmt(a)} & {fmt(b)} & {fmt(c)} '+chr(92)*2)
flower_rows='\n'.join(rows)
sample_rows='\n'.join(f"{x['actual']} & {x['resnet']} ({x['resnet_prob']:.3f}) & {x['alexnet']} ({x['alexnet_prob']:.3f}) "+chr(92)*2 for x in samples)
digit_rows='\n'.join(f"{label} & {loss(rs[-1])} & {accuracy(rs[-1])}\\% & {results[key]['correct']}/{results[key]['count']} & {100*results[key]['accuracy']:.2f}\\% "+chr(92)*2 for label,key,rs in [('ResNet-18 从零','mnist_resnet18',mnres),('ResNet-18 预训练','mnist_resnet18_pretrained',mnpre),('LeNet 从零','mnist_lenet',mnlen)])
best=max(scratch,key=lambda x:float(x['val_accuracy']))
tex=r'''\documentclass[12pt,a4paper]{article}
\usepackage[UTF8,fontset=none]{ctex}
\setCJKmainfont{Noto Serif CJK SC}
\usepackage[margin=2.5cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,hyperref}
\hypersetup{hidelinks}
\title{深度学习实验三：ResNet 图像分类}
\author{吴秉寰 \quad 学号：2352662}
\date{2026年12月3日}
\begin{document}
\maketitle
\section{实验目的}
理解残差连接和 ResNet 的基本结构，完成课程代码中的残差块，并在花卉数据集上比较预训练、从零训练和实验二的 AlexNet。最后用 MNIST 数据集训练网络，比较手写数字分类结果。
\section{实验环境与数据}
实验在 Linux 机器上进行，使用 NVIDIA GeForce RTX 4090 Laptop GPU、Conda 环境 \texttt{tongji-dl}、PyTorch 2.5.1 和 torchvision 0.20.1。

花卉实验沿用实验二的划分：五类花卉共 3670 张图片，其中训练集 3306 张，验证集 364 张。两个 ResNet-34 实验使用相同的数据、图像预处理、训练参数和随机种子 42。训练图像随机裁剪到 $224\times224$ 并随机水平翻转，验证图像先缩放到 256，再中心裁剪到 $224\times224$。图像使用 ImageNet 均值 $(0.485,0.456,0.406)$ 和标准差 $(0.229,0.224,0.225)$ 归一化。

MNIST 原始训练集有 60000 张灰度图，我固定随机种子 42，将其中 50000 张用于训练、10000 张用于验证，原有的 10000 张测试图用于最终评估。输入保持 $28\times28$ 单通道，像素值缩放到 $[0,1]$；ResNet-18 的首层卷积改为单通道输入。
\section{ResNet 的结构}
残差块将输入 $x$ 与卷积层学习的输出 $F(x)$ 相加，得到 $\mathrm{ReLU}(F(x)+x)$。输入和输出的尺寸不同时，捷径分支用 $1\times1$ 卷积调整通道数或步长。课程模板中缺少两个残差块的前向计算，我补全了卷积、批归一化、ReLU 和残差相加的步骤\cite{he2016}。

ResNet-34 使用两个 $3\times3$ 卷积组成的 BasicBlock；ResNet-50 和 ResNet-101 使用 $1\times1$、$3\times3$、$1\times1$ 卷积组成的 Bottleneck。四个阶段的块数依次为：ResNet-34 和 ResNet-50 都是 $3,4,6,3$；ResNet-101 是 $3,4,23,3$。三种网络的结构见图\ref{fig:resnet}。每个残差块的输出与捷径分支相加后，再经过 ReLU。
\begin{figure}[p]\centering\includegraphics[width=\textwidth,height=.84\textheight,keepaspectratio]{resnet_architectures.pdf}\caption{ResNet-34、ResNet-50 与 ResNet-101 的结构。图中为五分类输出。}\label{fig:resnet}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=.92\textwidth]{residual_blocks.pdf}\caption{BasicBlock 和 Bottleneck 的残差连接}\label{fig:blocks}\end{figure}

\section{花卉分类}
\subsection{训练方法}
预训练实验加载课程指定的 ImageNet ResNet-34 权重，将最后的分类层替换为五类输出，并微调全部网络参数。按照指导书的默认设置训练 3 轮。从零训练实验使用相同结构和参数，随机初始化后训练 20 轮。两组使用交叉熵损失和 Adam 优化器，学习率为 $10^{-4}$，batch size 为 16。每轮记录训练损失与验证准确率，训练损失按样本数求平均。

预训练模型先在 ImageNet 上学习图像特征，再把这些参数作为花卉分类的初始值；从零训练则从随机参数开始。PyTorch 的迁移学习教程也采用加载预训练网络并替换分类层的方法\cite{transfer}。
\subsection{训练结果与 AlexNet 比较}
表\ref{tab:flowers}列出两个 ResNet 实验与实验二 AlexNet 在对应轮次的结果，曲线见图\ref{fig:curves}。每个单元格依次为训练损失和验证准确率。
\begin{table}[htbp]\centering\caption{花卉分类训练结果}\label{tab:flowers}\small
\begin{tabular}{rccc}\toprule
轮次 & ResNet-34 预训练 & ResNet-34 从零 & AlexNet 从零 \\\midrule
@FLOWER_ROWS@
\bottomrule\end{tabular}\end{table}
\begin{figure}[htbp]\centering\includegraphics[width=\textwidth]{flower_curves.pdf}\caption{花卉分类的训练损失和验证准确率}\label{fig:curves}\end{figure}

预训练 ResNet-34 在第 1 轮达到 @PRE1@\%，第 3 轮达到 @PRE3@\%；从零训练的 ResNet-34 在第 3 轮达到 @SCR3@\%。从零训练 20 轮时验证准确率为 @SCR20@\%，20 轮中的最高准确率为 @SCRBEST@\%，出现在第 @SCRBESTE@ 轮。预训练模型在前 3 轮收敛更快。

三组使用同一份花卉划分。实验二的 AlexNet 采用均值和标准差 0.5 的归一化、验证图像直接缩放到 $224\times224$，学习率为 $2\times10^{-4}$，batch size 为 32。表中同时反映了模型结构和训练设置的差异。验证准确率用于观察训练过程，最高轮次也是依据这份验证集选择的。
\subsection{单图预测}
我用固定随机种子从五类验证图片中各抽取一张，分别用预训练 ResNet-34 的最佳权重和实验二保存的 AlexNet 权重预测。表\ref{tab:samples}列出预测类别和最高类别的概率；所选文件名保存在 \texttt{random\_predictions.json} 中。
\begin{table}[htbp]\centering\caption{五张花卉图片的预测结果}\label{tab:samples}
\begin{tabular}{lll}\toprule
真实类别 & ResNet-34 预测（概率） & AlexNet 预测（概率） \\\midrule
@SAMPLE_ROWS@
\bottomrule\end{tabular}\end{table}

\section{MNIST 手写数字分类}
我用 ResNet-18 分别进行预训练微调和从零训练，并以从零训练的 LeNet 作为对照。预训练模型加载 ImageNet 权重，将第一层三个输入通道的权重相加为单通道，分类层改为 10 类输出；所有参数参与微调。三组使用同一份训练、验证及测试划分，各训练 3 轮，优化器为 Adam，学习率为 0.001，batch size 为 128。每轮根据验证准确率保存最佳权重，最后在 10000 张测试图片上评估。表\ref{tab:mnist}列出第 3 轮训练损失、验证准确率和最佳权重的测试结果。
\clearpage
\begin{table}[htbp]\centering\caption{MNIST 分类结果}\label{tab:mnist}
\begin{tabular}{lrrrr}\toprule
模型 & 训练损失 & 验证准确率 & 测试正确数 & 测试准确率 \\\midrule
@DIGIT_ROWS@
\bottomrule\end{tabular}\end{table}

\section{实验过程与结论}
本次实验在课程提供的代码和数据基础上完成，残差块代码、训练脚本、绘图与报告整理借助了 Codex。实验得到以下结果：
\begin{enumerate}
\item ResNet-34、50、101 使用不同数量和类型的残差块；捷径连接使块的输入能够与卷积输出相加。
\item 在相同花卉数据和训练设置下，预训练 ResNet-34 在第 3 轮的验证准确率为 @PRE3@\%，从零训练为 @SCR3@\%。
\item MNIST 上，从零训练的 ResNet-18、预训练 ResNet-18 和 LeNet 的测试准确率分别为 @MNRES@\%、@MNPRE@\% 和 @MNLEN@\%。
\end{enumerate}
每轮训练指标、样本预测结果和权重保存在实验目录中。
\begin{thebibliography}{9}
\bibitem{he2016} K. He, X. Zhang, S. Ren, and J. Sun. Deep Residual Learning for Image Recognition. \emph{Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition}, 2016, 770--778. \url{https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html}.
\bibitem{transfer} PyTorch. Transfer Learning for Computer Vision Tutorial. \url{https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html}.
\end{thebibliography}
\end{document}
'''
values={'FLOWER_ROWS':flower_rows,'SAMPLE_ROWS':sample_rows,'DIGIT_ROWS':digit_rows,'PRE1':accuracy(pre[0]),'PRE3':accuracy(pre[2]),'SCR3':accuracy(scratch[2]),'SCR20':accuracy(scratch[19]),'SCRBEST':accuracy(best),'SCRBESTE':best['epoch'],'MNRES':f"{results['mnist_resnet18']['accuracy']*100:.2f}",'MNPRE':f"{results['mnist_resnet18_pretrained']['accuracy']*100:.2f}",'MNLEN':f"{results['mnist_lenet']['accuracy']*100:.2f}"}
for k,v in values.items():tex=tex.replace('@'+k+'@',v)
(P/'main.tex').write_text(tex)
print(values)
