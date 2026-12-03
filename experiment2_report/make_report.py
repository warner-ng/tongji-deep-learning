from pathlib import Path
import csv, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent

def read(name):
 with (p/(name+'_metrics.csv')).open() as f: return list(csv.DictReader(f))
full=read('full_20'); halves=[read('half_seed_'+str(i)) for i in (11,22,33)]
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
for rows, label in [(full,'90% training')]+[(r,'50% seed '+str(s)) for r,s in zip(halves,(11,22,33))]:
 x=[int(v['epoch']) for v in rows]
 ax[0].plot(x,[float(v['train_loss']) for v in rows],label=label)
 ax[1].plot(x,[100*float(v['val_accuracy']) for v in rows],label=label)
ax[0].set(xlabel='Epoch',ylabel='Training cross entropy');ax[1].set(xlabel='Epoch',ylabel='Validation accuracy (%)')
for a in ax: a.grid(alpha=.25);a.legend(fontsize=7)
fig.tight_layout();fig.savefig(p/'training_curves.pdf');plt.close(fig)
acc=[100*float(r[-1]['val_accuracy']) for r in halves]; losses=[float(r[-1]['train_loss']) for r in halves]
rows='\n'.join(f"{s} & {r[-1]['train_count']} & {r[-1]['val_count']} & {float(r[-1]['train_loss']):.3f} & {float(r[-1]['val_accuracy'])*100:.2f}" + chr(92) + '% ' + chr(92)*2 for s,r in zip((11,22,33),halves))
best=max(full,key=lambda r:float(r['val_accuracy']))
tex=r'''\documentclass[12pt,a4paper]{article}
\usepackage[UTF8,fontset=none]{ctex}
\setCJKmainfont{Noto Serif CJK SC}
\usepackage[margin=2.5cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,hyperref}
\hypersetup{hidelinks}
\title{深度学习实验二：AlexNet 花卉图像分类}
\author{吴秉寰 \quad 学号：2352662}
\date{2026年11月24日}
\begin{document}
\maketitle
\section{实验目的}
熟悉卷积神经网络的训练和预测流程，理解 AlexNet 的主要结构，考察训练轮数和不同数据划分对损失及验证准确率的影响。
\section{实验环境与数据}
实验在 Linux 实体机运行，使用 Conda 环境 \texttt{tongji-dl}、PyTorch 2.5.1、torchvision 0.20.1 和 NVIDIA GeForce RTX 4090 Laptop GPU。花卉数据集共 3670 张，分为 daisy、dandelion、roses、sunflowers、tulips 五类。原有划分包含 3306 张训练图和 364 张验证图；额外实验按类别分别随机取约 50\% 作训练、10\% 作验证，其余约 40\% 未参与该次训练和验证。
\section{模型与方法}
采用课程代码中的五层卷积网络，卷积通道数依次为 48、128、192、192、128，使用 ReLU、三次最大池化和两处 Dropout（概率 0.5），全连接层为 4608、2048、2048、5。课程实现采用适合花卉五分类任务的精简结构\cite{alexnet}。训练图像随机裁剪至 $224\times224$ 并随机水平翻转；验证图像直接缩放至 $224\times224$。两者均按均值和标准差 0.5 归一化。
使用交叉熵损失、Adam 优化器，学习率 $2\times10^{-4}$，训练批量为 32。训练损失按样本数加权平均，验证准确率为正确数除以验证样本数。先使用原有划分训练 20 轮；再用随机种子 11、22、33 分别生成不同的分层划分，各训练 10 轮。每组重新初始化模型；种子同时影响初始化、打乱及增强，因此组间差异不只来自训练样本变化。
\section{结果与分析}
\subsection{训练轮数}
原有划分在第 1、10、20 轮的训练损失分别为 @L1@、@L10@、@L20@，验证准确率分别为 @A1@\%、@A10@\%、@A20@\%；最高验证准确率为 @BEST@\%（第 @BESTE@ 轮）。训练和验证曲线见图\ref{fig:curves}。训练损失总体下降，验证准确率在上升过程中有所波动。训练时使用的数据增强与 Dropout 会影响损失；验证时则使用固定缩放图像，并关闭 Dropout。较晚轮次的验证波动可能与有限验证集、优化过程及过拟合有关。Dropout 旨在缓解过拟合\cite{dropout}。
\begin{figure}[htbp]\centering\includegraphics[width=0.95\textwidth]{training_curves.pdf}\caption{不同设置下的训练损失与验证准确率}\label{fig:curves}\end{figure}
\subsection{不同数据划分的重复实验}
表\ref{tab:runs}列出三次独立运行第 10 轮的结果。准确率平均值为 @MEAN@\%，样本标准差为 @SD@ 个百分点；损失平均值为 @LOSSMEAN@，样本标准差为 @LOSSSD@。三次结果存在波动，实验中的验证集合和随机初始化均随种子变化。进一步比较不同训练集的影响时，可以固定独立测试集、增加重复次数并采用配对实验。
\begin{table}[htbp]\centering\caption{50\% 训练集的三次重复实验（第 10 轮）}\label{tab:runs}
\begin{tabular}{rrrrr}\toprule
种子 & 训练数 & 验证数 & 训练损失 & 验证准确率 \\\midrule
@ROWS@
\bottomrule\end{tabular}\end{table}
\subsection{单图预测}
使用此前训练保存的 \texttt{AlexNet.pth} 和课程的 \texttt{predict.py}，预测已有验证集中的一张蒲公英图像，最高概率为 dandelion（0.928）。这张图片来自验证集，预测结果展示了模型对该样本的分类。旧权重在整个原验证集上预测正确 249/364 张，即 68.41\%；它与上述新训练的模型是不同权重。
\section{实验过程与结论}
在已有课程环境和数据的基础上，借助 Codex 编写实验脚本、运行训练、记录每轮指标并整理报告。此次结果显示，随着训练轮数增加，训练损失总体降低，验证准确率在上升过程中有所波动；不同随机设置下的三次 50\% 训练实验也产生了可见的结果差异。完整指标、随机划分和训练脚本保存在报告目录中，便于复查。
\begin{thebibliography}{9}
\bibitem{alexnet} A. Krizhevsky, I. Sutskever, and G. E. Hinton. ImageNet Classification with Deep Convolutional Neural Networks. \emph{NeurIPS}, 2012. \url{https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c-Abstract.html}.
\bibitem{dropout} N. Srivastava et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. \emph{Journal of Machine Learning Research}, 15:1929--1958, 2014. \url{https://www.jmlr.org/papers/v15/srivastava14a.html}.
\end{thebibliography}
\end{document}
'''
replace={'L1':f"{float(full[0]['train_loss']):.3f}",'L10':f"{float(full[9]['train_loss']):.3f}",'L20':f"{float(full[19]['train_loss']):.3f}",'A1':f"{float(full[0]['val_accuracy'])*100:.2f}",'A10':f"{float(full[9]['val_accuracy'])*100:.2f}",'A20':f"{float(full[19]['val_accuracy'])*100:.2f}",'BEST':f"{float(best['val_accuracy'])*100:.2f}",'BESTE':best['epoch'],'MEAN':f'{statistics.mean(acc):.2f}','SD':f'{statistics.stdev(acc):.2f}','LOSSMEAN':f'{statistics.mean(losses):.3f}','LOSSSD':f'{statistics.stdev(losses):.3f}','ROWS':rows}
for k,v in replace.items(): tex=tex.replace('@'+k+'@',v)
(p/'main.tex').write_text(tex,encoding='utf8')
print('accuracy runs',acc,'mean',statistics.mean(acc),'sd',statistics.stdev(acc),'best',best)
