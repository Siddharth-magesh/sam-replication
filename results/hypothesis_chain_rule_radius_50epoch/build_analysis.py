import csv
import json
import shutil
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'hypothesis-focused50-seed0'
FIG = OUT / 'figures'
TABLES = OUT / 'tables'
FIG.mkdir(exist_ok=True)
TABLES.mkdir(exist_ok=True)
def rows(name):
    return list(csv.DictReader((SOURCE / 'report' / name).open()))
def read(path):
    return json.loads(path.read_text())
names = ['pilot_sam_rho-0.05_seed-0', 'pilot_cr_rho-0.05_seed-0', 'pilot_cr_rho-0.025_seed-0', 'pilot_cr_rho-0.01_seed-0']
labels = ['SAM 0.05', 'CR 0.05', 'CR 0.025', 'CR 0.01']
colors = ['#245b86', '#bc433b', '#24846b', '#9966aa']
runs = [read(SOURCE/'runs'/n/'summary.json') for n in names]
epochs = [read(SOURCE/'runs'/n/'epochs.json') for n in names]
tests = [read(SOURCE/'runs'/n/'test.json')['test'] for n in names]
agg, local, geometry = rows('aggregate_diagnostics.csv'), rows('local_diagnostics.csv'), rows('geometry.csv')
events = [json.loads(s) for s in (SOURCE/'events.jsonl').read_text().splitlines()]
assert all(r['epochs']==50 and r['step']==8750 for r in runs)
assert len({read(SOURCE/'runs'/n/'initialization.json')['params_sha256'] for n in names})==1
assert len(agg)==24 and len(geometry)==24
assert max(float(r['chain_rule_agreement_relative_l2']) for r in agg) <= .001
for name in ['runs.csv','epochs.csv','aggregate_diagnostics.csv','local_diagnostics.csv','geometry.csv','hessian_ritz_values.csv','exploratory_comparisons.csv','costs.json']:
    shutil.copy2(SOURCE/'report'/name,TABLES/name)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.18})
def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=150,bbox_inches='tight')
    plt.close(fig)
fig, ax=plt.subplots(2,2,figsize=(7,5.2))
for es,l,c in zip(epochs,labels,colors):
    x=[e['epoch'] for e in es]
    ax[0,0].plot(x,[e['validation']['error_pct'] for e in es],label=l,color=c)
    ax[0,1].plot(x,[e['validation']['error_pct'] for e in es],color=c)
    ax[1,0].semilogy(x,[e['train_eval']['loss'] for e in es],color=c)
    ax[1,1].plot(x,[e['validation']['loss'] for e in es],color=c)
ax[0,0].set_ylabel('Validation error (%)');ax[0,0].legend(fontsize=8)
ax[0,1].set(xlim=(30,50),ylim=(3.8,8),ylabel='Validation error (%)',title='Late training')
ax[1,0].set_ylabel('Training loss (log scale)');ax[1,1].set_ylabel('Validation loss')
for a in ax.flat:a.set_xlabel('Epoch')
save(fig,'learning')
fig, ax=plt.subplots(1,2,figsize=(7,3.4))
for n,l,c in zip(names,labels,colors):
    rr=sorted([r for r in agg if r['run']==n],key=lambda r:int(r['epoch']))
    x=[int(r['epoch']) for r in rr]
    ax[0].plot(x,[float(r['raw_cosine']) for r in rr],'-o',label=l,color=c,markersize=3)
    ax[1].plot(x,[float(r['common_buffer_optimizer_cosine']) for r in rr],'-o',color=c,markersize=3)
ax[0].set_ylabel('SAM / CR direction cosine');ax[0].set_title('Averaged gradients');ax[0].legend(fontsize=8)
ax[1].set_title('Common momentum buffer');ax[1].set_ylabel('Update-direction cosine')
for a in ax:a.set_xlabel('Epoch')
save(fig,'alignment')
fig, ax=plt.subplots(1,2,figsize=(7,3.4))
for n,l,c in zip(names,labels,colors):
    rr=[r for r in local if r['run']==n and int(r['epoch'])==50]
    rad=sorted({float(r['rho']) for r in rr})
    for a,key in zip(ax,['correction_ratio','taylor_residual']):
        a.loglog(rad,[np.mean([float(r[key]) for r in rr if float(r['rho'])==rho]) for rho in rad],'-o',label=l,color=c,markersize=3)
ax[0].set_ylabel('Mean correction / probe-gradient norm');ax[0].legend(fontsize=8)
ax[1].set_ylabel('Mean relative Taylor residual')
for a in ax:a.set_xlabel('Diagnostic radius at epoch 50')
save(fig,'radius')
fig, ax=plt.subplots(1,2,figsize=(7,3.5))
for n,l,c in zip(names,labels,colors):
    rr=sorted([r for r in geometry if r['run']==n],key=lambda r:int(r['epoch']))
    for a,key in zip(ax,['sharpness_lower_bound','largest_algebraic']):
        a.semilogy([int(r['epoch']) for r in rr],[float(r[key]) for r in rr],'-o',label=l,color=c,markersize=3)
ax[0].set_ylabel('Sharpness lower bound (radius 0.05)');ax[0].legend(fontsize=8)
ax[1].set_ylabel('Largest algebraic Ritz value')
for a in ax:a.set_xlabel('Epoch')
save(fig,'geometry')
costkeys=['training_seconds','compilation_seconds','evaluation_seconds','diagnostic_seconds','checkpoint_seconds']
fig,ax=plt.subplots(figsize=(7,2.7));bottom=np.zeros(4)
for key,label in zip(costkeys,['Training','First-call compilation + step','Evaluation','Diagnostics','Checkpoint I/O']):
    vals=np.array([r['costs'][key]/3600 for r in runs]);ax.bar(labels,vals,bottom=bottom,label=label);bottom+=vals
ax.set_ylabel('Recorded component hours');ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1));save(fig,'cost')
def table_rows(values):
    return '\n'.join(' & '.join(map(str,v))+r' \\' for v in values)
finaltable=table_rows([[l,f"{r['validation']['error_pct']:.2f}",f"{r['validation']['loss']:.4f}",f"{t['error_pct']:.2f}",f"{t['loss']:.4f}"] for l,r,t in zip(labels,runs,tests)])
geotable=table_rows([[l,f"{float(rr['sharpness_lower_bound']):.4f}",f"{float(rr['largest_algebraic']):.2f}",f"{float(rr['final_lanczos_residual']):.2f}"] for n,l in zip(names,labels) for rr in geometry if rr['run']==n and rr['epoch']=='50'])
costtable=table_rows([[l]+[f"{r['costs'][k]/3600:.2f}" for k in costkeys]+[f"{sum(e.get('attempt_wall_seconds',0) for e in events if e.get('run')==n)/3600:.2f}"] for n,l,r in zip(names,labels,runs)])
text=r'''\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,float,microtype,xcolor,hyperref}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
\newcommand{\plot}[3]{\begin{figure}[H]\centering\includegraphics[width=\linewidth]{figures/#1.pdf}\caption{#2}\label{#3}\end{figure}}
\begin{document}
\begin{center}{\LARGE Chain-Rule Correction and Perturbation Radius in SAM}\\[6pt]{\large Completed 50-Epoch Hypothesis Study}\\[4pt]CIFAR-10 / WideResNet-28-10 / seed 0\\December 4, 2026\end{center}
\section{Question and experimental design}
Does retaining the derivative of SAM's normalized perturbation improve generalization, and can a smaller perturbation radius make this correction more useful? Four independent trajectories completed 50 epochs each: SAM at $\rho=0.05$, followed by CR-SAM at $0.05$, $0.025$, and $0.01$. These are four configurations at one seed, not four independent repetitions of the same comparison.

All runs used the authors' 36,220,634-parameter WRN-28-10, float32, and the same initialization hash. The stratified split contains 45,000 training and 5,000 validation examples (split seed 2026). Augmentation uses horizontal flipping, reflection padding by four pixels and random $32\times32$ crops. Channel normalization is estimated from the training subset. Seeded epoch shuffling and augmentation are shared across configurations.

Each update averages eight sequential logical batches of 32 examples (global batch 256). There are 175 updates per epoch, dropping 200 training examples from each epoch's shuffled order, and 8,750 updates per run. SGD uses Nesterov momentum 0.9, L2 coefficient $\lambda=0.0005$, and global gradient clipping at 5 after aggregation. The learning rate is
\begin{equation}\eta_t=\frac{0.1}{2}\left[1+\cos\left(\frac{\pi t}{8750}\right)\right],\quad t=0,\ldots,8749.\label{eq:lr}\end{equation}
Each trajectory starts a fresh full-horizon schedule. BatchNorm retains separate local states from the original forward pass; the perturbed pass starts from the same incoming state and uses the same inputs and stochastic key. Evaluation uses averaged local BatchNorm states.

\textbf{Selection was validation-only.} Final-epoch validation error selects among the three CR radii, with validation loss and then smaller radius as tie-breakers. Selection froze at 21:45:21 UTC on December 4. All four official 10,000-example test evaluations occurred afterward. The selected radius was 0.05, so the existing matched SAM baseline was reused. No fifth training run was needed. This is a focused exploratory CR radius study, not an equally budgeted independent search for both methods.

\textbf{Main result.} SAM achieved 4.25\% test error; the selected CR-SAM achieved 4.42\%. The tested correction and smaller radii did not improve the final measured accuracy. The remaining sections explain the training dynamics, numerical checks, geometry and cost behind this outcome.
\clearpage
\section{What was corrected, and what the checks establish}
For one logical batch, let $L(w)=\ell(w)+\lambda\|w\|^2/2$ include the L2 penalty. With $g=\nabla L(w)$, define
\begin{align}
u&=g/\|g\|_2, & z&=w+\rho u, & a&=\nabla L(z),\label{eq:probe}\\
d_{\rm SAM}&=a, & d_{\rm CR}&=a+c, & c&=\frac{\rho}{\|g\|_2}H(w)(I-uu^\top)a.\label{eq:correction}
\end{align}
Here $H(w)=\nabla^2L(w)$ is evaluated at the original weights. The implementation computes the Hessian--vector product without constructing the Hessian, holding its projected vector constant. Zero base gradient uses zero perturbation and correction. Standard SAM differentiates the loss at the perturbed point without propagating through the perturbation. The correction is formed separately within each logical batch; directions are then averaged, clipped, and passed to the momentum optimizer.

Equation~\eqref{eq:correction} is the full derivative of the explicit surrogate $L(w+\rho u(w))$ where differentiable. It is not a proof that standard SAM incorrectly differentiates the exact inner-maximized robust objective. Exact inner maximization and differentiation through an approximate normalized-gradient step are different constructions. Mathematical agreement therefore establishes implementation fidelity, not improved generalization.

Diagnostics were saved at epochs 1, 10, 20, 30, 40 and 50 for all four trajectories: 24 checkpoints. At each checkpoint, the first diagnostic logical batch compared the assembled HVP correction with direct autodifferentiation through the perturbation. The maximum relative L2 discrepancy was $1.729\times10^{-4}$, below the prescribed $10^{-3}$ tolerance. Explicit stop-gradient differentiation agreed with standard SAM exactly in all 24 recorded comparisons. These are checks at sampled states and batches, not an exhaustive numerical proof.

\section{Final predictive performance}
\begin{table}[H]\centering\small
\begin{tabular}{lrrrr}\toprule
Configuration & Val. error (\%) & Val. loss & Test error (\%) & Test loss\\\midrule
@@FINAL@@
\bottomrule\end{tabular}
\caption{Final epoch-50 cross-entropy and classification error. Losses here exclude the L2 penalty. Lower values are better.}\label{tab:final}\end{table}
At the shared radius, CR-SAM has 0.20 percentage points higher validation error and 0.17 points higher test error: 10 more validation mistakes and 17 more test mistakes. The selected-radius comparison is the same comparison, not additional evidence. CR at 0.025 ties CR at 0.05 on test error, but has slightly higher test loss and worse validation error. CR at 0.01 has the largest test loss and test error of the three CR runs. The test tie must not revise the frozen radius selection.
\clearpage
\section{Training dynamics and generalization}
\plot{learning}{All 50 epoch measurements, with a late-training view. Training loss is evaluated without augmentation; validation uses the held-out split.}{fig:learning}
All trajectories learn and reach low training loss. SAM has lower validation error than all three CR runs at epochs 10, 20, 30, 40 and 50. Early ordering is different: at epoch 1, CR at 0.025 has 41.58\% validation error versus SAM's 44.32\%. An early advantage does not persist to the final endpoint, which is why the two-epoch study cannot substitute for this longer comparison.

Final training accuracy is 99.993\% for SAM, 99.956\% for CR at 0.05, 99.998\% for CR at 0.025, and 100\% for CR at 0.01. The smallest-radius model fits the training set most closely, but this does not improve held-out performance. Final validation-minus-training loss gaps are respectively 0.1209, 0.1293, 0.1407 and 0.1637. Within CR, shrinking the radius is associated with lower training loss and a larger loss gap; this is consistent with weaker regularization, but does not isolate a causal mechanism.

The best observed validation errors anywhere along the trajectories were 4.12\% (SAM, epoch 46), 4.28\% (CR 0.05, epoch 47), 4.50\% (CR 0.025, epoch 46), and 4.56\% (CR 0.01, first at epoch 48). These are descriptive values only: the protocol evaluated final checkpoints, not validation-selected epochs. Final-epoch differences should not be replaced with these more favorable intermediate values.
\clearpage
\section{The correction changes directions, especially late in training}
\plot{alignment}{Counterfactual SAM and CR directions computed at the same checkpoint and its training radius. The right panel uses the same incoming momentum buffer for both updates.}{fig:alignment}
Early direction cosines are nearly one. By epoch 50, averaged-gradient cosines are 0.9440 on the SAM trajectory, 0.8806 on CR 0.05, 0.9507 on CR 0.025, and 0.9710 on CR 0.01. The correction is therefore not universally negligible. On the CR trajectories, smaller training radii are associated with closer SAM/CR direction agreement at the final checkpoints.

Common-buffer optimizer-direction cosines at epoch 50 are 0.9359, 0.9688, 0.9721 and 0.9936 in the same order. Momentum changes how a gradient discrepancy translates into an update discrepancy. These diagnostic pairs share a checkpoint and buffer; they are not the cosine between the separately trained SAM and CR runs, whose weights and momentum histories have diverged.

The mean local ratio $\|c\|_2/\|a\|_2$ at epoch 50, measured at each run's own radius, is 0.801 (SAM checkpoint), 0.704 (CR 0.05), 0.656 (CR 0.025), and 0.344 (CR 0.01). The SAM value is hypothetical: standard SAM never applies this correction. A mean of eight local norm ratios is not the ratio of norms after gradient averaging, because vector cancellation matters.

Clipping occurred on approximately 0.137\%, 0.137\%, 0.149\% and 0.160\% of training updates, respectively. Thus clipping was rare overall. Neither a large local correction ratio nor an altered direction by itself demonstrates a beneficial optimization effect: the final predictive comparison remains unfavorable to CR in this study.
\clearpage
\section{Radius dependence at fixed checkpoints}
\plot{radius}{Epoch-50 diagnostic sweeps. Each line holds one trained checkpoint fixed and averages eight local measurements. The horizontal axis is the diagnostic radius, not a new training run. Both axes use logarithmic scales.}{fig:radius}
The correction ratio generally increases as the diagnostic radius grows. The smallest-radius trained checkpoint can nevertheless be highly sensitive when probed at a much larger radius. This separates two effects: the immediate effect of changing the perturbation radius at fixed weights, and the different weights reached after training with another radius. The diagnostic sweep measures the first; the four training trajectories combine both.

The relative Taylor residual is
\begin{equation}
R(\rho)=\frac{|L(w+\rho u)-L(w)-\rho\|g\|_2|}{\max(\rho\|g\|_2,10^{-12})}.\label{eq:taylor}
\end{equation}
At each final checkpoint's training radius, mean residuals are 4.156 for SAM, 1.603 for CR 0.05, 1.453 for CR 0.025, and 1.155 for CR 0.01. These ratios show that the first-order prediction can be inaccurate relative to its own magnitude late in training. A small denominator can amplify the relative residual; these numbers do not mean that the absolute loss increase is necessarily large. Nonsmooth activation boundaries can also contribute to finite-radius approximation errors.

The sweep supports radius-sensitive correction and approximation error at fixed states. It does not establish that reducing the training radius improves generalization: final CR validation error was 4.42\%, 4.62\%, and 4.56\% at radii 0.05, 0.025, and 0.01. This ordering is not monotonic. The chosen radius is the upper boundary of the tested CR grid, so the experiment does not identify a global optimal radius.
\clearpage
\section{Sharpness and Hessian estimates}
\plot{geometry}{Common-radius sharpness and approximate Hessian curvature on the fixed 256-example training subset, using frozen mean BatchNorm statistics. These are diagnostic estimates, not population quantities.}{fig:geometry}
\begin{table}[H]\centering\small\begin{tabular}{lrrr}\toprule
Configuration & Sharpness lower bound & Largest Ritz value & Lanczos residual\\\midrule
@@GEO@@
\bottomrule\end{tabular}\caption{Epoch-50 geometry at a common sharpness radius of 0.05.}\label{tab:geo}\end{table}
At the shared training radius, CR has approximately 2.89 times SAM's sharpness lower bound and 4.76 times its largest algebraic Ritz estimate. Thus this run does not support a claim that the correction reaches a flatter endpoint by these metrics. CR at 0.025 has the lowest final measured sharpness and curvature, but it does not have the lowest test error. Flatter according to these diagnostics is not equivalent to better generalization.

Sharpness uses two restarts and ten projected-ascent steps and is only a lower bound on the inner maximum. Curvature uses ten Lanczos iterations; nonzero residuals in Table~\ref{tab:geo} make clear that eigenvalues are approximate. Both metrics use data loss, frozen BatchNorm and a small training subset, whereas training uses local-batch statistics and a regularized criterion. The measurements therefore characterize a particular local geometry rather than the entire training objective or loss landscape.
\clearpage
\section{Measured cost and interruption history}
\plot{cost}{Recorded component times for accepted work. First-call time includes compilation and its first executed step; diagnostic time also includes diagnostic compilation.}{fig:cost}
\begin{table}[H]\centering\scriptsize\begin{tabular}{lrrrrrr}\toprule
 & Train & First call & Eval. & Diagn. & Save & Attempts\\\midrule
@@COST@@
\bottomrule\end{tabular}\caption{Hours per configuration. Attempts include recorded worker startup, failed/replayed work and test workers; they are not simply the sum of the other columns.}\label{tab:cost}\end{table}
At radius 0.05, accepted steady training costs 2.91 hours for CR versus 1.39 for SAM, about 2.10 times as much. All recorded worker attempts total 14.52 hours on the single A100, including failures and test workers. Accepted training plus first calls total 10.63 hours; completed diagnostics add 1.87 hours. Timed test evaluation itself totals 50 seconds, while the four complete test workers take about 158 seconds. These measures are wall times with the GPU assigned, not hardware utilization integrals or a cloud billing statement.

An epoch-20 diagnostic out-of-memory failure in SAM led to a process-isolation repair: save the checkpoint, run diagnostics in a fresh worker, then resume training in another fresh worker. The numerical gradient code was unchanged. The original protocol revision is \texttt{769f720}; a separate repair receipt records \texttt{2714441}. SAM's peak diagnostic allocation reached about 36.3 GiB and CR about 33.1 GiB; historical process peaks span different worker-lifetime arrangements and are not a controlled method-only memory comparison.

A later automatic driver update produced a loaded-module/library mismatch during CR 0.01. The saved epoch-10 boundary was resumed after driver repair, and the final diagnostics and test evaluation completed. Calendar time from study creation to final test-worker exit was about 26.50 hours, including downtime. Training was not restarted from initialization. The driver change is an operational provenance difference; bitwise equivalence across driver versions was not demonstrated.
\clearpage
\section{Conclusions and limits of the evidence}
\textbf{Implementation result.} The chain-rule correction was implemented and numerically checked at 24 diagnostic checkpoints. Direct differentiation and the HVP construction agreed within tolerance, and the stop-gradient check matched standard SAM. The four initializations were identical and all configurations completed the prescribed schedule.

\textbf{Predictive result.} The correction did not improve validation or test accuracy in this seed-0, 50-epoch experiment. The validation-selected CR radius was 0.05, and selected CR test error was 4.42\% versus SAM's 4.25\%. Smaller CR radii did not improve the selected validation endpoint. This is a negative result for the tested accuracy-improvement hypothesis, not evidence that the implementation failed.

\textbf{Mechanistic result.} The correction changes local and averaged directions, its relative influence can grow late in training, and fixed-checkpoint behavior depends on the probe radius. These observations support the presence and radius sensitivity of the correction. They do not support the stronger claim that retaining it must improve generalization or yield flatter solutions. CR 0.025 illustrates why geometry and prediction must be reported separately: its lower measured sharpness did not produce better test error than SAM.

\textbf{Statistical scope.} One seed provides no estimate of training-seed variability. The 17-example test difference cannot establish a reliable method advantage without an appropriate uncertainty analysis; paired per-example predictions are not available in these summary artifacts. The shared-radius and selected-radius comparisons reuse the same models. No independent SAM radius search was performed, and no matched SAM runs exist at 0.025 or 0.01. Cross-radius comparisons therefore do not isolate the correction alone.

More seeds would improve uncertainty estimates, not guarantee more favorable results. More epochs would change the experiment and might alter the ordering, but these measurements provide no basis for promising that. Best intermediate validation checkpoints and diagnostic-radius sweeps must not be presented as additional independently trained models. The earlier two-epoch study and historical SAM-50 replication use different study contexts and are not pooled into this comparison.

\section{Evidence and reproducibility}
The source study is the sibling directory \texttt{hypothesis-focused50-seed0}. Configuration and provenance come from \texttt{protocol.json}, \texttt{operational-repair.json}, \texttt{data.json}, per-run initialization records and \texttt{events.jsonl}. Endpoint values come from per-run \texttt{summary.json} and \texttt{test.json}; the frozen choice is in \texttt{selection.json}. Curves use \texttt{epochs.json}; correction and geometry use the 24 saved diagnostic files and exported tables. The accompanying \texttt{tables/} folder contains the CSV/JSON measurements used here, and \texttt{figures/} contains the plotted PDFs and PNGs. The analysis script regenerates figures and this document without launching training or changing the original results.
\end{document}
'''
text=text.replace('@@FINAL@@',finaltable).replace('@@GEO@@',geotable).replace('@@COST@@',costtable)
(OUT/'sam_chain_rule_radius_50epoch_study.tex').write_text(text,encoding='utf-8')
print('Generated figures, tables and study TeX:',OUT)
