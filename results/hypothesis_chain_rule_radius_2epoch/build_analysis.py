import sys, csv, json, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent; figures=out/'figures'; figures.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[2]/'experimental_results'/'hypothesis_chain_rule_radius_2epoch'; report=root/'report'
def read(name): return list(csv.DictReader((report/(name+'.csv')).open()))
runs=read('runs'); epochs=read('epochs'); local=read('local_diagnostics'); geometry=read('geometry')
paired=read('paired_seeds'); stats=json.loads((report/'paired_statistics.json').read_text())['contrasts']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors={'sam':'#2166ac','cr':'#b35806'}
def save(name,fig):
    fig.tight_layout(); fig.savefig(figures/(name+'.pdf')); fig.savefig(figures/(name+'.png'),dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.5))
for m in colors:
    a=sorted([r for r in runs if r['phase']=='pilot' and r['method']==m],key=lambda x:float(x['rho']))
    ax.plot([float(r['rho']) for r in a],[float(r['validation_error_pct']) for r in a],'-o',color=colors[m],label=m.upper())
ax.set(xlabel='Training radius',ylabel='Validation error (%)',xticks=[.01,.05,.1]);ax.legend();save('pilot',fig)
fig,axes=plt.subplots(1,2,figsize=(7,3.5),sharey=True)
for ax,setting in zip(axes,['shared','selected']):
    for r in paired:
        ax.plot([0,1],[float(r['sam_'+setting]),float(r['cr_'+setting])],'-o',label='Seed '+r['seed'])
    ax.set(xticks=[0,1],xticklabels=['SAM','Corrected SAM'],title=setting.capitalize()+' radius',ylabel='Test error (%)')
axes[0].legend();save('paired_seeds',fig)
fig,ax=plt.subplots(figsize=(7,3.2))
for i,k in enumerate(['delta_shared','delta_selected','gap_reduction']):
    s=stats[k]; ax.errorbar(s['mean'],i,xerr=[[s['mean']-s['ci95_low']],[s['ci95_high']-s['mean']]],fmt='o',capsize=5,color='#2166ac')
ax.invert_yaxis();ax.axvline(0,color='gray',ls='--');ax.set(yticks=[0,1,2],yticklabels=['Shared gap','Selected gap','Recovery contrast'],xlabel='Percentage points; paired 95% t interval');save('contrasts',fig)
fig,axes=plt.subplots(2,2,figsize=(7,5.5))
for ax,key in zip(axes.flat,['train_eval_loss','validation_loss','validation_error_pct','clipping_fraction']):
    for m in colors:
        for rho,style in [('0.01','-'),('0.05','--')]:
            a=[r for r in epochs if r['phase']=='confirm' and r['method']==m and r['rho']==rho]
            for seed in ['1','2','3']:
                b=sorted([r for r in a if r['seed']==seed],key=lambda r:int(r['epoch']))
                ax.plot([1,2],[float(r[key]) for r in b],style,color=colors[m],alpha=.2)
            ax.plot([1,2],[np.mean([float(r[key]) for r in a if r['epoch']==str(e)]) for e in [1,2]],style+'o',color=colors[m],label=m.upper()+', '+rho)
    ax.set(xlabel='Epoch',ylabel=key.replace('_',' '),xticks=[1,2])
axes[0,0].legend(fontsize=8);save('learning',fig)
fig,axes=plt.subplots(1,3,figsize=(7,3.2))
for ax,key in zip(axes,['correction_ratio','gradient_cosine','taylor_residual']):
    radii=sorted(set(float(r['rho']) for r in local))
    for m in colors:
        a=[r for r in local if r['method']==m and r['epoch']=='2']
        ax.plot(radii,[np.mean([float(r[key]) for r in a if float(r['rho'])==v]) for v in radii],'-o',color=colors[m],label=m.upper(),markersize=3)
    ax.set(xscale='log',xlabel='Diagnostic radius',ylabel=key.replace('_',' '))
axes[0].set_yscale('log');axes[0].legend(fontsize=8);save('radius',fig)
fig,axes=plt.subplots(1,2,figsize=(7,3.6))
for ax,key in zip(axes,['sharpness_lower_bound','largest_algebraic']):
    for m,shift in [('sam',-.002),('cr',.002)]:
        for rho in [.01,.05]:
            a=[r for r in geometry if r['method']==m and r['phase']=='confirm' and float(r['rho'])==rho and r['epoch']=='2']
            v=[float(r[key]) for r in a]
            ax.scatter([rho+shift]*3,v,color=colors[m],alpha=.55,s=25)
            ax.scatter(rho+shift,np.mean(v),marker='_',s=230,color=colors[m],label=m.upper() if rho==.01 else None)
    ax.set(xlabel='Training radius (offset for clarity)',xticks=[.01,.05],ylabel=key.replace('_',' '))
axes[0].legend();save('geometry',fig)
fig,ax=plt.subplots(figsize=(7,3.5)); bottom=np.zeros(2)
for name,label in [('training','Training after first call'),('compilation','First call incl. compilation'),('diagnostic','Diagnostics'),('evaluation','Train/validation evaluation'),('checkpoint','Checkpointing'),('test_evaluation','Test evaluation')]:
    v=np.array([np.mean([float(r.get('costs_'+name+'_seconds') or 0) for r in runs if r['method']==m])/60 for m in ['sam','cr']])
    ax.bar(['SAM','Corrected SAM'],v,bottom=bottom,label=label);bottom+=v
ax.set(ylabel='Mean recorded minutes per run');ax.legend(fontsize=8,bbox_to_anchor=(1.02,1),loc='upper left');save('cost',fig)
for name in ['learning_curves','radius_diagnostics','sharpness','training_cost','radius_grid','paired_comparison']:
    shutil.copy2(report/(name+'.pdf'),figures/('original_'+name+'.pdf'))

tex=r'''\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,xcolor,hyperref}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
\setlength{\emergencystretch}{2em}
\newcommand{\fig}[3]{\begin{figure}[ht]\centering\includegraphics[width=\linewidth,height=0.43\textheight,keepaspectratio]{figures/#1.pdf}\caption{#2}\label{fig:#3}\end{figure}}
\newcommand{\smallfig}[3]{\begin{figure}[ht]\centering\includegraphics[width=\linewidth,height=0.30\textheight,keepaspectratio]{figures/#1.pdf}\caption{#2}\label{fig:#3}\end{figure}}
\title{SAM and Chain-Rule-Corrected SAM\\\large What the completed experiment tells us}
\author{Analysis of the completed two-epoch study}\date{December 2, 2026}
\begin{document}\maketitle
\section{The answer in plain language}\label{sec:answer}
\textbf{This experiment does not establish the proposed hypothesis. It does not rule it out either.} Smaller radii helped both methods on average, but the confirmation runs did not reproduce a consistent corrected-SAM disadvantage at the shared radius. Therefore, we cannot claim that radius tuning recovered such a disadvantage.

The pilot initially looked promising: corrected SAM was worse at $\rho=0.05$, and the gap became much smaller at $\rho=0.01$. However, three fresh confirmation seeds changed the picture. Corrected SAM had lower mean test error at both radii, and the uncertainty intervals were wide. The original pilot observation must not be presented as the final conclusion.

\textbf{What we did learn:} radius matters in this short training regime; the correction becomes larger as diagnostic radius increases; the implementation passed its numerical checks; and corrected SAM costs approximately twice as much per steady training step. These are useful findings even without a positive hypothesis result.
\section{What was actually run}\label{sec:design}
There were \textbf{18 completed research runs}: six pilot runs (two methods, three radii, seed 0) and twelve confirmation runs (two methods, two radii, three fresh seeds). Every run trained for two epochs. Thus the study contains 36 run-epochs and 6,300 optimizer updates, not 36 epochs of training of one model.

All runs used the authors' WRN-28-10 on CIFAR-10, a fixed 45,000/5,000 training/validation split, global batch 256, and eight logical batches of 32. Each epoch contained 175 updates, dropping the incomplete final batch. Both methods used the same seed-dependent initialization and augmentation, momentum 0.9, weight decay 0.0005, clipping at norm 5, and initial learning rate 0.1 with cosine decay over \emph{two epochs}. The 10,000 test examples were evaluated only in confirmation, after validation-based radius selection was frozen.

The six pilot choices were $\rho\in\{0.01,0.05,0.1\}$ for each method. Both selected $0.01$. Confirmation compared this selected radius against the reference $0.05$, using seeds 1, 2 and 3. This is an equal-search-budget comparison, even though the selected radii happened to coincide.
\clearpage
\section{The hypothesis and the pilot observation}\label{sec:pilot}
The hypothesis is that a radius unsuitable for corrected SAM may explain some of its disadvantage at a shared radius. We keep the perturbation procedure identical and change only the outer derivative:
\begin{align}
g&=\nabla L(w),\quad u=g/\lVert g\rVert_2,\quad z=w+\rho u,\label{eq:perturbation}\\
d_{\mathrm{SAM}}&=\nabla L(z)=g_{\mathrm{adv}},\label{eq:sam}\\
d_{\mathrm{CR}}&=g_{\mathrm{adv}}+\frac{\rho}{\lVert g\rVert_2}H(w)(I-uu^\top)g_{\mathrm{adv}}.\label{eq:cr}
\end{align}
These expressions apply to each logical batch, with the same regularized loss and fixed stochastic realization; directions are then averaged and clipped. At a zero base gradient the implementation uses zero perturbation and correction.
\begin{table}[ht]\centering
\caption{Final pilot validation error (\%). Lower is better. One seed only.}\label{tab:pilot}
\begin{tabular}{rrrr}\toprule Radius & SAM & Corrected SAM & CR minus SAM\\\midrule
0.01&30.58&31.02&0.44\\0.05&32.36&37.02&4.66\\0.10&37.20&40.96&3.76\\\bottomrule\end{tabular}\end{table}
\fig{pilot}{Pilot validation errors at the three training radii. Points are separate training runs, not a sweep applied to one model.}{pilot}
The shared-radius pilot gap of 4.66 percentage points shrank to 0.44 after selection: an apparent recovery of 4.22 points. But the same seed was used to choose the radii, so this is a selection-stage observation, not an independent test of the hypothesis. Both choices lie at the \textbf{lower boundary} of the grid: $0.01$ is the best tested radius, not an established optimum.
\clearpage
\section{What the independent confirmation runs found}\label{sec:confirmation}
Table~\ref{tab:confirm} uses test error, not pilot validation error. Standard deviations describe variation across the three training seeds; they are not confidence intervals.
\begin{table}[ht]\centering\caption{Confirmation test error: mean $\pm$ sample standard deviation (\%).}\label{tab:confirm}
\begin{tabular}{lrr}\toprule Setting & SAM & Corrected SAM\\\midrule
Shared $\rho=0.05$ & $36.08\pm3.40$ & $33.79\pm3.91$\\
Selected $\rho=0.01$ & $32.21\pm1.32$ & $31.22\pm1.50$\\\bottomrule\end{tabular}\end{table}
\begin{table}[ht]\centering\caption{Every confirmation seed, shown as test error (\%).}\label{tab:seeds}
\begin{tabular}{rrrrr}\toprule Seed & SAM .05 & CR .05 & SAM .01 & CR .01\\\midrule
1&36.17&38.30&33.63&32.13\\2&32.64&31.48&31.03&32.05\\3&39.44&31.59&31.96&29.49\\\bottomrule\end{tabular}\end{table}
\fig{paired_seeds}{Lines connect methods using the same seed. A downward line means lower test error for corrected SAM. Pairing matters: compare within each line before averaging.}{seeds}
At the shared radius, corrected SAM is worse for seed 1 but better for seeds 2 and 3. At the selected radius it is better for seeds 1 and 3 but worse for seed 2. There is no uniform winner across seeds. Seed 3 has a particularly large shared-radius gap ($-7.85$ points), illustrating why one pilot seed was insufficient.

Selecting $0.01$ reduces mean error by 3.88 points for SAM and 2.57 points for corrected SAM. This is evidence of \emph{observed radius sensitivity in this sample}; it is not evidence that correction-specific recovery has been established.
\clearpage
\section{The formal hypothesis comparison}\label{sec:contrasts}
For each seed $s$, define gaps in test-error percentage points:
\begin{align}
\Delta_{\mathrm{shared},s}&=E_{\mathrm{CR},s}(0.05)-E_{\mathrm{SAM},s}(0.05),\label{eq:shared}\\
\Delta_{\mathrm{selected},s}&=E_{\mathrm{CR},s}(\rho^*_{\mathrm{CR}})-E_{\mathrm{SAM},s}(\rho^*_{\mathrm{SAM}}),\label{eq:selected}\\
R_s&=\Delta_{\mathrm{shared},s}-\Delta_{\mathrm{selected},s}.\label{eq:recovery}
\end{align}
Positive gaps mean corrected SAM is worse. Positive $R_s$ means selection shifts the comparison in corrected SAM's favor. A recovery interpretation also requires a meaningful shared-radius disadvantage to recover from.
\begin{table}[ht]\centering\caption{Paired contrasts across three seeds. Intervals use a Student-$t$ distribution with two degrees of freedom.}\label{tab:contrasts}
\begin{tabular}{lrr}\toprule Contrast & Mean & 95\% interval\\\midrule
Shared gap & $-2.29$ & $[-14.93,10.34]$\\
Selected gap & $-0.98$ & $[-5.46,3.49]$\\
Recovery $R$ & $-1.31$ & $[-12.66,10.04]$\\\bottomrule\end{tabular}\end{table}
\fig{contrasts}{All three paired intervals cross zero. For the first two rows, negative favors corrected SAM. For recovery, positive would favor the proposed recovery effect.}{contrasts}
The three recovery values are $3.63$, $-2.18$ and $-5.38$. Their average is negative: radius selection helped SAM more on average. This is not the predicted positive recovery pattern. Nevertheless, the interval is too wide to rule out either a practically important positive or negative effect.

\textbf{Conclusion: inconclusive for the central hypothesis.} Do not claim superiority, equivalence, statistically established recovery, or proof that radius tuning cannot help. These intervals quantify seed variation conditional on this fixed split, grid and training schedule; they do not include uncertainty from repeating the pilot selection or changing the dataset split. With only three seeds, interval precision and distributional assumptions are weak.
\clearpage
\section{Learning curves: an early-training experiment}\label{sec:learning}
\fig{learning}{Confirmation learning curves. Thin lines are individual seeds; thick lines are three-seed means. Blue is SAM and orange is corrected SAM; solid denotes radius .01 and dashed .05.}{learning}
The top panels show evaluation-mode training and validation cross-entropy; the bottom-left shows validation error. These losses should not be confused with the regularized, augmented training criterion used for the update. Lower values indicate better fitting or validation performance, respectively.

Only two epoch-end measurements exist for each run. The curves show early learning, not a reliable convergence trajectory. The endpoint test accuracies are around 64--69\% on average across settings, so comparisons with well-trained CIFAR-10 results would be misleading. The short cosine schedule itself is part of the treatment: these are not merely the first two epochs of a 50-epoch schedule.

The clipping panel reports the fraction of global updates whose averaged direction exceeded norm 5. Across all recorded epochs, this fraction ranges from 0 to 9.14\%. Thus clipping is not active on every update, unlike the earliest smoke batches. It can still affect comparisons, and the geometric analysis should distinguish raw directions from clipped or momentum-transformed updates.

\textbf{How to read this figure:} compare methods at the same radius first, then examine the radius effect within each method. The spread of thin lines shows seed sensitivity. Two points connected by a line do not demonstrate stable convergence or reveal when the methods might cross later in training.
\clearpage
\section{Does the correction behave as intended?}\label{sec:mechanism}
There are 36 diagnostic checkpoints (epochs 1 and 2 of 18 runs). The maximum relative L2 discrepancy between the assembled corrected gradient and direct differentiation is $6.32\times10^{-6}$, below the fixed $10^{-3}$ threshold. The explicit stop-gradient check for standard SAM reports zero discrepancy throughout. These checks support numerical correctness at the measured checkpoints; they do not prove the research hypothesis.
\fig{radius}{Final-checkpoint radius diagnostics, pooled descriptively over runs and local batches within each method. This changes the probe radius at fixed checkpoints, not the training radius of those checkpoints.}{radius}
The left panel measures $\lVert g_2\rVert/\lVert g_{\mathrm{adv}}\rVert$. Across all final checkpoints and logical batches, its mean is approximately 0.00184 at diagnostic radius .01, 0.0371 at .05, and 0.119 at .1. The correction therefore grows from about 0.18\% to 3.71\% to 11.9\% of the adversarial-gradient norm.

The middle panel measures directional cosine between $g_{\mathrm{adv}}$ and $g_{\mathrm{adv}}+g_2$. The corresponding pooled means are 0.999998, 0.999344 and 0.995195: directions become less aligned as radius increases, but remain strongly aligned on average. Tiny reported cosines above one at very small radii are floating-point rounding, not a geometric effect.

The right panel is the relative residual of the first-order loss prediction $\rho\lVert g\rVert$. Its mean is about 0.0140, 0.0633 and 0.1119 at radii .01, .05 and .1. Larger radii make the local linear approximation less accurate in these measurements. The smallest-radius residual is not perfectly monotonic, partly because a small denominator and finite precision matter.

\textbf{Interpretation:} these patterns are consistent with the proposed radius--correction interaction. They do not establish that this interaction caused the observed test-error differences. Local batches and checkpoints are correlated measurements, not thousands of independent experiment repetitions.
\clearpage
\section{Sharpness and curvature: what they do and do not explain}\label{sec:geometry}
\fig{geometry}{Final confirmation-checkpoint geometry. Dots are seeds; horizontal markers are their means. Sharpness always uses probe radius .05, regardless of the training radius. Curvature is the largest algebraic Ritz value from ten Lanczos steps.}{geometry}
\begin{table}[ht]\centering\caption{Mean final geometry across the three confirmation seeds.}\label{tab:geometry}
\begin{tabular}{lrrr}\toprule Method & Training radius & Sharpness estimate & Largest Ritz value\\\midrule
SAM&.01&.679&458.9\\CR&.01&.657&431.6\\SAM&.05&.250&183.8\\CR&.05&.250&178.8\\\bottomrule\end{tabular}\end{table}
Sharpness is measured on the same fixed 256-example subset, in evaluation mode with frozen mean BatchNorm state. Two restarts of ten projected ascent steps give a \emph{lower bound} on the maximum loss increase within radius .05. The zero perturbation is included, so the estimate is nonnegative. It is not the true worst-case loss or a full-dataset sharpness measurement.

Training at radius .05 gives lower measured sharpness and curvature than .01 for both methods, yet .01 gives better mean test error. Therefore, \textbf{the lower-sharpness setting is not the better-performing setting here}. We cannot use these plots to claim that flatter measured minima caused better generalization. Early optimization, model fit and the measurement definition all matter.

The Hessian numbers are approximate Ritz values, not exact eigenvalues or certified convergence results. Mean final Lanczos residuals range from about 11.3 to 50.5 across the four groups, so fine numerical rankings need caution. Slightly negative smallest Ritz values occur as well; these checkpoints should not be described as proven local minima. Similar group means for the two methods are descriptive, not evidence of equivalence.
\clearpage
\section{How much computation did this study use?}\label{sec:cost}
The successful repaired study ran on one A100 40 GB GPU. Its supervisor recorded 16,324.97 seconds of completed worker attempts: \textbf{4.53 hours}. Elapsed time from study creation to the last completed run was about \textbf{4.55 hours}, including gaps and reporting. This is the successful study only, not total billed allocation time.
\begin{table}[ht]\centering\caption{Recorded component costs, summed over the 18 successful runs.}\label{tab:cost}
\begin{tabular}{lr}\toprule Component & Hours\\\midrule
Training after each first call & 1.788\\First call, including compilation and execution & .305\\
Diagnostics & 2.058\\Training/validation evaluation & .133\\Checkpoint writes & .047\\Test evaluation & .010\\\bottomrule\end{tabular}\end{table}
\smallfig{cost}{Mean component time per run, grouped by method. The first-call category includes execution as well as compilation. Small setup, data preparation and reporting overheads are not fully represented in these bars.}{cost}
Mean post-first-call step time was 0.686 seconds for SAM and 1.365 seconds for corrected SAM: a ratio of approximately \textbf{1.99}. Mean worker runtime was 12.40 versus 16.96 minutes, a ratio of 1.37, because diagnostics consume similar time for both methods. Diagnostics accounted for roughly 45\% of worker-attempt time and actually exceeded steady training time in this short study.

Sampled peak GPU allocations reached about 33,896 MiB for SAM and 37,150 MiB for corrected SAM. These are one-second sampled process allocations, including allocator retention, not exact live-tensor peaks. The successful run still used substantial GPU memory. An earlier diagnostic OOM was repaired by sequential accumulation and kernel reuse; no failed runs are mixed into these statistics.

The earlier smoke checks, failed predecessor, repair verification and idle machine time are additional costs not included in the table. The local completed-study artifact alone cannot establish the full account charge. The original 40--46 hour forecast was based on a few cold smoke steps and was much too pessimistic; measured full-run timings should replace it.
\clearpage
\section{Would more training or more runs improve the result?}\label{sec:future}
\textbf{More epochs and more seeds answer different questions.} More epochs give each model time to learn and let us test whether the comparison persists beyond early optimization. They may improve absolute accuracy, but neither improved accuracy nor support for our hypothesis is guaranteed. A longer cosine schedule defines a new protocol and requires a new pilot and confirmation study; extending only favorable runs would not be fair.

More independent paired seeds would improve precision if variability remains comparable. They would not force the mean effect to become positive. Moving from three to twelve seeds would approximately halve the standard-error component under a stable variance assumption; the confidence multiplier also changes. This is a planning intuition, not a powered sample-size calculation. The present variance estimate itself is based on just three seeds.

Both methods selected the lowest tested radius. A future validation grid should therefore examine smaller radii with equal budgets for both methods, and optionally include SGD ($\rho=0$) as a separately specified baseline. We cannot conclude that .01 is globally optimal or that corrected SAM prefers a uniquely smaller radius than SAM: both selected the same value.

The highest-priority follow-up is a \textbf{longer, prespecified training horizon}, followed by more paired confirmation seeds. Repeating the pilot over multiple seeds would assess how stable radius selection is. Keep the test set out of that selection. Because the present test results are now known, a follow-up designed from them should be disclosed as a follow-up, not retroactively described as an untouched confirmatory test.

For rough planning only, holding the measured step speeds fixed, the same 18-run design with ten epochs would need approximately 9.0 hours of steady training. With diagnostics scheduled only at the first and final epochs, compilation, evaluation and reporting could put it around 12--15 hours. This changes diagnostic frequency and must be specified explicitly; the current every-two-epoch setting would cost more. Fifty epochs would require about 44.9 hours of steady training alone, leaving insufficient safety margin under a 50-hour limit once other costs are included. These are extrapolations, not promised runtimes, and no follow-up has been launched.

\section{Suggested wording for the paper}\label{sec:paper}
\begin{quote}
We conducted an equal-budget radius-calibration study comparing standard SAM with the full chain-rule derivative of the same normalized-gradient perturbation on CIFAR-10 using WRN-28-10. Six pilot runs selected a radius of 0.01 for both methods, followed by twelve confirmation runs across three fresh paired seeds at the selected and reference (0.05) radii. All models were trained for two epochs. Mean test error decreased with radius selection for both methods. However, the confirmation runs did not reproduce a consistent corrected-SAM disadvantage at the reference radius, and the paired recovery contrast was $-1.31$ percentage points (95\% interval $[-12.66,10.04]$). Thus, the study demonstrates radius sensitivity and validates the implemented correction at the measured checkpoints, but does not establish the proposed recovery mechanism. Longer-horizon experiments and additional independent seeds are needed to assess its generality.
\end{quote}
\clearpage
\section{Evidence boundaries and how to audit this report}\label{sec:audit}
\textbf{Supported descriptions.} Eighteen runs completed under one fixed protocol. Both methods selected the smallest tested radius. Mean test error improved for both after selection. Correction magnitude increased with diagnostic radius. The measured corrected step was more expensive, and derivative checks passed at all 36 measured checkpoints.

\textbf{Unsupported descriptions.} Do not write that corrected SAM is significantly better, that radius tuning proves the hypothesis, that the methods are equivalent, that .01 is the true optimum, or that lower sharpness explains better test error. A lack of statistically resolved evidence is not proof of no effect.

The sample size for confirmatory inference is \textbf{three paired seeds}, not twelve independent method comparisons and not 18 independent confirmations. The pilot and confirmation have different purposes. All models share a data split, and no experiment here tests another architecture, dataset, optimizer or training horizon. The study has no SGD comparison and no equal-wall-clock performance comparison.

\subsection{Data and reproducibility record}\label{sec:sources}
This report was computed from the local directory
\begin{quote}\small\texttt{experimental_results/hypothesis_chain_rule_radius_2epoch}\end{quote}
The saved protocol records source revision \texttt{efc18bc03f8770ed801c2cda48182c0a25225f42}. All 284 downloaded files were previously verified against server SHA-256 hashes. The analysis uses the following files:
\begin{itemize}
\item \texttt{protocol.json}, \texttt{selection.json}, and \texttt{events.jsonl}: design, frozen choices and runtime accounting.
\item \texttt{report/runs.csv}, \texttt{epochs.csv}, \texttt{paired\_seeds.csv} and \texttt{paired\_statistics.json}: endpoints, learning curves, pairing and uncertainty.
\item Diagnostic tables: \path{report/local_diagnostics.csv}, \path{aggregate_diagnostics.csv}, \path{geometry.csv} and \path{hessian_ritz_values.csv}. These contain correction, alignment, sharpness and curvature measurements.
\item Run-level initialization, environment, checkpoint, status and diagnostic files: provenance and restart evidence.
\end{itemize}
The figures in the main text are redrawn from these measurements for readability. No results are simulated or filled in. The original automatically generated figures are included in the appendix for comparison. Pooled diagnostic curves are descriptive averages, not independent-seed uncertainty estimates. Numerical rounding in tables is for presentation only.

\textbf{What to take away.} We have a working, checked experiment and a clear next research question. We have not yet shown that radius mismatch explains a generalization penalty from the chain-rule correction. The honest outcome is an informative but short and statistically inconclusive study, not a failed project and not a confirmed hypothesis.
\clearpage\appendix
\section{Original exported figures}\label{sec:original}
These are the untouched plots exported by the experiment runner. Their many individual-run traces make them useful for auditing rather than the main explanation. Consult the clearer grouped plots above for interpretation. Lines with only two epoch points should not be read as dense training histories.
\smallfig{original_radius_grid}{Original pilot radius grid; see Section~\ref{sec:pilot}.}{original-grid}
\smallfig{original_paired_comparison}{Original paired contrasts and 95\% intervals; see Section~\ref{sec:contrasts}.}{original-paired}
\clearpage
\smallfig{original_learning_curves}{Original learning curves for all runs, including pilot and confirmation. These should not be pooled for confirmatory inference.}{original-learning}
\smallfig{original_radius_diagnostics}{Original per-run final-checkpoint diagnostic radius sweeps. The left panel is absolute correction norm, whereas the main-text plot uses relative correction magnitude.}{original-radius}
\clearpage
\smallfig{original_sharpness}{Original sharpness estimates at both diagnostic checkpoints for every run.}{original-sharpness}
\smallfig{original_training_cost}{Original training-cost chart: these bars include only post-first-call training time, not total experiment time.}{original-cost}
\end{document}
'''
(out/'sam_results_analysis.tex').write_text(tex,encoding='utf-8')
print('Report source and figures written:',out)
