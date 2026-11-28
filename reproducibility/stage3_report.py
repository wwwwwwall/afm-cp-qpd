"""Write numerical report and English manuscript from verified run values."""
from pathlib import Path
import json
import shutil

ROOT=Path(__file__).resolve().parent


def write_reports(s):
    metrics=s['blind_ablation'];final=metrics['calibrated_refined'];root=s['root_audit'];opt=s['finite_optics'];held=s['changed_wedge_heldout']
    rows='\n'.join(f"| {name} | {v['FN_RMSE_N']*1e9:.6f} | {v['FT_RMSE_N']*1e9:.6f} | {v['mu_range'][0]:.6f}–{v['mu_range'][1]:.6f} | {v['all_successful']} |" for name,v in metrics.items())
    rrows='\n'.join(f"| {kind} | {root[kind]['root_third_derivative']:.6e} | {root[kind]['global_max_abs_proxy']:.6e} | {root[kind]['laser_region_max_abs_proxy']:.6e} |" for kind in ['exponential','smooth'])
    text=rf'''# 第三阶段：模型精化、有限口径闭合与论文稿

本文件由本次实际运行自动生成。全部结果属于数值研究；没有真实 AFM/SThM 实验。原第二阶段的 −HP 数据和代码已归档至 `archive/stage2_before_stage3/`。当前第一、二、三阶段均采用同一份代码，第二阶段图 05–08 已按右手系 +HP 重跑，不能继续引用旧数据当作当前模型结果。

## 1. 完成范围与目标审计

已实现偏心反曲率、面内侧弯、弯曲几何下横向力矩投影、实际嵌入几何法向、可拆分小载荷柔度校准、根部高阶光滑化及全域/工作区残差、有限口径与象限间隙电流积分和导数、小光斑灵敏度包络、独立非线性板盲测、改变斜面条件的额外留出集、英文数值论文稿及实测 CSV 接口。

明确验收目标：FT RMSE<1 nN：**{s['targets']['FT_RMSE_below_1nN']}**；μ∈0.25±0.01：**{s['targets']['mu_within_001']}**。目标是在下列固定几何和载荷范围中验证，不能解释为任意 AFM 工况的保证。

## 2. 关键物理修正与校准的边界

只加入 b_vv≈−νc 所对应的偏心转角，无法解释全部横向偏差。弯曲后的横向端力 FT 对局部纵轴还产生额外扭矩。令中心线 r=(r_x,0,r_z)、切向=(cosθ,0,−sinθ)、针尖右手系固定偶矩 T0=HFT，投影给出

\[
T_\parallel(s)=F_T\{{[H+r_z(s)-r_z(1)]\cos\theta(s)
-[r_x(1)-r_x(s)]\sin\theta(s)\}}.
\]

忽略第二项会过校正，不能仅用 H+挠度差作为扭矩力臂。新模型的扭转率以该投影替换恒定 HF_T，再积分得到扭转角；这项含载荷乘积的修正不是从盲测信号拟合出来。

新嵌入采用 CP 梁柱曲率的有限转角中心线，叠加 yφ(s)+a(s)y²/2，a(s)=−νf_b(s)c(s)，以及侧弯位移 v(s)=FT L²/[E I_edge]·s²(3−s)/6 和 u_side=−yv'(s)。几何法向由实际位置映射的两个切向量叉乘归一化，光束求交及其载荷灵敏度使用同一个映射。

反曲率项必须同时产生 b_uv 的 a'(s)y 和 b_uu 的 a''(s)y²/2；只改 b_vv 而冻结其余分量会新增一阶 Codazzi 残差。显式位置嵌入自动保留这些几何导数，但它仍不是完整平衡壳解。

**柔度校准协议：** 在 12×4 网格、零预载、线性板上只求四个 0.1 nN 的基响应（FN、FL、FT、质心轴向预载各一组），转换成 p、qQ、qM、t∞ 参数响应。在线模型只加“线性板位移响应−解析精化嵌入的零载一阶响应”的二维残差。修正场和元数据保存在 `linear_compliance_thin.npz`、`linear_compliance_standard.npz`。w 修正通过 s² 因子存储，确保样条不能放松根部夹持。

这一步引入外部小载荷柔度信息，因此最终方法应称为**经线性柔度校准的 CP 混合降阶模型**，不能说全部收益均来自闭式 CP 理论。校准与非线性盲测采用不同网格（12×4 对 24×8）、不同载荷幅值、不同预载；反演不读取盲测位移系数或真实载荷，也未拟合任意“摩擦修正因子”。两者仍属于同一 FvK 本构家族，不能宣称它等同于跨材料或真实实验验证。

## 3. 五组消融与独立盲测

盲测沿用 N=40、60、80、100 nN，θ_w=15°、μ=0.25、扫描±1，h=0.3 μm，Pth=0.1 μN；板数据已统一 +HP。噪声标准差为归一化信号 10⁻⁵，种子 20261112。

| 方法 | FN RMSE/nN | FT RMSE/nN | 反演 μ 范围 | 全部成功且未触边 |
|---|---:|---:|---:|---|
{rows}

`geometric_only` 使用实际几何法向，但关闭反曲率、侧弯和几何力矩耦合；`anticlastic_side` 增加反曲率、侧弯及光滑根部层，但不加几何力矩耦合；`mechanical_refined` 不用数值校准；`calibrated_refined` 才使用单独的零载柔度残差。图 09 展示每个消融的真实横向信号偏差，而非只展示最优结果。

第二套留出集改变为 θ_w=10°/20°、μ=0.2/0.3、N=50/90 nN，共 4 组；这些载荷没有参与校准，噪声另用种子 20261113。FN RMSE={held['FN_RMSE_N']*1e9:.6f} nN，FT RMSE={held['FT_RMSE_N']*1e9:.6f} nN，最大 |μ_hat−μ_true|={held['max_mu_error']:.6f}，全部成功={held['all_successful']}。原始解、噪声、载荷及逐步平衡日志保存在 `heldout_*.npz` 和 CSV。

## 4. 根部光滑化没有被误称为平衡残差消失

旧指数层 f=1−e^(−Λs) 的三阶导数为 +Λ³e^(−Λs)，根部符号是正号；目标说明中的负号不影响其峰值过大的诊断。

新层 f=(1−e^(−a s))⁴，a=(25/12)Λ，满足 f(0)=f'(0)=f''(0)=f‴(0)=0，且 ∫₀∞[1−f(s)]ds=1/Λ，与旧层的远场扭转角亏损相同。它把高阶变化移到非零 s，并不会自动降低全域残差。当前参考载荷、y=0.08，按同一根部平衡代理实测：

| 过渡 | 根部 f‴(0) | 全域 max|r_root| | 工作区 x∈[0.1,0.45] max|r_root| |
|---|---:|---:|---:|
{rrows}

两层在名义工作点的几何法向角差为 {root['laser_normal_difference_rad']:.9e} rad。根部圣维南分区端点 s=2/Λ={root['smooth']['boundary_partition_end_s']:.6f}。图 10 如实展示全域峰值是否增加及工作区残差如何衰减；这不是严格证明根部不会影响远场的误差界。

新模型有显式位置嵌入，其度量与几何曲率按定义相容，不再把两条不相容路径拼成唯一曲面；但相容性不代表力学平衡。继承 CP 分支的 Gauss、连接曲率和 uv/vu 路径差继续保存在第二阶段 CSV；新光滑层的全域平衡代理单独给出，未用“几何残差为零”掩盖其近似。

## 5. 真实有限口径与象限死区

对每个探测器轴，计算右区积分 P+=∫[gap/2,a]ρ(u−s)du、左区 P−=∫[−a,−gap/2]ρ(u−s)du；四象限电流为两个轴区间积分的外积。归一化信号为 V/G=(P+−P−)/(P++P−)，总捕获功率为两个轴 P++P− 的乘积。对区间边界高斯密度求导，再对上述比值求导，完整接入反射和固定束全导数。

gap=0 时得到目标文件中的截断 erf 比值；a→∞、gap→0 时退化为第一阶段 erf 读出。有限口径、间隙、增益和绕光轴角均显式配置，检测功率过低时拒绝归一化；饱和即使功率仍非零，也会使反演灵敏度严重恶化。测试用独立自适应数值积分验证四象限电流及其导数。

小光斑示例：h=1 μm、w=0.5 mm、D=30 mm、a=1.5 mm、gap=30 μm、β=3°。3 组独立板含噪数据（FN=50/100/150 nN，FT=0.25 FN）的实际有限口径反演结果：FN RMSE={opt['FN_RMSE_N']*1e9:.6f} nN、FT RMSE={opt['FT_RMSE_N']*1e9:.6f} nN，全部成功={opt['all_successful']}，全部未饱和={opt['all_unsaturated']}。图 11 同时展示电流、功率损失和最小灵敏度奇异值，扫描延伸至 FN=1200 nN，显式覆盖饱和与灵敏度崩塌。超薄梁大挠度可使光斑离开探测器，这种情形必须报告不可观，不能靠除以微小总电流声称真实闭环。

## 6. 论文与实验接口

`manuscript/main.tex` 为英文数值论文稿，结构为 Introduction、Formulation、Independent 2D plate benchmark and physical regimes、Constrained blind inversion、Discussion and limitations。引用第一阶段图 01–04、统一右手系后重跑的图 05–08，以及新消融图 09–11。旧约定的数值不混入当前正文。作者信息待用户补充，稿件未提交。

`analyze_experiment.py` 读取实测 CSV 与显式仪器 JSON，要求给出几何/针尖高度/安装角、光路和 QPD 电压归一化校准。不会仅凭零载法向灵敏度猜出横向增益、光斑、探测器口径或电子混合。用户未提供硬件数据，因此只验证接口，未生成伪造的实验结果。

## 7. 复现

```bash
.venv/bin/python -m pytest -q
.venv/bin/python run_demo.py
.venv/bin/python verify_stage3.py
```

所有阶段使用相同右手系，新模型校准和原始独立解保存为 NPZ，结果保存 CSV/JSON，图保存 PNG/SVG。完整运行含所有非线性板求解，会比原第一阶段耗时更长。验证不把文件名或通过状态当成物理证据，会重读独立板系数、重新计算平衡和光学信号，逐项重算 RMSE 与目标门槛。
'''
    (ROOT/'docs/07_第三阶段独立验证与论文结果.md').write_text(text)
    write_manuscript(s)


def write_manuscript(s):
    f=s['blind_ablation']['calibrated_refined'];u=s['blind_ablation']['CP_baseline'];held=s['changed_wedge_heldout'];o=s['finite_optics'];r=s['root_audit']
    values=dict(fn=f['FN_RMSE_N']*1e9,ft=f['FT_RMSE_N']*1e9,bft=u['FT_RMSE_N']*1e9,
                mlo=f['mu_range'][0],mhi=f['mu_range'][1],hft=held['FT_RMSE_N']*1e9,
                ofn=o['FN_RMSE_N']*1e9,oft=o['FT_RMSE_N']*1e9,
                rg=r['smooth']['global_max_abs_proxy'],rw=r['smooth']['laser_region_max_abs_proxy'])
    tex=r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref,caption}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}
\graphicspath{{images/}}
\title{Geometry-aware optical force reconstruction for clamped AFM cantilevers:\\anticlastic warping, fixed-beam drift, and independent plate validation}
\author{Numerical manuscript draft --- author information to be supplied}
\date{12 November 2026}
\begin{document}\maketitle
\begin{abstract}
Optical force reconstruction in thin, tilted AFM cantilevers couples beam mechanics, transverse warping, and the motion of a spatially fixed laser spot. We develop a curvature-potential (CP) centerline reduction augmented by anticlastic deformation, in-plane bending, and the projection of the lateral end-force moment onto the deformed tangent. A geometric surface normal, implicit beam intersection, and finite-aperture quadrant-current integrals provide a consistent optical forward map. An optional correction uses zero-preload linear plate compliance only. Independent nonlinear F\"oppl--von K\'arm\'an plate solves on a finer mesh supply all blind observations. In eight wedge-scan cases the calibrated reduction gives normal- and lateral-force root-mean-square errors of @@fn@@ and @@ft@@ nN, with reconstructed friction coefficients between @@mlo@@ and @@mhi@@ for a true value of 0.25. Additional wedge conditions and finite-gap small-spot cases test transfer within the stated model family. Root-layer equilibrium defects, calibration dependence, saturation and the absence of hardware validation are reported explicitly.
\end{abstract}

\section{Introduction}
Multiaxis AFM and scanning thermal microscopy infer contact loads from optical deflection rather than directly observing force. Tilt, compliant ultrathin probes, axial restraint, transverse beam offset, and large rotations can invalidate diagonal small-slope calibration. A fixed incoming ray also moves across material coordinates as the surface deforms. Treating the laser as tracking a material point can therefore introduce a distinct optical error.

The intrinsic curvature-potential formulation of Cohen et al.\ \cite{cohen} provides useful analytical ribbon fields without requiring a single-valued height description. Its mixed-loading ribbon solution is not, however, a complete clamped-free AFM boundary-value solution. We distinguish the analytical ribbon, a generalized cantilever reduction, and an independent two-dimensional plate. We then refine the transverse mechanics and close the finite-aperture optical model. The principal contribution is a reproducible numerical methodology with separated mechanical, optical and calibration errors, not an experimental force-accuracy claim.

\section{Formulation}
\subsection{A single right-handed load convention}
Let $\mathbf e_u=(\cos\alpha,0,\sin\alpha)$ and $\mathbf e_n=(-\sin\alpha,0,\cos\alpha)$. The laboratory force is $(-F_L,F_T,-F_N)$; its local components are $(-P,F_T,-Q)$ with
\begin{equation}
 P=F_N\sin\alpha+F_L\cos\alpha,\qquad Q=F_N\cos\alpha-F_L\sin\alpha.
\end{equation}
For a tip offset $(0,0,-H)$, the cross product gives $\mathbf M_{tip}=(HF_T,HP,0)$. The $v$-axis rotation is $\theta_v=-w_{,x}$, so the moment contribution to external work is $-M_v w_{,x}$. Positive $M_v=HP$ therefore produces a negative transverse slope. An independent centroidal thermal preload contributes to total axial force but not to the needle-offset moment. Earlier exploratory results with the opposite moment convention are archived and excluded from the present results.

With $Y=Eh$ and $B=Eh^3/[12(1-\nu^2)]$, we define the hypothesized effective beam stiffness
\begin{equation}
 D_{eff}=\gamma_B BW,\quad \gamma_B=1-\nu^2+\nu^2\frac{\tanh(\pi L/W)}{\pi L/W}.
\end{equation}
The dimensionless loads are $p=P_{total}L^2/D_{eff}$, $q_Q=QL^2/D_{eff}$, $q_M=M_vL/D_{eff}$ and $t_\infty=HF_T L/[2(1-\nu)BW(1-0.630h/W)]$. The stiffness interpolation is tested numerically rather than asserted as an exact free-edge plate result.

\subsection{Cantilever curvature and transverse refinement}
For $s=x+1/2\in[0,1]$, the baseline cantilever curvature is
\begin{equation}
c(s)=-\frac{q_M\cos(\sqrt p\,s)+(q_Q/\sqrt p)\sin[\sqrt p(1-s)]}{\cos\sqrt p}.
\end{equation}
Entire-function evaluation treats $p=0$ and tensile $p<0$ continuously; compression is restricted below the reduced branch pole $\pi^2/4$. This is a beam-column reduction, not a proof of arbitrary-rotation shell equilibrium. The small-load slope is $w_{,s}=-q_Qs(2-s)/2-q_Ms$.

Coordinates $x,y,s$ and centerline positions $r_x,r_z$ in the shape equations are normalized by $L$. The centerline integrates $\theta'=-c$, $r_x'=\cos\theta$, $r_z'=-\sin\theta$. The transverse shape contains $y\phi(s)+a(s)y^2/2$, with $a=-\nu f_b c$ and $f_b=1-(1+\Lambda s)e^{-\Lambda s}$. This yields transverse anticlastic curvature while preserving a clamped root. Derivatives of $a$ also enter mixed and longitudinal curvature; merely changing $b_{vv}$ while freezing the remaining components would violate linear Codazzi compatibility. Lateral force produces in-plane bending $v\propto s^2(3-s)$ with the plane-section correction $u=-yv'$.

The lateral end force has a moment about the deformed longitudinal tangent:
\begin{equation}
T_\parallel(s)=F_T L\big\{[H/L+r_z(s)-r_z(1)]\cos\theta(s)
-[r_x(1)-r_x(s)]\sin\theta(s)\big\}.
\end{equation}
Including only the vertical lever-arm change overcorrects the twist; both projected moment terms are required. The resulting local twist rate is integrated to obtain $\phi$.

The root twist fraction can be exponential or $f_T=(1-e^{-a s})^4$, $a=(25/12)\Lambda$, where
\begin{equation}
\Lambda=\sqrt{\frac{24(1-\nu)}{1-0.630h/W}}\frac LW.
\end{equation}
The latter has zero first three root derivatives and the same integrated twist deficit $1/\Lambda$. It does not eliminate the global equilibrium defect. We report full-domain and laser-region residuals separately.

\subsection{Calibration and geometric normal}
The uncalibrated refinement is evaluated separately from the final hybrid. Four zero-preload linear plate responses, of amplitude 0.1 nN, are computed on a $12\times4$ mesh. Their displacement residual relative to the zero-load linearization of the analytic embedding supplies a fixed linear compliance correction. No nonlinear blind observations are used. The correction's transverse displacement is represented with an explicit $s^2$ factor to preserve root slope. This improves concentrated-load and free-edge compliance, but makes the final method calibration-dependent. The nonlinear blind mesh is $24\times8$.

All refined optical calculations use the geometric normal $\mathbf n=\mathbf R_{,x}\times\mathbf R_{,y}/|\mathbf R_{,x}\times\mathbf R_{,y}|$. The earlier CP path-transport model is retained as an ablation. A compatible embedding does not by itself establish force equilibrium.

\subsection{Fixed-beam intersection and finite quadrant currents}
For a fixed vertical incident ray, solve
\begin{equation}
\mathbf G(\boldsymbol\xi;\mathbf z)=\Pi_\perp Q_{mount}[\mathbf R(\boldsymbol\xi;\mathbf z)-\mathbf R_0]=0.
\end{equation}
The implicit derivative is $d\boldsymbol\xi/dz_j=-G_{,\xi}^{-1}G_{,j}$; position and normal derivatives include the resulting coordinate drift. Analytic shape derivatives and load complex-step derivatives of the dense ODE map feed the reflection $\mathbf d=\mathbf k-2(\mathbf k\cdot\mathbf n)\mathbf n$. Independent centered differences of the complete optical calculation verify the total Jacobian. For the earlier path-dependent CP reduction, actual embedding derivatives, rather than incompatible transported tangents, are used in Newton iteration.

For detector half-aperture $a$ and full dead-stripe width $\Delta$, define one-dimensional powers
\begin{equation}
P_+(s)=\int_{\Delta/2}^a\rho(u-s)du,\quad P_-(s)=\int_{-a}^{-\Delta/2}\rho(u-s)du,
\quad \frac VG=\frac{P_+-P_-}{P_++P_-}.
\end{equation}
The four currents are products of the two axis powers. Gaussian error-function integrals and their exact quotient derivatives close the finite-aperture forward and inverse maps. The infinite-aperture zero-gap limit recovers $\mathrm{erf}(\sqrt2s/w)$. Low detected power is rejected and saturation is separately flagged; normalization cannot restore information lost at saturation.

\section{Independent plate benchmark and physical regimes}
The independent benchmark minimizes the FvK membrane and bending energy\ \cite{efrati}, using C1 bicubic Hermite bending elements and Q2 in-plane displacements with $5\times5$ Gauss integration. The full-width root is fixed; long edges are naturally free; the end force and right-handed tip moment enter external work. No CP curvature, stiffness interpolation or root-layer law enters the plate assembly. The Hessian and residual are assembled from the energy and checked with directional differences. Three meshes, $6\times2$, $12\times4$, and $24\times8$, quantify discretization dependence. The benchmark is a moderate-rotation FvK plate, not a geometrically exact arbitrary-rotation shell.

The reference geometry is $L=150$ $\mu$m, $W=30$ $\mu$m, $h=0.3$ $\mu$m, $E=169$ GPa, $\nu=0.22$, $\alpha=12^\circ$, $H=10$ $\mu$m. The example axial preload is independently prescribed, not inferred from a temperature rise. Conventional $1$ $\mu$m probes, thinner probes, high tilt and equivalent thermal preloads are compared in the regime map. Near-pole extrapolation is excluded. Reported pressure amplification is a reduced bending-response metric, not an experimental cross-talk percentage.

\begin{figure}[p]\centering
\includegraphics[width=.96\linewidth]{05_cantilever_vs_strip_and_benchmark.png}
\caption{Independent plate mesh refinement and common-load comparison with ribbon, equivalent-slope and cantilever CP reductions. All results use the single right-handed moment convention. The finest mesh is a discrete reference, not an exact continuum solution.}\end{figure}
\begin{figure}[p]\centering
\includegraphics[width=.96\linewidth]{06_fixed_beam_drift_and_crosstalk.png}
\caption{Spatially fixed versus material-tracking illumination. Centroid drift changes the longitudinal and lateral detector signals.}\end{figure}
\begin{figure}[p]\centering
\includegraphics[width=.96\linewidth]{07_physical_regime_map.png}
\caption{Probe-thickness, tilt and prescribed-preload regimes. The reduced branch pole is not a complete plate-stability boundary.}\end{figure}

\section{Constrained blind inversion and wedge scans}
For a lateral wedge of angle $\vartheta$, normal reaction $N$, friction coefficient $\mu$ and scan sign $\sigma=\pm1$,
\begin{equation}
F_N=N(\cos\vartheta-\sigma\mu\sin\vartheta),\quad
F_T=-N(\sin\vartheta+\sigma\mu\cos\vartheta).
\end{equation}
Two QPD signals determine $(N,\mu)$ only under this declared contact constraint. Alternatives use a known normal feedback value or known total axial resultant. No unconstrained three-force inversion is attempted from a single two-channel observation.

Eight blind cases use $N=40,60,80,100$ nN, $\vartheta=15^\circ$, $\mu=0.25$, and both scan directions. Independent nonlinear plate equilibria generate geometric normals and fixed-ray optical signals; Gaussian signal noise has standard deviation $10^{-5}$ and seed 20261112. All calibration information predates these nonlinear observations. Five configurations compare geometric normals, anticlastic/side deformation with a smooth root layer, projected shear--torsion moment and linear compliance correction. The root-profile change is therefore bundled with the anticlastic/side configuration; its separate laser-normal audit is reported below.

The calibrated hybrid achieves $F_N$ RMSE @@fn@@ nN and $F_T$ RMSE @@ft@@ nN; the baseline CP lateral-force error is @@bft@@ nN under the same physical convention. Reconstructed $\mu$ lies in [@@mlo@@,@@mhi@@]. Changed wedge angles and friction coefficients provide four additional held-out cases, with lateral-force RMSE @@hft@@ nN. Table~\ref{tab:ablation} reports all configurations; the uncalibrated refinement misses the stated 1 nN target. The final figures report residual bias rather than forcing the friction loop through the known truth.

\begin{table}[htbp]\centering
\caption{Eight independent nonlinear plate observations, with the same signal noise in each configuration. Errors are relative to the finest discrete mesh.}
\label{tab:ablation}
\begin{tabular}{lrrr}\toprule
Configuration & $F_N$ RMSE (nN) & $F_T$ RMSE (nN) & Max. $|\hat\mu-0.25|$\\\midrule
@@ABLATION_TABLE@@
\bottomrule\end{tabular}\end{table}

For $h=1$ $\mu$m, $w=0.5$ mm, $D=30$ mm, $a=1.5$ mm, a $30$ $\mu$m dead stripe and $3^\circ$ detector roll, three independent plate signals test the actual finite-aperture inverse. Force RMSEs are @@ofn@@ and @@oft@@ nN for normal and lateral components. The envelope is scanned through 1200 nN to include saturation and sensitivity collapse. Sensitivity singular values define the useful envelope; thin-probe large deflections can leave the detector and are not treated as observable measurements.

\begin{figure}[p]\centering
\includegraphics[width=.96\linewidth]{09_transverse_refinement_and_blind_ablation.png}
\caption{Independent blind transverse-mechanics ablation. The final calibrated hybrid uses separate zero-preload linear compliance data, and is distinguished from the uncalibrated mechanical reduction.}\end{figure}
\begin{figure}[p]\centering
\includegraphics[width=.96\linewidth]{10_root_layer_global_vs_laser_region.png}
\caption{Root smoothing and full-domain versus laser-region balance proxies. Smoothing changes the location and magnitude of the peak; it is not an exact equilibrium repair.}\end{figure}
\begin{figure}[p]\centering
\includegraphics[width=.96\linewidth]{11_finite_aperture_gap_and_sensitivity_envelope.png}
\caption{Finite-aperture and dead-gap currents, captured power, sensitivity loss, and independent small-spot force reconstruction.}\end{figure}

\section{Discussion and limitations}
The lateral error has several sources. Anticlastic curvature supplies an offset-dependent normal rotation, while the bent centerline changes the lateral-force torque about the tangent. A direct vertical lever-arm correction without tangent projection is incorrect. Zero-load compliance corrects additional concentrated-load and free-edge effects, but its benefit must not be represented as a parameter-free analytical prediction.

For comparison with the earlier CP diagnostic we evaluate the inherited balance proxy
\begin{equation}
r_{root}(s,y)=\gamma_B\left\{p[f_b(s)-1]c(s)+t_\infty\left[f_T^{\prime\prime\prime}(s)+p f_b(s)f_T'(s)\right]y\right\}.
\end{equation}
This proxy excludes the full added compliance field and is not a residual norm of the complete hybrid equilibrium equations. At the reference load and $y=0.08$, the smooth root layer leaves a full-domain maximum of @@rg@@; the maximum in the laser region $x\in[0.1,0.45]$ is @@rw@@. Small geometric compatibility errors or exact surface integrability do not prove small equilibrium error. No theorem is claimed that root defects cannot influence remote force estimates. Cross-model blind errors and the explicit profile comparison provide the relevant numerical evidence.

All calibrations and blind observations belong to the same isotropic FvK material family. Crystalline anisotropy, coatings, three-dimensional warping, temperature-dependent materials, contact uncertainty, detector nonuniformity, finite illuminated mirror spots and hardware noise require further study. Calibration does not transfer automatically to a different geometry. A measured normal sensitivity alone does not determine lateral gain or finite-aperture geometry. A CSV/JSON interface is provided for future measured wedge scans, but no experimental data are presented here. The present document is a numerical manuscript draft, not a claim of instrument-level absolute validation.

\section*{Reproducibility and data availability}
The repository contains source code, fixed seeds, raw plate coefficients, Newton logs, linear calibration states, optical currents, noisy blind signals, and CSV/JSON metrics. Run \texttt{python -m pytest -q}, \texttt{python run\_demo.py}, and \texttt{python verify\_stage3.py} in the documented environment. The verifier recomputes equilibrium, signals and error metrics from saved independent states. No external finite-element or hardware dataset is fabricated.

\begin{thebibliography}{9}
\bibitem{cohen} Y. Cohen, A. Pandey, Y. Zhang, C. Maor, and M. Moshe, ``Curvature Potential Formulation for Thin Elastic Sheets,'' Phys. Rev. Lett. \textbf{137}, 188201 (2026), \href{https://doi.org/10.1103/kmfj-zd9v}{doi:10.1103/kmfj-zd9v}.
\bibitem{efrati} E. Efrati, E. Sharon, and R. Kupferman, ``Elastic theory of unconstrained non-Euclidean plates,'' J. Mech. Phys. Solids \textbf{57}, 762--775 (2009).
\end{thebibliography}
\clearpage
\appendix
\section{Earlier ribbon diagnostics and optical contrasts}
\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{01_crosstalk.png}
\caption{Original ribbon cross-talk mechanisms, retained as a theoretical baseline. These are not the refined cantilever blind results.}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{02_inverse_comparison.png}
\caption{Original same-model inverse consistency check. These synthetic observations are generated with the ribbon forward map, so this figure does not establish cross-model accuracy.}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{03_validity_and_jacobian.png}
\caption{Ribbon path error and two-channel, three-load identifiability diagnostic.}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=.8\linewidth]{04_ribbon_reconstruction.png}
\caption{Original path-defined ribbon embedding; its single seed frame does not clamp an entire edge.}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{08_wedge_grating_cross_model_inversion.png}
\caption{Unrefined cantilever wedge inversion under the unified moment convention, retained to expose the residual transverse bias addressed by refinement.}\end{figure}


\end{document}
'''
    labels=['CP baseline','Geometric normal','Anticlastic + side + smooth root','Projected moment refinement','Linear-compliance hybrid']
    table_rows=[]
    for label,metric in zip(labels,s['blind_ablation'].values()):
        table_rows.append(f"{label} & {metric['FN_RMSE_N']*1e9:.3f} & {metric['FT_RMSE_N']*1e9:.3f} & {metric['max_mu_error']:.4f}"+r'\\')
    tex=tex.replace('@@ABLATION_TABLE@@','\n'.join(table_rows))
    for key,val in values.items():tex=tex.replace('@@'+key+'@@',f'{val:.6g}')
    if '@@' in tex:raise ValueError('Unfilled manuscript result token')
    images=ROOT/'manuscript/images'
    images.mkdir(exist_ok=True)
    for figure in (ROOT/'figures').glob('*.png'):
        if figure.name[:2].isdigit():shutil.copy2(figure, images/figure.name)
    (ROOT/'manuscript/main.tex').write_text(tex)
