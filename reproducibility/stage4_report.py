"""Generate an evidence-linked submission-candidate manuscript and report."""
from pathlib import Path
import json,shutil
import numpy as np
from stage4_support import ROOT,RES,sha,write_json,csv_read


def load(name):return json.loads((RES/name).read_text())


def write_reports():
    from stage4_plots import plots
    plots()
    cm=load('confirmation_metrics.json');noise=cm['confirmation_white_noise'];clean=cm['confirmation_noiseless']
    compact=noise['low_rank_calibrated'];grid=noise['calibrated_refined'];mechanical=noise['mechanical_refined'];bootstrap=load('confirmation_bootstrap.json')
    selection=load('compression_selection.json');robust=load('robustness_metrics.json');scan=load('scan_metrics.json');timing=load('timing_summary.json')
    cases=load('confirmation_truth.json');fields=csv_read(RES/'boundary_mesh_convergence.csv');ranges=load('boundary_working_ranges.json')
    ci=bootstrap['confirmation_white_noise']['FT']['low_rank_calibrated'];scanCI=load('scan_trajectory_uncertainty.json')['low_rank_calibrated']
    joint=robust['joint_noiseless']['low_rank_calibrated'];single=robust['one_factor_noiseless']['low_rank_calibrated']
    fixednoise=load('noise_control_metrics.json')
    row=lambda name,v:f"| {name} | {v['FN_RMSE']*1e9:.4f} | {v['FT_RMSE']*1e9:.4f} | {v['mu_max_abs']:.5f} | {v['failure_fraction']:.3f} |"
    fixedrows='\n'.join(row(p,v['low_rank_calibrated']) for p,v in fixednoise.items())
    confirmrows='\n'.join(row(m,v) for m,v in noise.items() if m!='compression_gate')
    scanrows='\n'.join(row(m,v) for m,v in scan.items())
    tolerancerows='\n'.join(f"| {protocol} | {v['low_rank_calibrated']['FT_RMSE']*1e9:.3f} | {v['low_rank_calibrated']['mu_max_abs']:.4f} | {v['low_rank_calibrated']['failure_fraction']:.3f} | {v['low_rank_calibrated']['mu_tolerance_fraction_all_attempts']:.3f} |" for protocol,v in robust.items())
    proxyrows='\n'.join(f"| {r['case']+1} | {r['model']} | {r['global_proxy_peak']:.4g} | {r['reference_section_proxy_peak']:.4g} |" for r in ranges)
    distribution=timing['distributions'];timerows=[]
    for method in ['mechanical_refined','low_rank_calibrated','calibrated_refined']:
        for cat in ['static_forward','forward_full_Jacobian','cold_initial_inverse','warm_initial_inverse']:
            t=distribution[method+'_'+cat]
            timerows.append(f"| {method} / {cat} | {t['n']} | {t['mean_s']*1e3:.2f} | {t['std_s']*1e3:.2f} | {t['median_s']*1e3:.2f} | {t['P95_s']*1e3:.2f} |")
    full=distribution['independent_plate_static'];online=distribution['low_rank_calibrated_static_forward'];speed=full['median_s']/online['median_s']
    summary=dict(status='synthetic_quasistatic_FvK_submission_candidate',moment_convention='cross_product',
        calibration='four zero-preload linear responses; compact polynomial displacement; frozen before confirmation',
        compression=selection,confirmation=cm,confirmation_bootstrap=bootstrap,
        robustness=robust,fixed_mismatch_noise_control=fixednoise,scan=scan,scan_uncertainty=load('scan_trajectory_uncertainty.json'),timing=timing,
        mechanical_independence='separate plate energy assembly; shared FvK family and optical implementation',
        claims=dict(compression_gate=noise['compression_gate'],universal_mismatch_tolerance=False,hardware_validation=False,hard_realtime=False),
        explicit_negative_results=['Joint stated mismatch range fails mu tolerance','Uncalibrated boundary load2 lacks a valid distal suffix',
        'Tip transverse curvature remains mesh-sensitive; no converged high-order equilibrium proof'],
        source_ledger='results/stage4/data_source_manifest.json',contract='docs/stage4_contract/experiment_plan.md')
    write_json(RES/'summary.json',summary)
    report=f'''# 第四阶段：数值验证与英文投稿候选稿

全部结果为 **synthetic / quasi-static**，使用独立二维非线性 FvK 板，没有硬件实验或动态反馈控制。预载统一称 prescribed axial preload，未求解热约束/温度场。当前符号唯一采用针尖叉积 **(HFT,+HP,0)**。本阶段保留负结果，不对确认集调参。

## 1. 基线、契约与数据来源

本轮实跑原 43 项测试通过，verify_stage2 与 verify_stage3 通过，日志及源文件哈希位于 `results/stage4/baseline/`。前三阶段代码/论文版本备份为 `archive/stage3_before_stage4/`，旧 −HP 文件仍仅在更早 archive 中。原16项测试保持字节前缀不变。

确认计算前建立 `docs/stage4_contract/`：主张–对照–失败条件、指标、统计单位、噪声和排除记录规则。`frozen_design.json` 保存契约/压缩文件校验和、随机种子与确认工况；`data_source_manifest.json` 保存全部来源文件哈希，`run_version.json` 保存运行源码哈希。不存在 Git 仓库，版本以这些内容哈希标识。

旧8+4+3组作为开发/回归资料。新16个物理工况（两厚度各8个）在压缩规则冻结后生成，覆盖 N35–115nN、角度−20°至20°、μ0.12–0.38、不同预载与照射位置，种子20261124。确认噪声另用20261129，σ=10⁻⁵。真值存于独立 truth 文件；反演任务只接收测量与配置，未接收真 μ。板能量装配与降阶实现独立；双方共享 FvK 本构家族，且共享光学读出，故跨模型精度不等于独立光学/硬件验证。光学另由自适应积分和解析极限测试。

## 2. A：压缩位移校准

只使用12×4零预载线性校准。以四个输入(p,qQ,qM,t∞)构造切比雪夫位移场；u/v带s因子，w带s²因子。法向与空间导数由同一位移场计算。按预定线性位置/切向误差规则在24个候选中选最少标量，不用非线性载荷或摩擦真值。

两种几何均选择阶数(7,6)，**672个系数**。thin在线文件{selection['thin']['online_bytes']}字节，完整校准NPZ {selection['thin']['source_bytes']}字节（含原校准来源系数）；因此文件比值不应被解释为纯系数压缩率。完整二维修正场为4×3×81×33=32076个采样值；压缩活跃系数为其1/47.73。线性切向RMS相对误差thin={selection['thin']['selected']['tangent_relative_RMS']:.5f}，standard={selection['standard']['selected']['tangent_relative_RMS']:.5f}。此最小性只相对于预声明候选族和容差。

JSON携带单位、参考几何、坐标范围、载荷基、来源SHA256、适用限制；在线不读取板网格或二维位移表。默认严格几何检查保留；失配研究显式启用 frozen_reference：修正量按部署时参考物理力基保持固定，解析机械项仍使用失配参数，禁止重新生成校准。

位置/法向的零载总导数及固定束与材料跟随差异在 `zero_load_signal_contributions.csv`，有限载荷诊断在 `finite_load_signal_contributions.csv`。混合位置/法向仅用于贡献诊断，实际运行始终采用同一显式位移嵌入。

## 3. 新确认结果与不确定度

| 方法 | FN RMSE/nN | FT RMSE/nN | 最大 μ 绝对误差 | 失败/拒绝比例 |
|---|---:|---:|---:|---:|
{confirmrows}

压缩模型FT RMSE的物理工况配对bootstrap95%区间 **[{ci[0]*1e9:.3f},{ci[1]*1e9:.3f}] nN**，n=16；不是技术噪声重复的置信区间。无噪声压缩FN/FT RMSE={clean['low_rank_calibrated']['FN_RMSE']*1e9:.4f}/{clean['low_rank_calibrated']['FT_RMSE']*1e9:.4f}nN。预先定义的与网格相比退化门槛 FN={noise['compression_gate']['FN']}，FT={noise['compression_gate']['FT']}。有噪声与无噪声均通过；未因其结果改变压缩维数。

16个确认状态的最大板斜率{max(r['max_slope'] for r in cases):.5f}，最大膜应变{max(r['max_membrane_strain'] for r in cases):.3e}，均低于契约中保守诊断阈值0.3/0.01；对角缩放Hessian的最小特征值均为正。离散稳定性不是连续壳稳定性的证明。捕获功率和最小奇异值逐例保留；可观性、FvK诊断、约化极点互不替代。

## 4. B：真实板场与边界层

两组载荷，每组12×4、24×8、48×8、72×12真实板解。全梁21个横截面点的三维位置/法向保存在 `boundary_full_position_normal_maps.csv`。s=ℓ/L，φ=(w+−w−)/W，τ=(1/L)dφ/ds，单位m⁻¹。另用截面二次拟合的奇分量和几何法向转角交叉核查；没有用两侧w_y之差冒充扭转率。对称反曲率与反对称扭转分开记录。

48×8相对72×12，第二载荷位移RMS差{float(next(r['RMS'] for r in fields if r['case']=='1' and r['nx']=='48' and r['metric']=='w_center_m'))*1e9:.3f}nm，根部扭转率最大差{float(next(r['root_max_abs'] for r in fields if r['case']=='1' and r['nx']=='48' and r['metric']=='twist_rate_per_m')):.4f}m⁻¹。端部集中载荷下横向曲率最大差仍达{float(next(r['max_abs'] for r in fields if r['case']=='1' and r['nx']=='48' and r['metric']=='centerline_transverse_curvature_per_m')):.2f}m⁻¹，不能据未充分收敛高阶导数宣布边界层机理正确。

分区候选s=2/Λ≈0.092仅是比较线。按位移<0.1μm、法向<1mrad、截面角<0.1mrad：第一载荷各模型全程通过；第二载荷指数/四次/无校准模型只在s≤0.225通过，**不存在满足容差的远端后缀**；压缩/网格校准在当前离散参考下全程通过。工作区是载荷与容差相关的经验范围，不存在已证明的指数误差界。全域平衡代理峰值继续记录在 `boundary_model_errors.csv`，不等同完整混合模型的平衡残差。

代理沿横向为A(s)+B(s)y，因此全宽最大绝对值为|A|+|B|W/(2L)，再沿s取最大值。旧y=0.08截面值另列保留；不能把固定截面峰值称全板峰值。校准三模型的代理只诊断其继承的机械部分，不包含附加校准场残差。

| 载荷 | 模型 | 全梁全宽代理峰值 | 原y=0.08截面峰值 |
|---|---|---:|---:|
{proxyrows}

## 5. C：固定部署校准的失配负结果

| 协议（压缩） | FT RMSE/nN | 最大 μ 绝对误差 | 失败/拒绝比例 | 全部尝试中满足μ容差比例 |
|---|---:|---:|---:|---:|
{tolerancerows}

单因素扫描覆盖dx±5μm、dy±3μm、h±5%、H±10%、β±1°；每个水平4个固定板真值。联合失配为24个均匀分布抽样×2个固定真值，噪声重复为6次×4个真值。先完成无噪声后叠加独立白噪声。完整原始配置/反演/失败信息均保留，没有按是否成功筛去误差。stress组刻意超出可用光路，仅检验失败保留，不能混入典型准确度。

原含噪组每次同时重抽参数误差，属于联合抽样，不能由其前后差解释纯噪声。按 `docs/stage4_noise_addendum.md` 预声明补充匹配对照：固定原联合种子的第一个失配向量，四个真值各六次独立白噪声（种子20261130），所有参数及部署校准保持固定；四个无噪声与24个技术测量分别评价。压缩模型结果如下，其他两模型与原始84次反演另存 `noise_control_*`。

| 压缩模型协议 | FN RMSE/nN | FT RMSE/nN | 最大 μ 绝对误差 | 失败/拒绝比例 |
|---|---:|---:|---:|---:|
{fixedrows}

**普遍鲁棒性假设未成立。** 指定联合范围下仅{joint['mu_tolerance_fraction_all_attempts']*100:.2f}%尝试被接受且满足|μ误差|<0.02。失配上界不能当作部署可容忍误差；按载荷/因子/水平的适用范围见 `robustness_factor_metrics.json`、`robustness_by_condition.json`。有缺失估计时无条件RMSE为null，同时报告有限估计RMSE和缺失数；拒绝但有有限估计的样本仍计入误差。

## 6. D：实测耗时

硬件Apple M5、10逻辑CPU，macOS ARM64，Python/NumPy/SciPy、环境线程限制及容差记录在 `runtime.json`。计时用perf_counter，在线每类每方法50次有效调用；板为5次不同载荷、从零状态开始的真实24×8求解。冷启动指已导入进程内固定初值+清除柔度文件缓存；全新进程导入、文件加载/基构造、板装配、4响应校准另计。无JIT编译。

| 类别 | n | 均值/ms | 标准差/ms | 中位数/ms | P95/ms |
|---|---:|---:|---:|---:|---:|
{chr(10).join(timerows)}

板正问题中位数{full['median_s']:.4f}s，压缩静态正问题中位数{online['median_s']*1e3:.2f}ms，比值{speed:.2f}。这是正问题对正问题，在所报模型误差下的时间比较；没有实现板反演，不作反演对反演加速宣称。在线反演速率和最慢实测值见计时JSON，缺少采样周期/最坏延迟/系统集成证据，**不宣称硬实时控制**。系数更少不保证原型实现更快。

## 7. E：连续 synthetic / quasi-static 轨迹与CSV闭合

21个空间位置×两个方向，各自实际求解非线性24×8板，无插值。轮廓+15°/平坦/−15°，tanh转折0.15μm，N=70nN表面法向反力控制，Coulomb μ=0.25；dt=0.02s。三次技术轨迹分别加入σ=10⁻⁵白噪声及RMS3×10⁻⁵、低频截止1/(42dt)的1/f功率谱漂移。所有方法使用同一轮廓/测量流，不将相邻位置或技术轨迹当成新的独立物理条件。

| 方法 | FN RMSE/nN | FT RMSE/nN | 最大 μ 绝对误差 | 失败/拒绝比例 |
|---|---:|---:|---:|---:|
{scanrows}

压缩FT RMSE三轨迹均值{scanCI['FT_RMSE_mean']*1e9:.4f}nN，Student-t95%区间[{scanCI['FT_RMSE_mean_t95'][0]*1e9:.4f},{scanCI['FT_RMSE_mean_t95'][1]*1e9:.4f}]nN；此区间仅反映技术噪声。环半宽/中线在相同位置配准后，先将实验室FN/FT旋转到表面法向/切向再计算。原始实验室横向半宽不是摩擦真值。

`synthetic_scan_interface/synthetic_quasi_static_voltages.csv`只含可测电压、方向、位置/时间与已知局部角度，真值另存。按显式2×2电子映射生成电压，实际调用 `analyze_experiment.py` 完成126行重构；接口没有读取真实μ或力。三次技术轨迹不代表真实实验/反馈闭环。

## 8. F：投稿候选稿、图和缺口

`manuscript/main.tex`已重写为校准辅助混合降阶方法的数值投稿候选稿。原理图提供`.drawio`/SVG/PDF/PNG，其余八图提供SVG/PDF/PNG，位于`figures/stage4/`。引用来源核查存`verified_references.json`和`sources/stage4/`，包含CP原论文、板理论、斜面力标定相关文献，未用大量热学引用暗示热力验证。作者信息仍待填写，未投稿/上传/联系任何人。

仍缺真实探针几何/材料晶向和镀层、独立横向与电子标定、光路/探测器实测参数、可溯源斜面轮廓及真实往返CSV、实际时间漂移与载荷控制/采样信息、跨材料/探针重复、适当的三维或几何精确壳对照。当前新确认有限，失配很敏感，高阶端部曲率未充分收敛；不能声称已达到特定期刊录用标准。

## 9. 复现

```bash
.venv/bin/python stage4_demo.py                 # 轻量：冻结检查、历史回归、贡献分析
.venv/bin/python verify_stage4.py --light
.venv/bin/python stage4_demo.py --full          # 显式完整研究，可按--module恢复
.venv/bin/python -m pytest -q
.venv/bin/python verify_stage2.py
.venv/bin/python verify_stage3.py               # 同时保留第三阶段历史论文验证
.venv/bin/python verify_stage4.py
cd manuscript && tectonic --keep-logs main.tex
```

完整入口保存所有数值源与失败，恢复只重用已保存平衡解，不把缓存计入板求解速度。确认规则已冻结，若未来调参必须将本确认集降为开发并新建种子/确认集。验证器从原始状态、电压/配置重新算平衡、信号、反演、噪声、环和指标，另检查源码/数据哈希与PDF。
'''
    (ROOT/'docs/08_第四阶段验证与投稿候选稿报告.md').write_text(report)
    manuscript(summary)
    print('Report and English submission-candidate source written from generated evidence.',flush=True)


def manuscript(s):
    n=s['confirmation']['confirmation_white_noise'];c=n['low_rank_calibrated'];g=n['calibrated_refined'];m=n['mechanical_refined'];j=s['robustness']['joint_noiseless']['low_rank_calibrated']
    sc=s['scan'];bs=s['confirmation_bootstrap']['confirmation_white_noise'];t=s['timing']['distributions'];sel=s['compression']['thin'];fc=s['fixed_mismatch_noise_control']
    def f(num,digits=3):return f'{num:.{digits}f}'
    table='\n'.join(f"{label} & {v['FN_RMSE']*1e9:.3f} & {v['FT_RMSE']*1e9:.3f} & {v['mu_max_abs']:.4f}\\\\" for label,v in [('Mechanical',m),('Compact hybrid',c),('Grid hybrid',g)])
    scantable='\n'.join(f"{label} & {sc[key]['FN_RMSE']*1e9:.3f} & {sc[key]['FT_RMSE']*1e9:.3f} & {sc[key]['mu_max_abs']:.4f}\\\\" for key,label in [('diagonal','Diagonal'),('constant_J','Constant Jacobian'),('CP_baseline','CP baseline'),('mechanical_refined','Mechanical refinement'),('low_rank_calibrated','Compact hybrid'),('calibrated_refined','Grid hybrid')])
    timingtable=[]
    for key,label in [('mechanical_refined','Mechanical'),('low_rank_calibrated','Compact'),('calibrated_refined','Grid')]:
        for cat,clabel in [('static_forward','Forward'),('forward_full_Jacobian','Forward + Jacobian'),('cold_initial_inverse','Cold initial inverse'),('warm_initial_inverse','Warm initial inverse')]:
            x=t[key+'_'+cat];timingtable.append(f"{label}, {clabel} & {x['n']} & {x['median_s']*1e3:.1f} & {x['P95_s']*1e3:.1f}\\\\")
    values=dict(fn=f(c['FN_RMSE']*1e9),ft=f(c['FT_RMSE']*1e9),gft=f(g['FT_RMSE']*1e9),mft=f(m['FT_RMSE']*1e9),mu=f(c['mu_max_abs'],4),
                ftlo=f(bs['FT']['low_rank_calibrated'][0]*1e9),fthi=f(bs['FT']['low_rank_calibrated'][1]*1e9),
                jointft=f(j['FT_RMSE']*1e9,2),jointmu=f(j['mu_max_abs'],3),jointfailure=f(j['failure_fraction']*100,1),jointpass=f(j['mu_tolerance_fraction_all_attempts']*100,2),
                scanft=f(sc['low_rank_calibrated']['FT_RMSE']*1e9),scangrid=f(sc['calibrated_refined']['FT_RMSE']*1e9),
                storage=str(sel['online_bytes']),rawstorage=str(sel['source_bytes']),
                fetime=f(t['independent_plate_static']['median_s'],3),forward=f(t['low_rank_calibrated_static_forward']['median_s']*1e3,1),
                inverse=f(t['low_rank_calibrated_cold_initial_inverse']['median_s']*1e3,1),
                rate=f(1/t['low_rank_calibrated_warm_initial_inverse']['median_s'],2),speed=f(t['independent_plate_static']['median_s']/t['low_rank_calibrated_static_forward']['median_s'],1),
                calibration=f(s['timing']['zero_preload_four_response_calibration_seconds'],2),assembly=f(s['timing']['plate_assembly_seconds'],2),
                compress=f(sel['elapsed_seconds'],2),fixedclean=f(fc['fixed_mismatch_noiseless']['low_rank_calibrated']['FT_RMSE']*1e9,3),fixednoisy=f(fc['fixed_mismatch_white_repeats']['low_rank_calibrated']['FT_RMSE']*1e9,3))
    tex=r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=21mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref,caption,placeins}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}
\graphicspath{{images_stage4/}}
\setcounter{topnumber}{3}\setcounter{totalnumber}{5}
\renewcommand{\topfraction}{0.95}\renewcommand{\bottomfraction}{0.9}
\renewcommand{\textfraction}{0.05}\renewcommand{\floatpagefraction}{0.65}\raggedbottom
\title{Compact calibration-assisted force reconstruction in tilted AFM cantilevers:\\independent plate tests, parameter sensitivity, and synthetic wedge scans}
\author{Submission-candidate numerical manuscript\\Author names and affiliations to be supplied}
\date{13 November 2026}
\begin{document}\maketitle
\begin{abstract}
Force reconstruction from optical cantilever signals couples bending, twist, laser-coordinate drift and detector geometry. We investigate a curvature-potential centerline reduction with geometric transverse refinement and a linear displacement-compliance correction. A polynomial representation replaces a stored two-dimensional correction field while preserving position--normal consistency. Its 672 coefficients are selected using zero-preload linear plate data before generating 16 nonlinear confirmation conditions. With normalized white-noise standard deviation $10^{-5}$, the compact model gives normal- and lateral-force RMSEs of @@fn@@ and @@ft@@ nN, compared with @@gft@@ nN lateral error for the full grid correction. The paired physical-condition bootstrap interval for compact lateral RMSE is [@@ftlo@@,@@fthi@@] nN. This nominal accuracy does not imply deployment robustness: jointly perturbing laser location, thickness, tip height and detector roll within specified ranges increases lateral RMSE to @@jointft@@ nN and violates the friction tolerance in most trials. Independent full-plate fields expose a load-dependent limitation of uncalibrated root profiles. A continuous synthetic quasi-static wedge scan and measured wall-clock timings assess the interface and computational costs. These results concern a shared isotropic F\"oppl--von K\'arm\'an (FvK) family; they do not constitute hardware or dynamic-control validation.
\end{abstract}

\section{Introduction}
Optical lever measurements infer forces indirectly from changes in a deformable reflecting surface. Installation tilt, transverse laser offset, compliant probes, prescribed axial preload and the projection of a normal reaction on an inclined sample couple the measurement channels. Wedge calibration addresses the conversion between laboratory lateral response and surface friction \cite{ogletree,varenberg}; a friction loop must therefore be interpreted in the local contact coordinates. An incoming ray fixed in laboratory space also samples changing material coordinates as the cantilever deforms.

The curvature-potential (CP) formulation of Cohen et al.\ \cite{cohen} provides an intrinsic theoretical description of thin sheets. A mixed-load analytical ribbon is not itself a fully clamped, free-ended AFM boundary-value solution. Here a generalized CP centerline supplies an approximate longitudinal field; anticlastic deformation, side bending and a projected end-force moment supply explicit geometric refinements. The final reconstruction additionally uses external zero-load linear plate compliance. The method is thus a calibration-assisted hybrid reduction, rather than a parameter-free consequence of CP theory.

This study tests whether that calibration can be compressed without sacrificing the coupled surface geometry, and whether nominal cross-model accuracy survives parameter errors. We freeze a linear-only compression rule before generating new nonlinear observations. We compare full plate fields, retain failed inversions, time actual computations and pass a synthetic continuous scan through the voltage-CSV interface. A negative robustness result is central to the scope of the method.

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{01_probe_and_reduction.pdf}
\caption{Probe-force and fixed-ray schematic, together with the calibration-assisted reduction. The left panel is an abstract projection, not a to-scale deformation. Coral denotes refined/calibrated model components. Nonlinear observations are generated separately from the linear calibration. All validation is numerical.}\label{fig:principle}\end{figure}

\section{Mechanical and optical formulation}
\subsection{Right-handed forces and an approximate centerline}
The local basis is $\mathbf e_u=(\cos\alpha,0,\sin\alpha)$, $\mathbf e_v=(0,1,0)$ and $\mathbf e_n=(-\sin\alpha,0,\cos\alpha)$. A laboratory force $(-F_L,F_T,-F_N)$ has local components $(-P,F_T,-Q)$, where
\begin{equation}
 P=F_N\sin\alpha+F_L\cos\alpha,\qquad Q=F_N\cos\alpha-F_L\sin\alpha.
\end{equation}
With tip offset $(0,0,-H)$, the unique cross product is $\mathbf M=(HF_T,+HP,0)$. The plate rotation conjugate to the second moment is $\theta_v=-w_{,u}$; its external work is $-M_vw_{,u}$. A prescribed centroidal axial preload $P_a$ adds to compression but does not generate an offset tip moment. No temperature field, thermal constraint or heat-induced bending is solved.

Let $s=\ell/L=x+1/2\in[0,1]$ and $y=v/L$, so positions below are normalized by $L$. For $B=Eh^3/[12(1-\nu^2)]$ and
\begin{equation}
 D_e=\gamma_B BW,\quad \gamma_B=1-\nu^2+\nu^2\frac{\tanh(\pi L/W)}{\pi L/W},
\end{equation}
we use $\mathbf z=(p,q_Q,q_M,t_\infty)$ with $p=(P+P_a)L^2/D_e$, $q_Q=QL^2/D_e$, $q_M=HPL/D_e$ and $t_\infty=HF_TL/[2(1-\nu)BW(1-0.630h/W)]$. The stiffness interpolation and rectangular-section approximation are modeling assumptions. The longitudinal curvature
\begin{equation}
 c(s)=-\frac{q_M\cos(\sqrt p\,s)+(q_Q/\sqrt p)\sin[\sqrt p(1-s)]}{\cos\sqrt p}
\end{equation}
is evaluated continuously at $p=0$ and continued to tensile $p<0$. Compression is limited to the first reduced branch $p<\pi^2/4$; this pole is not a complete plate-stability boundary. The centerline satisfies $\theta'=-c$, $r_x'=\cos\theta$, $r_z'=-\sin\theta$.

\subsection{Compatible transverse shape and root profiles}
The displacement embedding contains $y\phi(s)+a(s)y^2/2$ in its normal component, where $a=-\nu f_b c$ and $f_b=1-(1+\Lambda s)e^{-\Lambda s}$. Side bending adds $v(s)=F_TL^2s^2(3-s)/(6EI_{edge})$, $I_{edge}=hW^3/12$, with the plane-section term $u=-yv'$. The dimensionless shape has zero root displacement and slope. Derivatives of $a$ enter longitudinal and mixed curvature as well as transverse curvature. The geometric normal is always computed from the actual two surface tangents.

The lateral end force has a moment along the deformed tangent,
\begin{equation}
 T_\parallel=F_TL\{[H/L+r_z(s)-r_z(1)]\cos\theta(s)-[r_x(1)-r_x(s)]\sin\theta(s)\}.
\end{equation}
Both projected terms are retained. We integrate $\phi'=t_\infty f_T T_\parallel/(HF_T)$, using the continuous expression proportional to the geometric lever when $F_T=0$. Root alternatives are $f_T=1-e^{-\Lambda s}$ and $f_T=(1-e^{-(25/12)\Lambda s})^4$, where $\Lambda=\sqrt{24(1-\nu)/(1-0.630h/W)}L/W$. The latter flattens the first three root derivatives and preserves the integrated twist deficit $1/\Lambda$. Neither is an exact equilibrium repair.

\subsection{Linear compliance and analytic compression}
Four independent zero-preload linear plate responses, with force amplitude 0.1 nN, span normal, longitudinal and transverse contact forces plus a centroidal axial resultant. On a $12\times4$ mesh they define a linear displacement correction relative to the zero-load derivative of the mechanical embedding:
\begin{equation}
 \mathbf R_h(\mathbf z)=\mathbf R_m(\mathbf z)+\sum_{j=1}^4 z_j\Delta\mathbf R_j.
\end{equation}
The full-grid baseline stores four three-component correction fields. The compact version represents each component as
\begin{equation}
 \Delta R_{jk}(s,y)=s^{e_k}\sum_{a=0}^{d_s}\sum_{b=0}^{d_y}C_{jkab}T_a(2s-1)T_b\!\left(\frac{2y}{W/L}\right),\quad e_1=e_2=1,\ e_3=2.
\end{equation}
All spatial derivatives and normals follow this displacement, preserving the clamped normal component and avoiding independently fitted signal corrections. Four input directions are retained; no two-channel scalar correction is assumed sufficient for arbitrary surface positions.

Before nonlinear confirmation, we compare $d_s\in\{3,5,7,9,12,16,20,24\}$ and $d_y\in\{2,4,6\}$ on staggered linear-field fit/validation knots. The smallest coefficient count meeting relative RMS displacement and tangent error $\le0.5\%$ and maximum error $\le2\%$ is selected. Both reference thicknesses select $(d_s,d_y)=(7,6)$, or 672 coefficients, from 32\,076 stored grid samples. Minimality refers only to this candidate family and criterion. The compact JSON is @@storage@@ bytes for the thin probe; the source NPZ is @@rawstorage@@ bytes and also contains original FE provenance, so this byte ratio is not a pure field-compression ratio. Online execution reads scalars and polynomial degrees, not FE mesh coefficients or displacement tables. Units, reference geometry, coordinate range, load basis and source hashes accompany the calibration.

\subsection{Fixed-ray optical map and constrained inversion}
A laboratory-fixed vertical ray determines material coordinates $\boldsymbol\xi$ by horizontal intersection $\mathbf G(\boldsymbol\xi,\mathbf z)=0$. Implicit differentiation gives $d\boldsymbol\xi/dz_j=-G_{,\xi}^{-1}G_{,j}$. Position and normal derivatives include this drift. Dense complex-step load derivatives of the shape map, analytic spatial derivatives and exact reflection derivatives produce the total optical Jacobian. Complete centered differences verify it independently.

For detector half-aperture $a_d$, full quadrant dead stripe $\Delta$ and Gaussian radius $w_d$, define
\begin{equation}
 P_+(q)=\int_{\Delta/2}^{a_d}\rho(u-q)\,du,\quad P_-(q)=\int_{-a_d}^{-\Delta/2}\rho(u-q)\,du,\quad V/G=\frac{P_+-P_-}{P_++P_-}.
\end{equation}
Four currents are products of the two axis integrals; Gaussian CDF differences and quotient derivatives include aperture and gap. Independent adaptive integration and the infinite-aperture error-function limit test these formulas. Captured power, saturation and sensitivity are recorded separately: normalization cannot recover information lost at saturation.

For a known lateral surface angle $\vartheta$ and scan sign $\sigma$, the contact law is
\begin{equation}
 F_N=N(\cos\vartheta-\sigma\mu\sin\vartheta),\quad F_T=-N(\sin\vartheta+\sigma\mu\cos\vartheta).
\end{equation}
Only $(N,\mu)$ are fitted from the two channels. True $\mu$ is never supplied to the inverse. Bounds, low power, ray failure and ill-conditioning are retained as outcomes.

\section{Independent numerical protocol}
The independent benchmark minimizes an isotropic FvK membrane--bending energy \cite{efrati}, using C1 bicubic Hermite bending and Q2 in-plane elements with $5\times5$ quadrature. The full-width root is fixed; free long edges are natural energy boundaries. Loads and moments are assembled from the right-handed laboratory transformation, without CP curvature, effective stiffness or a root-layer law. This provides independent mechanical implementation, while both models share the isotropic material family and the optical readout code. Cross-model errors therefore do not establish independent optical apparatus accuracy.

Reference dimensions are $L=150$ $\mu$m, $W=30$ $\mu$m, $h=0.3$ or $1$ $\mu$m, $E=169$ GPa, $\nu=0.22$, $H=10$ $\mu$m and $\alpha=12^\circ$. Historical 8+4 wedge and 3 finite-optics conditions are development/regression data. After freezing the polynomial coefficients and selection rule, 16 new $24\times8$ nonlinear conditions (eight per thickness) span $N=35$--115 nN, angle $-20^\circ$ to $20^\circ$, $\mu=0.12$--0.38, prescribed preload and effective laser positions. The generation seed is 20261124; the single white-noise realization uses seed 20261129 and standard deviation $10^{-5}$. All raw states, measurements, source hashes and exact configurations are retained. Confirmation results do not change the model.

We report force RMSE, bias and maximum error; friction error; attempted, accepted and failed/rejected counts; captured power and smallest scaled sensitivity. A rejected finite estimate remains in force-error metrics. If an attempt has no finite estimate, unconditional RMSE is unavailable and the finite-estimate RMSE is explicitly conditional. Paired physical-condition bootstraps use 2000 resamples. Technical noise repetitions are reported separately from distinct physical conditions.

\section{Full-plate fields and empirical working regions}
Two thin-probe loads, $(F_N,F_T,P_a)=(60,20,0)$ and $(100,-40,150)$ nN, are solved on $12\times4$, $24\times8$, $48\times8$ and $72\times12$ meshes. We recover position and geometric normal over the entire beam. Section rotation is $\phi=[w(\ell,W/2)-w(\ell,-W/2)]/W$ and physical twist rate is $\tau=L^{-1}d\phi/ds$, in $\mathrm{m}^{-1}$. A full-section fit and the geometric normal provide cross-checks; odd twist and even anticlastic deformation are separated. The difference of two edge values of $w_{,y}$ is not used as a twist rate.

For the second load, $48\times8$ versus $72\times12$ centerline displacement RMS differs by 0.354 nm, and the maximum root twist-rate difference is 0.145 $\mathrm{m}^{-1}$. Maximum transverse-curvature difference remains 384.78 $\mathrm{m}^{-1}$ near concentrated loading, so high derivatives are not regarded as uniformly converged. The root element length decreases from 12.5 to 2.08 $\mu$m. These are uniform refinements; no unresolved derivative is used to infer a strict boundary-layer mechanism.

The candidate partition $s=2/\Lambda\simeq0.092$ is tested rather than assumed sufficient. Requiring displacement error below 0.1 $\mu$m, normal angle below 1 mrad and section-angle error below 0.1 mrad, all models pass for load 1. For load 2 the uncalibrated exponential and quartic models pass only to $s=0.225$, so there is no valid distal suffix at that tolerance. Compact and grid calibrations pass throughout relative to the finest discrete field. This is a load- and tolerance-dependent empirical range, not a rigorous exponential error bound.

The inherited diagnostic $r=\gamma_B\{p(f_b-1)c+t_\infty[f_T^{\prime\prime\prime}+pf_bf_T']y\}$ is retained globally. It excludes the full calibration field and is not a complete hybrid equilibrium residual. The quartic profile can increase its global peak; geometric compatibility alone does not prove force equilibrium.

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{02_boundary_and_mesh.pdf}
\caption{Independent whole-beam field and mesh comparison. Solid/dashed black curves denote the two plate loads; colored profiles compare reductions. The lowest row exposes normal error, mesh-sensitive transverse curvature and convergence relative to a discrete $72\times12$ reference. No exact continuum or high-derivative equilibrium claim is made.}\label{fig:boundary}\end{figure}

\section{Compression confirmation and observability}
\begin{table}[htbp]\centering\caption{New confirmation under the same white-noise observations, 16 physical conditions. All inverses return accepted finite estimates.}\label{tab:confirm}
\begin{tabular}{lrrr}\toprule
Method & $F_N$ RMSE (nN) & $F_T$ RMSE (nN) & Max. $|\Delta\mu|$\\\midrule
@@TABLE@@
\bottomrule\end{tabular}\end{table}
The compact lateral RMSE is @@ft@@ nN with paired bootstrap interval [@@ftlo@@,@@fthi@@] nN. The predeclared degradation criterion is $\mathrm{RMSE}_{compact}\le\mathrm{RMSE}_{grid}+\max(0.2\,\mathrm{RMSE}_{grid},0.05\,\mathrm{nN})$ separately for each force. It passes for both noisy and noiseless confirmation. This establishes adequacy of the selected polynomial field on the sampled conditions, not arbitrary-load transfer.

All 16 sampled plate Hessians have positive smallest eigenvalue after diagonal scaling. Their maximum slope is 0.106 and maximum membrane strain is $1.96\times10^{-5}$, below conservative diagnostic thresholds 0.3 and 0.01. Such thresholds delimit this numerical evidence rather than define a universal FvK validity theorem. Detector capture, saturation and sensitivity impose additional conditions, independent of the reduced compression pole. A separate finite-optics scan shows saturation and sensitivity collapse as load increases; it is not an experiment. Position/normal optical-derivative contributions and fixed-versus-material ray diagnostics are reported separately.

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{03_compression_and_confirmation.pdf}
\caption{Linear-only dimension choice and new confirmation. Error bars are paired physical-condition bootstrap intervals, not noise-repeat confidence intervals. Coefficients are frozen before nonlinear observations. The friction tolerance is evaluated after inversion and is never a known constraint.}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{04_regime_and_observability.pdf}
\caption{Observed plate slope and discrete-stability diagnostics on the confirmation set, with a separate $h=1$ $\mu$m detector envelope. Positive sampled Hessian eigenvalues do not certify all intervening loads; saturation and loss of sensitivity remain distinct limits.}\end{figure}

\section{Parameter mismatch: a deployment limitation}
Truth signals are fixed independent plate observations; only inverse parameters are changed. The primary protocol keeps the original calibration fixed per reference physical-force basis. When thickness or height is perturbed, a known load-coordinate transformation evaluates the same deployed correction; no test-truth calibration is regenerated. Strict geometry guards remain the default outside this explicit study.

One-factor scans use longitudinal laser errors $\pm5$ $\mu$m, transverse errors $\pm3$ $\mu$m, thickness $\pm5\%$, tip height $\pm10\%$ and detector roll $\pm1^\circ$, at five levels over four fixed truth states. The joint protocol draws 24 independent uniform perturbation vectors over these intervals and applies each to two fixed truths. Six combined perturbation/noise draws on four states follow; these are not pure-noise repetitions. A supplementary matched control fixes the first joint vector over four truths and adds six white-noise repetitions per truth (seed 20261130). Compact lateral RMSEs before/after noise are @@fixedclean@@/@@fixednoisy@@ nN; the 24 noisy samples are technical repeats.

Under joint noiseless mismatch the compact $F_T$ RMSE is @@jointft@@ nN, maximum $|\Delta\mu|$ is @@jointmu@@, and @@jointfailure@@\% of attempts are rejected or fail. Only @@jointpass@@\% of all attempts are accepted and satisfy $|\Delta\mu|<0.02$. Thus the proposed application tolerance does not hold throughout these parameter ranges. Detailed factor/condition tables identify the narrower tested combinations that pass. Stress cases with saturation or an out-of-surface ray remain in the ledger; missing estimates are not silently removed from an unconditional RMSE.

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{05_fixed_calibration_robustness.pdf}
\caption{Fixed-calibration one-factor and joint mismatch. The first five panels show maximum friction error over four fixed truths at each perturbation level. Joint points retain rejected finite estimates; failures without estimates remain counted in the tabulated failure rate. The dashed application tolerance is not generally achieved.}\end{figure}

\section{Continuous synthetic quasi-static wedge scans}
A scan coordinate from $-3$ to $3$ $\mu$m traverses $+15^\circ$, flat and $-15^\circ$ regions, with 0.15 $\mu$m tanh transition lengths. The prescribed surface-normal reaction is 70 nN and Coulomb friction coefficient 0.25. At 21 positions in each direction, an actual nonlinear $24\times8$ plate equilibrium supplies the clean signal. There are 42 solved nodes and no interpolated samples. All methods share that profile, contact law and measurement flow.

Three technical trajectories use time step 0.02 s, white-noise standard deviation $10^{-5}$ and independent Gaussian Fourier drift with $1/f$ power spectrum, RMS $3\times10^{-5}$, zero DC and low cutoff $1/(42\Delta t)$. Time labels specify the synthetic noise process; mechanical equilibria remain quasi-static and there is no dynamic feedback simulation. Trace and retrace are registered at identical positions. Forces are rotated to the surface tangent before loop halfwidth and midline are evaluated; raw laboratory lateral halfwidth is not identified with friction.

\begin{table}[htbp]\centering\caption{Same synthetic scan and measurement stream for all methods; 126 technical samples on 42 physical nodes.}\label{tab:scan}
\begin{tabular}{lrrr}\toprule Method & $F_N$ RMSE (nN) & $F_T$ RMSE (nN) & Max. $|\Delta\mu|$\\\midrule
@@SCANTABLE@@
\bottomrule\end{tabular}\end{table}
Compact and grid lateral RMSEs are @@scanft@@ and @@scangrid@@ nN. Independent trajectory-level summaries give a compact lateral-RMSE mean of 0.1375 nN and Student-$t$ 95\% interval [0.1157,0.1592] nN ($n=3$, two degrees of freedom), describing technical noise on this fixed profile rather than physical generalization.

Synthetic voltages follow an explicit nonsingular $2\times2$ electronics map and two offsets. The exported CSV contains voltages, time, position, direction and known surface angle, with truth in a separate file. It is processed by the actual experiment-analysis adapter, including row-wise angle and rejection logic. The inverse never reads the true force or friction coefficient. This validates the interface and numerical chain, not a measured friction loop.

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{06_synthetic_quasistatic_scan.pdf}
\caption{Synthetic quasi-static scan, laboratory force and position-registered friction loop. All methods use the same nonlinear plate nodes and white-plus-$1/f$ signal realization. Sloped-region normal projections are removed through contact-coordinate rotation before the friction halfwidth is interpreted.}\end{figure}

\section{Computational measurements}
Wall-clock distributions are measured on an Apple M5 with ten logical CPUs, macOS ARM64 and one requested numerical-library thread. Python, NumPy and SciPy versions, environment and tolerance records accompany the samples. No JIT compiler or solution-output cache is used. Each fast category has 50 valid timed calls per method. Five distinct $24\times8$ nonlinear plate solves start from zero rather than reading cached equilibria. File parsing, basis construction, process import, plate assembly and offline calibration are measured separately.

\begin{table}[htbp]\centering\caption{Measured serial timings in the imported Python process; observed P95 is not a worst-case guarantee.}\label{tab:time}
\begin{tabular}{lrrr}\toprule Method/category & $n$ & Median (ms) & P95 (ms)\\\midrule
@@TIMETABLE@@
\bottomrule\end{tabular}\end{table}
Plate forward median is @@fetime@@ s; compact static forward median is @@forward@@ ms, a forward-to-forward ratio of @@speed@@ at the stated model accuracy. No plate inversion is implemented, so an inverse-to-inverse speedup is not claimed. A cold-initial inverse clears the compliance cache and starts from $(N/100\,\mathrm{nN},\mu)=(0.7,0.2)$ in an imported process; a warm inverse uses the preceding recovered solution. Median compact warm-inverse rate is @@rate@@ calls/s. Polynomial storage reduction does not necessarily accelerate a Python implementation. Plate assembly and four-response zero-load calibration take @@assembly@@ and @@calibration@@ s; the original compact dimension search takes @@compress@@ s. Without a sampling deadline, worst-case latency and system integration, these measurements do not establish hard real-time control.

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{09_fixed_beam_drift.pdf}
\caption{Fixed laboratory-ray material-coordinate drift recovered from the new nonlinear plate states and compared with the reductions. The third panel uses a material-following ray as a counterfactual at the same force; its signal difference demonstrates why beam drift belongs in the total optical map.}\label{fig:drift}\end{figure}

\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{07_optics_and_derivatives.pdf}
\caption{Finite-current response and coupled geometry sensitivities. Independent adaptive integration checks the current formula; the plate/reduced comparison itself shares optical code. Four load directions are retained and position/normal derivative contributions are diagnostics of a single geometric map.}\end{figure}
\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{08_computation.pdf}
\caption{Measured medians and P95 of 50 serial calls in each category. Cold initialization includes compliance-file loading but excludes a separately measured fresh-process import. Hardware, thread requests, tolerances, offline costs and model accuracy accompany the timing evidence.}\end{figure}

\FloatBarrier
\section{Discussion and evidence gaps}
The compact displacement field preserves nominal cross-model accuracy with substantially fewer stored coefficients, but the benefit depends on external compliance information and parameter accuracy. The new confirmation contains only 16 conditions within a shared isotropic FvK family. Independent implementation is useful for detecting reduced-mechanics errors, while shared constitutive and optical assumptions limit the independence of the physical claim. Root smoothing does not provide a complete equilibrium proof, and near-tip high-order curvature remains mesh-sensitive. The observed parameter-mismatch failures should guide instrument calibration rather than be hidden by nominal RMSE.

The present candidate requires author information and further scientific review before any submission. Hardware evidence would require independently measured probe dimensions, material properties, lateral calibration, electronic calibration, beam and detector geometry, a traceable wedge profile, actual trace/retrace voltage records, measured drift and load-control/sampling characteristics. Crystal anisotropy, coatings, three-dimensional tip warping and contact uncertainty remain outside the model. A genuinely thermal claim additionally requires a heat/constraint mechanism and temperature-dependent mechanical evidence. No hardware data, arbitrary-rotation exact-shell solution, hard real-time control or specific-journal acceptance standard is claimed.

\section*{Reproducibility}
The experiment contract, frozen split and model hashes precede confirmation generation. Raw FE coefficients, noise streams, public voltage CSVs, failure ledgers, timing samples, editable figure sources and machine-readable metrics accompany the code. The lightweight command is \texttt{python stage4\_demo.py}; \texttt{--full} explicitly enables the complete study. Run \texttt{python -m pytest -q} and \texttt{python verify\_stage4.py} to recompute key evidence from saved states and measurements. Historical stages remain reproducible. All numerical results in this manuscript trace to \texttt{results/stage4/}; the reused optical envelope is identified in its source ledger.

\begingroup\small
\begin{thebibliography}{9}
\bibitem{cohen} Y. Cohen, A. Pandey, Y. Zhang, C. Maor, and M. Moshe, ``Curvature Potential Formulation for Thin Elastic Sheets,'' Phys. Rev. Lett. \textbf{137}, 188201 (2026), \href{https://doi.org/10.1103/kmfj-zd9v}{doi:10.1103/kmfj-zd9v}.
\bibitem{efrati} E. Efrati, E. Sharon, and R. Kupferman, ``Elastic theory of unconstrained non-Euclidean plates,'' J. Mech. Phys. Solids \textbf{57}, 762--775 (2009), \href{https://doi.org/10.1016/j.jmps.2008.12.004}{doi:10.1016/j.jmps.2008.12.004}.
\bibitem{ogletree} D. F. Ogletree, R. W. Carpick, and M. Salmeron, ``Calibration of frictional forces in atomic force microscopy,'' Rev. Sci. Instrum. \textbf{67}, 3298--3306 (1996), \href{https://doi.org/10.1063/1.1147411}{doi:10.1063/1.1147411}.
\bibitem{varenberg} M. Varenberg, I. Etsion, and G. Halperin, ``An improved wedge calibration method for lateral force in atomic force microscopy,'' Rev. Sci. Instrum. \textbf{74}, 3362--3367 (2003), \href{https://doi.org/10.1063/1.1584082}{doi:10.1063/1.1584082}.
\end{thebibliography}
\endgroup
\end{document}
'''
    for key,value in values.items():tex=tex.replace('@@'+key+'@@',value)
    tex=tex.replace('@@TABLE@@',table).replace('@@SCANTABLE@@',scantable).replace('@@TIMETABLE@@','\n'.join(timingtable))
    if '@@' in tex:raise ValueError('Unfilled manuscript token')
    images=ROOT/'manuscript/images_stage4';images.mkdir(exist_ok=True)
    for p in (ROOT/'figures/stage4').glob('*.pdf'):shutil.copy2(p,images/p.name)
    (ROOT/'manuscript/main.tex').write_text(tex)
    # Every claimed result -> exact evidence path; narrative constants are
    # frozen design values rather than inferred experimental measurements.
    write_json(RES/'manuscript_claim_sources.json',dict(confirmation='confirmation_metrics.json',uncertainty='confirmation_bootstrap.json',
        compression='compression_selection.json',boundary=['boundary_plate_fields.csv','boundary_mesh_convergence.csv','boundary_working_ranges.json'],
        mismatch=['robustness_metrics.json','robustness_factor_metrics.json','noise_control_metrics.json','noise_control_protocol.json'],scan=['scan_metrics.json','scan_trajectory_uncertainty.json','synthetic_scan_loops.csv'],
        timings=['timing_summary.json','timing_samples.csv'],design='frozen_design.json',literature='verified_references.json',
        drift='fixed_beam_drift.csv',external_reused_optics=dict(file='results/stage3/finite_small_spot_sensitivity_envelope.csv',sha256=sha(ROOT/'results/stage3/finite_small_spot_sensitivity_envelope.csv'))))


if __name__=='__main__':write_reports()
