# 2025 美赛 C 题修订版

终稿为 2025C题-修订版.pdf。LaTeX 主文件为编程交付/paper_results.tex，逐代表团附表为编程交付/forecast_lookup.tex。

## 修订内容

- 同口径比较四种模型。每种模型使用相同赛程、参赛名单、离散程度及模拟次数，并以往届数据单独拟合首牌校准参数。
- 交叉比较两种名单与两种项目组合，报告 208 个代表团的条件预测。对强队另外检验两种逐届调整区间的方式。
- 使用历史首牌发生率的低值、均值和高值检验 2028 年首牌数量，并保留原模型作为对照。
- 按来源核对 2008 和 2012 年美国女排的主教练，解释三个教练投资情景的适用条件。
- 将逐届配对评分、项目重配的奖牌变化分解、女排赛前对照轨迹及逐一剔除对照队的结果绘成三张图。

## 复算本次新增分析

在压缩包解压后的项目根目录运行：

    python -B 编程交付/validation/revision/revision_checks.py
    python -B 编程交付/validation/revision/make_revision_tables.py
    python -B 编程交付/validation/revision/decision_figures.py

第一条命令默认使用每情景 10,000 次模拟。它以归档的滚动离散参数、比赛数据和首牌校准设定为起点，复算新表，并检查参照预测与原归档吻合。新增结果在编程交付/validation/revision，生成的 LaTeX 表格在编程交付/revision_tables。新增分析在 Python 3.14.6、NumPy 2.4.6、SciPy 1.18.0、scikit-learn 1.9.0 下复核。PDF 使用 MiKTeX 的 pdfLaTeX 编译并逐页检查。

第三条命令读取前面的回测与情景结果，并从官方运动员表复算女排匹配分析。输出四个 CSV 和三张 PDF 图。女排敏感性检验依次剔除原来选中的一支对照队，再按原规则从剩余候选中选出五支对照队。

## 环境

已验证环境为 Windows、Python 3.11.9、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.9.1、Matplotlib 3.11.2、TeX Live 2026 和 Poppler 26.11.0。用于逐像素核验的 `pdftoppm` 与用于编译的 `pdflatex` 应在 PATH 中。复现数值和字体外观时优先使用相同版本。

```powershell
python -m pip install numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 matplotlib==3.11.2
```

## 复现

解压整个压缩包，从解压后的目录执行以下命令。脚本直接使用包内文件。

```powershell
python -B 编程交付/verify_delivery.py
python -B 编程交付/validation/m_forecast/audit_forecast.py
python -B 编程交付/validation/rolling/audit_rolling.py
python -B 编程交付/validation/test_forecast_cutoff.py
python -B 编程交付/validation/challenger/compare_first_calibration.py
python -B 编程交付/validation/robustness/validate_robustness.py
python -B 编程交付/validation/m_independent/audit_decision_metrics.py
python -B 编程交付/validation/m_model/compare_point_summaries.py
```

首个命令在临时目录复算并核对 15 张结果表、6 张基础图和模拟元数据。基准种子为 2025，每次模拟 10,000 届。基准覆盖 208 个代表团代码和 65 个首牌候选，并分配 329 枚金牌、1,044 枚奖牌。其余命令核对逐代表团交付、六届滚动指标、未来信息屏蔽、首牌与区间诊断、情景稳健性，以及 CRPS 对比。

## 重新编译论文

从解压后的目录执行：

```powershell
Set-Location 编程交付
python -B prepare_paper_results.py --forecast-lookup-only
pdflatex -halt-on-error -interaction=nonstopmode paper_results.tex
pdflatex -halt-on-error -interaction=nonstopmode paper_results.tex
```

所有论文插图均已包含。若要重新生成数值图，可在 `编程交付` 运行 `python -B plot_paper_figures.py` 和 `python -B validation/m_model/plot_skill_comparison.py`。不加参数的 `prepare_paper_results.py` 还会复算八个随机种子的敏感性。

## 文件

- `题目` 保存官方题面和五份原始 CSV。
- `模型` 保存模型、运行入口和依赖。
- `output/adaptive_model` 保存最终模型结果。逐代表团预测在 `forecast_2028.csv`。
- `编程交付/validation` 保存最新的核验脚本与结果。
- `编程交付/paper_figures` 保存编译所需的图和插画。

