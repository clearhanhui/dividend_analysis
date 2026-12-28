# dividend_analysis

红利 ETF 投资策略分析与每日信号看板，可独立运行，并通过 GitHub Actions 每个交易日自动更新、发布到 GitHub Pages。

- GitHub Pages 看板：<https://clearhanhui.github.io/dividend_analysis/>
- 仓库：<https://github.com/clearhanhui/dividend_analysis>

## 包含内容

1. **三年组合回测**：`511260 50% + 515450 25% + 513650 25%`，月末再平衡，单边成本 4.5bp，输出累计收益、年化收益、波动、夏普、最大回撤、Calmar 与净值曲线。
2. **红利 / 标普500 强弱曲线**：默认红利候选 `515450`，可切换 `512890`、`515080`；比值 = 红利累计收益 / 标普500累计收益（比值上行代表红利相对走强）。含 252 日均值 ±1σ / ±2σ 通道、MA10、Z 分数、区间位置、多周期强弱与 60 日年化相对波动。
3. **MA60 偏离度策略信号**：对 `515450`、`512890`、`515080` 计算 `MA60` 与偏离度 `dev = close / MA60 - 1`。规则为 `dev ≤ -5%` 买入满仓、`dev ≥ +7%` 卖出清仓、中间维持原仓位；T 日收盘出信号，T+1 开盘执行，初始空仓，单边成本 4.5bp，策略占组合 50%。
4. **本地单文件 HTML 看板**：`outputs/index.html`（GitHub Pages 首页）与 `outputs/daily_dashboard.html`，CSS / JS / 数据全部内联，不依赖外部网络资源。默认显示最近 1 年，可切换近 3 年 / 全部并拖动时间轴。

## 目录结构

```text
dividend_analysis/
├── run.py                  # CLI：backtest / ratio / signal / daily / all
├── settings.py             # 权重、候选代码、窗口、成本、策略参数
├── price_data.py           # 行情缓存、校验、过期回退
├── tencent_data.py         # 腾讯前复权日线抓取（项目内置，无外部包依赖）
├── portfolio_bt.py         # 组合回测引擎与指标
├── strength_ratio.py       # 红利/标普500强弱比值与波动通道
├── ma_dev.py               # MA60 偏离度滞回信号
├── market_calendar.py      # A 股交易日历缓存（akshare 可选，失败回退工作日）
├── charts.py               # 回测、强弱、MA60 信号图
├── reports.py              # Markdown 报告
├── dashboard.py            # 看板 payload 与 HTML 生成
├── dashboard_template.html # 看板模板
├── tests/                  # 合成数据单测
├── data/                   # 前复权日线缓存 + 交易日历 + meta.json
├── outputs/                # 本地运行产物（已 gitignore）
└── .github/workflows/daily.yml  # 每日更新 + GitHub Pages 部署
```

## 本地运行

需要 Python 3.10+。

```bash
cd dividend_analysis
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py daily
```

常用命令：

```bash
# 刷新行情，更新回测、三候选强弱/MA60、HTML 看板与全部缓存
python run.py all

# 每日更新入口（定时任务 / GitHub Actions 使用）
python run.py daily

# 只读本地缓存，不联网
python run.py daily --offline

# 分别运行
python run.py backtest --offline
python run.py ratio --offline
python run.py signal --offline

# 测试
pip install -r requirements-dev.txt
pytest -q
```

运行后打开 `outputs/index.html` 即可查看看板。

## GitHub Actions 与 GitHub Pages

工作流位于 `.github/workflows/daily.yml`：

- **定时触发**：周一至周五 `13:05 UTC`，即北京时间 **21:05**（GitHub Actions 的 cron 可能会因队列延迟几分钟触发）。
- **手动触发**：在 Actions 页面选择 `Daily Update & Deploy GitHub Pages` → `Run workflow`。
- **推送触发**：推送到 `main` 分支时也会运行一次并发布。
- **流程**：安装依赖 → 运行测试 → `python run.py daily` 刷新行情并生成 `outputs/index.html` → 上传 `outputs/` → 部署到 GitHub Pages。
- 首次发布前需一次性开启 Pages：进入 `Settings → Pages → Build and deployment → Source`，选择 **GitHub Actions**。未开启时工作流仍会完成行情刷新、指标计算和测试，只跳过发布步骤；开启后重新运行工作流（或等待下一次定时触发）即可上线。
- 若未开启 Pages，可在 Actions 页面选择 `Daily Update & Deploy GitHub Pages` → `Run workflow` 手动触发发布。
- `data/` 中的缓存会随仓库提交，用于断网 / 数据源异常时回退；每次运行会重新抓取前复权日线，避免复权口径漂移。

## 数据与口径

- 行情：腾讯前复权日线（含分红再投资），缓存于 `data/{code}_price.csv`。
- 组合回测：月末最后一个交易日再平衡回 `50/25/25`，年化收益按自然日 CAGR，年化波动 = 日收益标准差 × √252，夏普 =（年化收益 − 1.7%）/ 年化波动。
- 强弱比值：以所选区间起点归一为 `1.000`；252 日滚动均值 ±1σ / ±2σ 使用样本标准差（ddof=1），Z =（比值 − 均值）/ σ。
- MA60 偏离度：`MA60 = 最近 60 个交易日收盘价算术平均`，`dev = close / MA60 − 1`；状态机为初始空仓、`dev ≤ -5%` 满仓、`dev ≥ +7%` 清仓、中间维持。
- `run_daily.bat` 为 Windows 本地可选入口；主定时任务由 GitHub Actions 承担。
- 仅供参考与规则展示，不构成投资建议。