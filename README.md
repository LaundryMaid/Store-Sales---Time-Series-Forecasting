# 商店销售时间序列预测

基于 LightGBM 的零售销量预测项目，针对厄瓜多尔零售商 Corporación Favorita 的 54 家门店、33 个品类预测未来 16 天销量，辅助门店备货与运营决策。

## 项目背景

Kaggle 竞赛 [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) 项目，基于 2013-2017 年历史销售数据预测未来销量。

## 技术栈

Python · Pandas · LightGBM · 时间序列特征工程

## 核心特性

- **EDA 探索**：分析 300 万条历史销售数据，按品类/年月聚合输出销售趋势可视化
- **特征工程**：时间拆解（星期/月份/年份）、业务事件标记（发薪日/地震影响窗口/开学季）、三级假日合并、城市消费力分级、门店开关店识别
- **分品类独立建模**：为 33 个品类分别训练 LightGBM 模型，适配品类间销量量级差异
- **业务兜底处理**：长尾品类（BOOKS）固定值兜底，预测结果负值截断

## 运行方式

1. 从 [Kaggle 竞赛页面](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/overview) 下载数据，放入 `data/` 目录
2. 安装依赖：

```bash
pip install pandas numpy matplotlib seaborn lightgbm scikit-learn
```

3. 运行主程序：

```bash
python main.py
```

程序将依次完成 EDA 可视化、33 个品类的特征工程、模型训练与验证、最终生成 `data/submission.csv` 提交文件。

## 数据来源

数据来自 Kaggle 竞赛，因文件较大（train.csv 116MB）未上传至仓库，请从以下地址下载：

https://www.kaggle.com/competitions/store-sales-time-series-forecasting/overview

所需数据文件：
- `train.csv`：历史销售记录（训练集）
- `test.csv`：待预测的 16 天数据
- `stores.csv`：门店信息
- `holidays_events.csv`：假日事件
- `transactions.csv`：每日交易量
- `sample_submission.csv`：提交格式模板（也可从竞赛页面下载）

## 评估指标

RMSLE（对数均方根误差），验证集得分 **0.189**。

## 结果展示

仓库保留了以下结果文件供参考（位于 `data/` 目录）：

- `product_monthly_sales.png`：33 个品类的月度销售趋势图
- `total_monthly_sales.png`：总销售额月度趋势图
- `submission.csv`：最终预测结果（28512 条预测）

其余原始数据文件和特征工程中间产物（33 个品类 CSV）因体积较大未上传，运行 `main.py` 可重新生成。
