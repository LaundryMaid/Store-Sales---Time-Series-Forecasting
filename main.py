"""
商店销售时间序列预测
基于 Corporación Favorita 数据集，使用 LightGBM 预测各商店各产品类别的销售情况。
数据来源: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
"""

# 先把要用的库都 import 进来
import re
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 这里踩过坑：不设 Agg 的话 plt.show() 在 PyCharm 里会报 tostring_rgb 错误
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from lightgbm import LGBMRegressor

# 一些常用的常量，放最上面方便改
DATA_DIR = './data'
# 33 个产品类别，照着比赛数据抄的
FAMILIES = [
    'AUTOMOTIVE', 'BABY CARE', 'BEAUTY', 'BEVERAGES', 'BOOKS',
    'BREAD/BAKERY', 'CELEBRATION', 'CLEANING', 'DAIRY', 'DELI', 'EGGS',
    'FROZEN FOODS', 'GROCERY I', 'GROCERY II', 'HARDWARE',
    'HOME AND KITCHEN I', 'HOME AND KITCHEN II', 'HOME APPLIANCES',
    'HOME CARE', 'LADIESWEAR', 'LAWN AND GARDEN', 'LINGERIE',
    'LIQUOR,WINE,BEER', 'MAGAZINES', 'MEATS', 'PERSONAL CARE',
    'PET SUPPLIES', 'PLAYERS AND ELECTRONICS', 'POULTRY',
    'PREPARED FOODS', 'PRODUCE', 'SCHOOL AND OFFICE SUPPLIES', 'SEAFOOD'
]
VAL_SIZE = 864  # 验证集大小：54 家店 × 16 天 = 864
# 星期几的映射，后面给特征用
WEEKDAY_MAP = {d: i + 1 for i, d in enumerate(
    ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])}


def family_filename(family):
    """产品类别转成文件名，斜杠要去掉不然存不了 csv"""
    return family.replace('/', '')


def load_csv(name):
    """读 csv 的小封装，省得每次写一长串路径"""
    return pd.read_csv(f'{DATA_DIR}/{name}.csv')


# ==================== 1. EDA ====================

def eda():
    """EDA：先看看数据长啥样，再画两张图看看趋势"""
    train = load_csv('train')
    test = load_csv('test')

    # 看下基本信息和有没有缺失值
    print(train.info())
    print(train.isna().any())

    # 数一数有多少家店、多少个品类、多少天
    n_stores = train['store_nbr'].nunique()
    n_families = train['family'].nunique()
    print(f"商店: {n_stores}, 产品类别: {n_families}, "
          f"训练日期数: {len(train) // (n_stores * n_families)}, "
          f"测试日期数: {len(test) // (n_stores * n_families)}")
    print(f"训练日期: {train['date'].iloc[0]} ~ {train['date'].iloc[-1]}")
    print(f"测试日期: {test['date'].iloc[0]} ~ {test['date'].iloc[-1]}")

    # 把 date 转成时间格式，方便后面按年月聚合
    train['date'] = pd.to_datetime(train['date'])
    train['year'], train['month'] = train['date'].dt.year, train['date'].dt.month

    # 第一张图：每个产品类别的月度销售趋势（按年分色）
    monthly = train.groupby(['family', 'year', 'month'])['sales'].sum().reset_index()
    # 最后一个月数据不完整，画出来会很难看，先设成 NaN
    monthly.loc[monthly.groupby('family').tail(1).index, 'sales'] = np.nan

    g = sns.FacetGrid(monthly, col='family', hue='year', sharey=False,
                      height=3.5, col_wrap=3, palette='rocket_r')
    g.map(sns.lineplot, 'month', 'sales')
    g.add_legend().set(xlim=(1, 12), ylim=(0, None), xticks=range(1, 13))
    plt.savefig(f'{DATA_DIR}/product_monthly_sales.png', bbox_inches='tight')
    plt.close()

    # 第二张图：所有品类的总销售额月度趋势
    total = train.groupby(['year', 'month'])['sales'].sum().reset_index()
    total.loc[total.index[-1], 'sales'] = np.nan  # 同样去掉最后一个月

    ax = sns.lineplot(x='month', y='sales', hue='year', palette='rocket_r', data=total)
    ax.set(xlim=(1, 12), ylim=(0, None), xticks=range(1, 13))
    plt.savefig(f'{DATA_DIR}/total_monthly_sales.png', bbox_inches='tight')
    plt.close()
    print('已保存 EDA 图表')


# ==================== 2. 特征工程 ====================

def onehotencode(df, columns):
    """独热编码，对 columns 里每一列做 get_dummies 再拼起来"""
    frames = [pd.get_dummies(df[c], prefix=c) for c in columns]
    return pd.concat(frames, axis=1)


def build_independant_df():
    """独立数据集：只跟日期有关的特征，跟商店和品类没关系"""
    train = load_csv('train')
    test = load_csv('test')

    # 借 1 号店的数据当骨架，按日期聚合，然后把训练集和测试集拼一起
    # 其实用哪家店都行，主要是为了拿到完整的日期序列
    df = pd.concat([
        train[train['store_nbr'] == 1].groupby('date').sum(numeric_only=True).drop(columns=['sales']),
        test[test['store_nbr'] == 1].groupby('date').sum(numeric_only=True)
    ]).reset_index()

    # 发薪日：厄瓜多尔每月 1 号和 15 号发工资，1 号前一天也要标记一下
    df['Payday'] = 0
    df.loc[df['date'].str.endswith('-15'), 'Payday'] = 1
    prev_of_first = df.index[df['date'].str.endswith('-01')] - 1
    df.loc[prev_of_first[prev_of_first >= 0], 'Payday'] = 1
    df = df.iloc[:-1]  # 最后一行砍掉，不然后面发薪日循环会越界

    # 算一下距离上次发薪日过了几天，用循环写比较好懂
    payday_scale, count = [], 0
    for is_payday in df['Payday']:
        count = 0 if is_payday == 1 else count + 1
        payday_scale.append(count)
    df['Payday_Scale'] = payday_scale

    # 没用的列丢掉，date 转成时间类型
    df.drop(columns=['id'], inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    # 从日期里拆出星期几、第几天、几月、哪年这些信息
    df['DayOfTheWeek'] = df['date'].dt.day_name()
    df['DayOfTheYear'] = df['date'].dt.dayofyear
    df['MonthOfTheYear'] = df['date'].dt.month_name()
    df['Year'] = df['date'].dt.year
    # 星期几用数字表示，方便模型理解
    df['dayoftheweek_scale'] = df['DayOfTheWeek'].map(WEEKDAY_MAP)

    # 星期、月份、年份都做独热编码
    ohe = onehotencode(df, ['DayOfTheWeek', 'MonthOfTheYear', 'Year'])
    df = pd.concat([df, ohe], axis=1).drop(columns=['store_nbr', 'DayOfTheWeek', 'onpromotion'])
    return df


def build_holiday_features(df):
    """把假日信息合并进来，国家/州/市三级，国家级优先级最高"""
    holidays = load_csv('holidays_events')
    # transferred=True 表示假日被挪到别的日子了，这种的要排除掉
    holidays = holidays[holidays['transferred'] == False].copy()
    holidays['holiday_type'] = holidays['type']
    holidays = holidays.drop(columns=['transferred', 'description', 'type'])

    # 国家级假日，按 date 去重避免重复 merge
    nat = holidays[holidays['locale'] == 'National'][['date', 'holiday_type']]
    nat = nat.rename(columns={'holiday_type': 'nat_type'}).drop_duplicates(subset='date')
    df = df.merge(nat, how='left', on='date')

    # 州级假日，要按 date 和 state 一起匹配
    reg = holidays[holidays['locale'] == 'Regional'][['date', 'locale_name', 'holiday_type']]
    reg = reg.rename(columns={'locale_name': 'state', 'holiday_type': 'reg_type'})
    df = df.merge(reg, how='left', on=['date', 'state'])

    # 市级假日，按 date 和 city 匹配
    loc = holidays[holidays['locale'] == 'Local'][['date', 'locale_name', 'holiday_type']]
    loc = loc.rename(columns={'locale_name': 'city', 'holiday_type': 'loc_type'})
    loc = loc.drop(index=265)  # 第 265 行有问题，手动删掉
    df = df.merge(loc, how='left', on=['date', 'city'])

    # 三个级别合并成一个字段，国家 > 州 > 城市的优先级
    df['holiday_type'] = df['nat_type'].combine_first(df['reg_type']).combine_first(df['loc_type'])
    df = df.drop(columns=['nat_type', 'reg_type', 'loc_type'])
    return df


# 厄瓜多尔各城市的地理信息：海拔、人口、面积
# 数据是网上查的，可能不太准，先用着
CITY_INFO = {
    'Quito':        (2850, 2000000, 372),   'Santo Domingo': (550, 460000, 60),
    'Cayambe':      (2830, 40000, 378),     'Latacunga':     (2860, 100000, 370),
    'Riobamba':     (2754, 157000, 59),     'Ibarra':        (2225, 150000, 242),
    'Guaranda':     (2668, 35000, 520),     'Puyo':          (950, 40000, 88),
    'Ambato':       (2577, 350000, 47),     'Guayaquil':     (0, 2750000, 345),
    'Salinas':      (0, 50000, 27),         'Daule':         (0, 130000, 475),
    'Babahoyo':     (0, 105000, 175),       'Quevedo':       (75, 200000, 300),
    'Playas':       (0, 40000, 280),        'Libertad':      (36, 105000, 28),
    'Cuenca':       (2560, 445000, 71),     'Loja':          (2060, 200000, 44),
    'Machala':      (0, 260000, 67),        'Esmeraldas':    (15, 200000, 70),
    'Manta':        (0, 240000, 60),        'El Carmen':     (250, 120000, 1250),
}


def categorize(series, bins):
    """把连续值按 bins 分成几档，返回 0,1,2... 的类别号"""
    # 前后各加个无穷大，保证所有值都能落进去
    return pd.cut(series, bins=[-np.inf] + bins + [np.inf], labels=False, right=False)


def build_location_features(df):
    """把商店所在城市的地理信息拼进来"""
    stores = load_csv('stores').copy()
    # 元组里依次是 海拔、人口、面积
    stores['City_Elevation'] = stores['city'].map(lambda c: CITY_INFO[c][0])
    stores['City_Population'] = stores['city'].map(lambda c: CITY_INFO[c][1])
    stores['City_Size'] = stores['city'].map(lambda c: CITY_INFO[c][2])
    # 人口密度 = 人口 / 面积
    stores['City_Density'] = stores['City_Population'] / stores['City_Size']

    # 把海拔、人口、面积、密度都分个档，模型对类别更敏感
    stores['City_Elevation_Category'] = categorize(stores['City_Elevation'], [200, 700, 1500, 2300])
    stores['City_Population_Category'] = categorize(stores['City_Population'], [60000, 160000, 280000])
    stores['City_Size_Category'] = categorize(stores['City_Size'], [150, 325, 1000])
    stores['City_Density_Category'] = categorize(stores['City_Density'], [150, 325, 1000, 3000, 7000])

    # 只要这几列，按 store_nbr 关联回主表
    city_cols = ['store_nbr', 'City_Elevation_Category', 'City_Population_Category',
                 'City_Size_Category', 'City_Density_Category', 'City_Density']
    df = df.merge(stores[city_cols], how='left', on='store_nbr')
    df = df.drop(columns=['city', 'state'])  # 原始的文本城市名和州名就不需要了
    return df


def build_all_stores_df():
    """所有商店的数据集：假日 + 位置 + 商店是否关门"""
    train = load_csv('train')
    test = load_csv('test')
    stores = load_csv('stores')
    transactions = load_csv('transactions')

    # 这里用 AUTOMOTIVE 当模板，因为它每个店每天都有，能拼出完整的 日期×商店 组合
    # 其实随便挑一个品类都行，AUTOMOTIVE 顺眼就它了
    df = pd.concat([
        train[train['family'] == 'AUTOMOTIVE'].drop(columns=['sales']),
        test[test['family'] == 'AUTOMOTIVE']
    ])
    df = df.merge(stores, how='left', on='store_nbr').drop(columns=['id', 'family', 'onpromotion'])

    df = build_holiday_features(df)
    df = build_location_features(df)

    # 通过交易量判断商店有没有关门：交易量=0 就是没开门
    df = df.merge(transactions, how='left', on=['date', 'store_nbr'])
    df['transactions'] = df['transactions'].fillna(0)  # 没有交易记录就当 0
    df['store_closed'] = (df['transactions'] == 0).astype(int)
    df.loc[df.index[-VAL_SIZE:], 'store_closed'] = 0  # 测试集默认当作营业的
    df = df.drop(columns=['transactions'])

    # isholiday：当天有没有假日，0 或 1
    df['isholiday'] = (~df['holiday_type'].isna()).astype(int)
    # 这些分类变量都做独热编码
    ohe_cols = ['store_nbr', 'type', 'cluster', 'holiday_type',
                'City_Elevation_Category', 'City_Population_Category',
                'City_Density_Category', 'City_Size_Category']
    df = pd.concat([df, onehotencode(df, ohe_cols)], axis=1)
    df = df.drop(columns=['type', 'cluster', 'holiday_type'])  # 原始列删掉，留独热的就行
    return df


def build_product_df(family, independant_df, all_stores_df):
    """把某个品类的销售数据和上面两组特征拼起来，做成完整的训练表"""
    train = load_csv('train')
    test = load_csv('test')
    # date 统一转成时间类型，不然后面 merge 会出问题
    train['date'] = pd.to_datetime(train['date'])
    test['date'] = pd.to_datetime(test['date'])
    independant_df['date'] = pd.to_datetime(independant_df['date'])
    all_stores_df['date'] = pd.to_datetime(all_stores_df['date'])

    # 销售额取 log，让分布没那么偏；测试集没 sales，先填 NaN
    mp_train = train[train['family'] == family].copy()
    mp_test = test[test['family'] == family].copy()
    mp_train['sales'] = np.log1p(mp_train['sales'])
    mp_test['sales'] = np.nan

    # 训练集和测试集上下拼起来，这样特征工程一次搞定
    df = pd.concat([mp_train, mp_test]).reset_index(drop=True)
    df['date'] = pd.to_datetime(df['date'])

    # 把独立特征和商店特征都 left join 进来
    df = df.merge(independant_df, how='left', on='date')
    df = df.merge(all_stores_df, how='left', on=['date', 'store_nbr'])

    # 2016-04-16 厄瓜多尔地震了，对销售影响挺大，单独标记一下
    eq_day = pd.to_datetime('2016-04-16')
    df['earthquake_day'] = (df['date'] == eq_day).astype(int)
    # 地震后大概一个月销量都会受影响
    df['earthquake_impact'] = df['date'].between(pd.to_datetime('2016-04-17'), pd.to_datetime('2016-05-15')).astype(int)

    # 开学季：每年 9 月中到 10 月中，文具和日用品卖得好
    school_dates = [(pd.to_datetime(f'{y}-09-16'), pd.to_datetime(f'{y}-10-14')) for y in range(2014, 2018)]
    df['school_preparation'] = df['date'].apply(
        lambda d: any(s <= d <= e for s, e in school_dates)
    ).astype(int)

    # family 和 MonthOfTheYear 留着没用，删掉
    df = df.drop(columns=['family', 'MonthOfTheYear'])
    return df


def build_all_product_datasets(independant_df, all_stores_df):
    """给所有 33 个品类都跑一遍特征工程，存成 csv"""
    for family in FAMILIES:
        df = build_product_df(family, independant_df, all_stores_df)
        name = family_filename(family)
        df.to_csv(f'{DATA_DIR}/{name}.csv', index=False)
        print(f'完成 {name} 的特征构建')


# ==================== 3. 建模与评估 ====================

def rmsle(predictions, actuals):
    """算 RMSLE（对数均方根误差），比赛就是用这个评分的"""
    # 先对预测值和真实值都做 log1p，再算差的平方平均开根号
    log_diff = np.abs(np.log1p(predictions) - np.log1p(actuals))
    return round(float(np.sqrt(np.mean(log_diff ** 2))), 3)


def split_train_test(df, validation=True):
    """切训练集和测试集，顺便做归一化"""
    # validation=True 表示是验证模式，要把最后 864 行（测试集）先拿掉
    if validation:
        df = df.iloc[:-VAL_SIZE]

    y = df.pop('sales')  # sales 是标签，单独拿出来
    X = df.drop(columns=['date'])

    # 归一化到 0~1，LightGBM 用不用都行，但加上更稳
    X_scaled = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns)
    # 前 -864 行训练，后 864 行测试/验证
    return X_scaled.iloc[:-VAL_SIZE], y.iloc[:-VAL_SIZE], X_scaled.iloc[-VAL_SIZE:], y.iloc[-VAL_SIZE:]


def train_predict(train_X, train_y, test_X):
    """用 LightGBM 训练然后预测"""
    # 这些参数是试出来的，调过几轮，这组效果最好
    model = LGBMRegressor(
        colsample_bytree=0.7, learning_rate=0.055, min_child_samples=10,
        num_leaves=19, objective='regression', n_estimators=1000,
        n_jobs=4, random_state=337
    )
    model.fit(train_X, train_y)
    return model.predict(test_X).round(2).tolist()


def run_validation():
    """跑一遍验证，看看 RMSLE 能拿多少分"""
    preds, truths = [], []
    for family in FAMILIES:
        name = family_filename(family)
        print(f'Evaluating {name}...')
        df = load_csv(name)
        train_X, train_y, test_X, test_y = split_train_test(df, validation=True)

        if family == 'BOOKS':
            # BOOKS 这个品类销量特别少，模型学不出来，直接用 log(1)=0 兜底
            # 0.693 大概就是 log(2)，反正比乱猜强
            preds.append([0.693] * len(test_y))
        else:
            preds.append(train_predict(train_X, train_y, test_X))
        truths.append(test_y.tolist())

    # 把所有品类的预测值和真实值拉平成一维，算总体 RMSLE
    flat_preds = [p for sub in preds for p in sub]
    flat_truths = [t for sub in truths for t in sub]
    return flat_preds, flat_truths


def run_submission():
    """生成提交用的预测结果"""
    preds_by_family = []
    for family in FAMILIES:
        name = family_filename(family)
        print(f'Evaluating {name}...')
        df = load_csv(name)

        if family == 'BOOKS':
            preds_by_family.append([0.693] * VAL_SIZE)
        else:
            train_X, train_y, test_X, _ = split_train_test(df, validation=False)
            preds_by_family.append(train_predict(train_X, train_y, test_X))

    # 提交格式要求按 [第1天的33个品类, 第2天的33个品类, ...] 排列
    # 现在 preds_by_family 是按品类分的，得重排一下
    restructured = [preds_by_family[z][y] for y in range(VAL_SIZE) for z in range(len(FAMILIES))]
    # 之前训练时对 sales 取了 log1p，这里要 expm1 还原回去
    return np.expm1(restructured) - 1


# ==================== 4. 主流程 ====================

def main():
    # 设个随机种子，保证每次跑结果一样
    random.seed(100)
    # 链式赋值的警告先关掉，我知道自己在干嘛
    pd.options.mode.chained_assignment = None

    # 第 1 步：EDA，看看数据和图表
    eda()

    # 第 2 步：建特征
    # 先建两组基础特征，再给每个品类拼一张完整的表
    independant_df = build_independant_df()
    all_stores_df = build_all_stores_df()
    build_all_product_datasets(independant_df, all_stores_df)

    # 第 3 步：在训练集最后 16 天上验证一下效果
    preds, truths = run_validation()
    print(f'Validation RMSLE Score: {rmsle(preds, truths)}')

    # 第 4 步：用全部训练数据预测测试集，生成提交文件
    sample_submission = load_csv('sample_submission')
    sample_submission['sales'] = np.clip(run_submission(), 0, None)  # 负数预测没意义，clip 到 0
    sample_submission.to_csv(f'{DATA_DIR}/submission.csv', index=False)
    print('提交文件已保存至 ./data/submission.csv')


if __name__ == '__main__':
    main()
