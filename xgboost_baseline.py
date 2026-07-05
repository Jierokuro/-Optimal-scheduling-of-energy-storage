"""
Sklearn GradientBoosting 基线：根据边界条件预测节点电价 A
（纯sklearn实现，无需LightGBM/XGBoost）
"""
import math

import pandas as pd
import numpy as np
import os
import xgboost as xgb

from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==================== 路径配置 ====================
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 数据目录（请根据实际下载的数据位置修改）
data_dir = os.path.join(current_dir, 'data/raw')
train_feature_path = os.path.join(data_dir, 'train', 'mengxi_boundary_anon_filtered.csv')
train_label_path = os.path.join(data_dir, 'train', 'mengxi_node_price_selected.csv')
test_feature_path = os.path.join(data_dir, 'test', 'test_in_feature_ori.csv')
train_dateType_path = os.path.join(data_dir,'train','dateType2025.xlsx')
test_dateType_path = os.path.join(data_dir,'test','dateType2026.xlsx')
weather_feature_path = os.path.join(data_dir,'all_forecast_hourly.csv')


# 输出目录
output_dir = os.path.join(current_dir, 'output')
os.makedirs(output_dir, exist_ok=True)
output_price_path = os.path.join(output_dir, 'xgboost_baseline_output.csv')
output1_price_path = os.path.join(output_dir, 'xgboost_baseline_output1.csv')
output_power_path = os.path.join(output_dir, 'output.csv')  # 最终提交文件

# 边界条件特征列（与测试集对齐，仅使用预测值列）
#feature_cols = [ '联络线预测值','光伏预测值',
 #              '系统负荷实际值', '风光总加实际值', '联络线实际值','水电实际值','风电实际值','光伏实际值','非市场化机组实际值',
 #               '系统负荷误差', '风光总加误差','风电误差','光伏误差','非市场化机组误差'
  #             ]

#feature_cols = ['竞价空间','type','光伏预测值','风电预测值','ghi','sp','t2m','tcc','tp','u100','v100']
#feature_cols = ['系统负荷预测值', '风光总加预测值', '联络线预测值','风电预测值', '光伏预测值', '水电预测值', '非市场化机组预测值'
bound_feature = ['系统负荷预测值', '风光总加预测值', '联络线预测值','风电预测值', '光伏预测值', '水电预测值', '非市场化机组预测值',
                 '竞价空间','net_load','新能源占比']
weather_feature = ['ghi','sp','t2m','tcc','tp','u100','v100','ws100','wind_power_potential',
                   'hdd','ghi_diff']
#lag_feature = []
time_feature = ['month_sin','month_cos','type','weekday_sin','weekday_cos','hour_sin','hour_cos','minute_sin','minute_cos']


target_col = 'A'


# 添加时间特征和日类型
def add_time_features(df):
    df = df.copy()
    df['hour'] = df['times'].dt.hour
    #df['minute'] = df['times'].dt.minute

    df['dayofweek'] = df['times'].dt.dayofweek
    df['month'] = df['times'].dt.month
    # --- 3. 月与季节（捕捉年度供需格局）---
    # 周期编码
    month_angle = 2 * np.pi * df['month'] / 12
    df['month_sin'] = np.sin(month_angle)
    df['month_cos'] = np.cos(month_angle)

    df['date'] = df['times'].dt.date # 做链接用
    df['day'] = df['times'].dt.day
    df['dayofyear'] = df['times'].dt.dayofyear
    #df['dayofquarter'] = df['times'].dt.quarter



    # 周期编码：小时+分钟组合 (周期为24小时)
    # 计算角度时，需要用分钟数而不是小时数，才能达到15分钟精度
    df['minute_of_day'] = df['times'].dt.hour * 60 + df['times'].dt.minute  # 日内时刻表达新模式
    hour_angle = 2 * np.pi * df['minute_of_day'] / (24 * 60)
    df['hour_sin'] = np.sin(hour_angle)
    df['hour_cos'] = np.cos(hour_angle)


    # 对一天中的分钟数做 sin/cos 变换，周期为 1440 分钟
    minutes_in_day = 24 * 60
    df['minute_sin'] = np.sin(2 * np.pi * df['minute_of_day'] / minutes_in_day)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute_of_day'] / minutes_in_day)

    # --- 2. 周周期（区分工作日与周末）---
    # 周期编码
    dow_angle = 2 * np.pi * df['dayofweek'] / 7
    df['weekday_sin'] = np.sin(dow_angle)
    df['weekday_cos'] = np.cos(dow_angle)

    # 二值标志
    #df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)


    return df

def lag(df: pd.DataFrame, num: int = 1) -> pd.DataFrame:
    # 实际值变量列表（按顺序）
    actual_vars = [
        'load_actual', 'renew_actual', 'wind_actual', 'solar_actual',
        'hydro_actual', 'tie_actual', 'nmarket_actual', 'price'
    ]
    missing_cols = set(actual_vars + ['date', 'time']) - set(df.columns)
    if missing_cols:
        raise ValueError(f"输入 DataFrame 缺少以下列: {missing_cols}")
        # 确保日期列是 datetime 类型，便于加减天数
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])

    # 获取原始数据中的所有唯一日期，排序
    all_dates = sorted(df['date'].unique())

    # 为快速按日期和时间取值，构建多级索引 Series
    indexed = {}
    for var in actual_vars:
        # 创建以 (date, time) 为索引的 Series
        series = df.set_index(['date', 'time'])[var]
        indexed[var] = series

    # 结果列表，每个元素是一个 DataFrame
    result_parts = []
    # 对每个可能的预测基准日（特征可用日）进行循环
    # 预测基准日 D：当天我们会使用 D-1, D-2, ... 的实际值
    # 因此要求 D-1 等日期存在于 all_dates 中，否则填 NaN
    for i, date_d in enumerate(all_dates):
        rows = []  # 存储当前日期的 96 个时间步的数据

        for t in range(96):
            row = {'date': date_d, 'time': t}

            for lag in range(1, num + 1):
                ref_date = date_d - pd.Timedelta(days=lag)
                # 尝试从索引中取值，若不存在则为 NaN
                for var in actual_vars:
                    col_name = f'{var}_lag{lag}'
                    try:
                        val = indexed[var].loc[(ref_date, t)]
                    except KeyError:
                        val = np.nan
                    row[col_name] = val

            rows.append(row)

        # 将当前日期的结果转为 DataFrame
        day_df = pd.DataFrame(rows)
        # 仅在至少有一个 lag 特征不全为 NaN 时才保留（避免全是 NaN 的无效样本）
        if not day_df.filter(like='_lag').isna().all().all():
            result_parts.append(day_df)

    # 合并全部日期的结果
    lag_df = pd.concat(result_parts, ignore_index=True)

    # 按日期、时间排序
    lag_df = lag_df.sort_values(['date', 'time']).reset_index(drop=True)

    return lag_df



    return df
def price_space(df):
    df = df.copy()
    df.loc[df['光伏预测值'] < 0, '光伏预测值'] = 0
    df['风光总加预测值'] = df['风电预测值'] + df['光伏预测值']
    df['竞价空间'] = df['系统负荷预测值'] - df['风光总加预测值'] + df['联络线预测值'] - df['水电预测值'] - df['非市场化机组预测值']
    df['net_load']  = df['系统负荷预测值'] - df['风光总加预测值']- df['水电预测值']
    df['新能源占比'] = df['风光总加预测值'] / (df['系统负荷预测值'] + 1e-6)
    return df

def bias_feature(df):
    df = df.copy()
    df['系统负荷误差'] = df['系统负荷实际值'] - df['系统负荷预测值']
    df['风光总加误差'] = df['风光总加实际值'] - df['风光总加预测值']
    df['联络线误差'] = df['联络线实际值'] - df['联络线预测值']
    df['水电误差'] = df['水电实际值'] - df['水电预测值']
    df['风电误差'] = df['风电实际值'] - df['风电预测值']
    df['光伏误差'] = df['光伏实际值'] - df['光伏预测值']
    df['非市场化机组误差'] = df['非市场化机组实际值'] - df['非市场化机组预测值']
    return df

# ==================== 充放电策略生成 ====================
def generate_strategy(price_csv, save_path):
    """
    根据预测的实时价格确定充放电策略

    策略逻辑：
    1. 寻找最优的充电开始时间tc和放电开始时间td
    2. 充电持续8个时间点（2小时），放电持续8个时间点（2小时）
    3. 充电开始时间：0 <= tc <= 80
    4. 放电开始时间：td >= tc + 8 且 td <= 88
    5. 目标：最大化收益 = sum(放电时段价格) * 1000 - sum(充电时段价格) * 1000
    """
    df = pd.read_csv(price_csv)
    df['times'] = pd.to_datetime(df['times'])

    # 按天分组处理
    df['date'] = df['times'].dt.date

    results = []
    total_profit = 0

    for date, group in df.groupby('date'):
        prices = group['A'].values
        times = group['times'].values

        n = len(prices)
        if n != 96:
            print(f"警告: {date} 的数据点数量为 {n}, 预期为 96")
            continue

        best_profit = 0
        best_tc = -1
        best_td = -1

        # 遍历所有可能的充电和放电开始时间
        for tc in range(0, 81):  # 0 <= tc <= 80
            # 充电时段价格总和
            charge_prices = prices[tc:tc+8]
            charge_cost = np.sum(charge_prices) * 1000  # 充电成本

            for td in range(tc + 8, 89):  # td >= tc + 8 且 td <= 88
                # 放电时段价格总和
                discharge_prices = prices[td:td+8]
                discharge_revenue = np.sum(discharge_prices) * 1000  # 放电收入

                # 计算收益
                profit = discharge_revenue - charge_cost

                if profit > best_profit:
                    best_profit = profit
                    best_tc = tc
                    best_td = td

        # 生成充放电策略
        power = np.zeros(96)
        if best_tc >= 0 and best_td >= 0:
            # 充电：-1000
            power[best_tc:best_tc+8] = -1000
            # 放电：+1000
            power[best_td:best_td+8] = 1000
            total_profit += best_profit
            #print(f"日期: {date}, 充电开始: {best_tc:2d}, 放电开始: {best_td:2d}, 预期收益: {best_profit:10.2f}")
        #else:
            #print(f"日期: {date}, 无交易（收益非正）")


        # 构建结果
        for i, (t, p, pr) in enumerate(zip(times, power, prices)):
            results.append({
                'times': t,
                '实时价格': pr,
                'power': p
            })

    # 保存结果
    df_result = pd.DataFrame(results)
    df_result.to_csv(save_path, index=False)

    n_days = len(df.groupby("date"))
    avg_profit = total_profit / n_days if n_days > 0 else 0

    print(f'\n充放电策略已保存: {save_path}')
    print(f'总天数: {n_days}')
    print(f'总收益: {total_profit:.2f}')
    print(f'平均日收益: {avg_profit:.2f}')

    return df_result

def weather_insert(df_weather_hourly):
    df_weather_hourly = df_weather_hourly.copy()
    df_weather_hourly['times'] = pd.to_datetime(df_weather_hourly['times'])
    df_weather_hourly.set_index('times', inplace=True)
    df_w = df_weather_hourly.sort_index()
    # ===== 2. 构建完整的 15 分钟索引（从气象数据最早到最晚） =====
    print(df_w.index.min())
    print("!" * 60)
    full_index_15min = pd.date_range(start=df_w.index.min(), end=df_w.index.max(), freq='15min')
    df_15min = pd.DataFrame(index=full_index_15min)

    # ===== 3. 将逐小时数据放入 15min 网格，用 NaN 填充非整点时刻 =====
    df_15min = df_15min.join(df_w, how='left')  # 整点时刻有值，其他为 NaN

    # ===== 4. 分别处理不同变量 =====
    # --- 连续变量：线性插值 ---
    linear_vars = ['u100','v100', 't2m', 'sp', 'tcc']
    df_15min[linear_vars] = df_15min[linear_vars].interpolate(method='linear')
    # --- 辐照度 GHI 特殊处理：夜间置零 + 白天线性插值 ---
    # 计算太阳天顶角的近似：需要纬度（蒙西取40°N）和日角
    # 为简化，可先进行线性插值，然后将夜间值强制置0（需要定义日出日落）
    # 更简单的办法：使用光伏出力常用的“晴空模型”判断，但此处提供一个基于天顶角的快速筛选
    # 若不想引入天顶角，可以直接对 GHI 线性插值，再根据历史数据的夜间阈值（如 ghi < 1e-3）钳位
    df_15min['ghi'] = df_15min['ghi'].interpolate(method='linear')
    # 粗略夜间置零：假设当气温低于某个值或根据时间（20:00-04:00）？不推荐。
    # 更好的方式：利用光伏预测的配合，或直接保留线性插值结果，因为 GHI 在白天小时内也是可近似线性的。
    # 此处提供一种利用粗略日出日落时间的方法（以蒙西40°N为例，夏季约5:00-20:00，冬季约8:00-17:30）
    # 可以在后续特征工程中利用时间特征（一天中的第几个15分钟）让模型自己去学，暂时保留线性插值。
    # 所以暂时对 GHI 也只用线性插值，但建议注意之后模型是否出现夜间虚假辐照度，若有，可手动钳位。
    # 如果你想更精确，可以使用 pvlib 库计算天顶角，但比赛初期暂且不用。
    # --- 降水率：前向填充 ---
    df_15min['tp'] = df_15min['tp'].ffill()
    df_15min['ws100'] = np.sqrt(df_15min['u100']**2 + df_15min['v100']**2)
    df_15min['wind_power_potential'] = df_15min['ws100']**3
    df_15min['clear_sky_ghi'] = df_15min['ghi'] * (1 - df_15min['tcc'])
    df_15min['hdd'] = np.maximum(18,df_15min['t2m'] - 273.15)
    df_15min['cdd'] = np.maximum(df_15min['t2m']-273.15 - 26,0)
    # ===== 5. 边界处理：如果气象数据开始前有缺失，回填 =====
    df_15min = df_15min.bfill()  # 防止开头个别 NaN
    df_15min.reset_index(inplace=True, names=['times'])

    df_15min['times'] = pd.to_datetime(df_15min['times'])
    df_15min['date'] = df_15min['times'].dt.date;
    df_15min.to_csv("weather_test.csv")
    df_15min['ghi_diff'] = df_15min.groupby('date')['ghi'].diff().fillna(0)



    return  df_15min

# ==================== 主程序 ====================
if __name__ == '__main__':
    # 检查数据文件是否存在
    if not os.path.exists(train_feature_path):
        print(f"错误: 训练特征文件不存在: {train_feature_path}")
        print("请从赛事官网下载数据并放置到正确的位置")
        print("数据目录结构应为:")
        print("  data/")
        print("    train/")
        print("      mengxi_boundary_anon_filtered.csv")
        print("      mengxi_node_price_selected.csv")
        print("    test/")
        print("      test_in_feature_ori.csv")
        exit(1)

    if not os.path.exists(train_label_path):
        print(f"错误: 训练标签文件不存在: {train_label_path}")
        exit(1)

    if not os.path.exists(test_feature_path):
        print(f"错误: 测试特征文件不存在: {test_feature_path}")
        exit(1)

    print("=" * 60)
    print("开始训练 深度学习 模型...")
    print("=" * 60)

    # ==================== 1. 数据准备 ====================
    print("\n[1/4] 加载数据...")
    df_feat = pd.read_csv(train_feature_path) # 读边界数据
    df_label = pd.read_csv(train_label_path) # 读电价数据
    df_dateType2025 = pd.read_excel(train_dateType_path) #读日类型数据，这里注意日类型数据的日期
    df_dateType2025.rename(columns={'times':'date'},inplace = True)
    df_dateType2026 = pd.read_excel(test_dateType_path)
    df_dateType2026.rename(columns={'times':'date'},inplace = True)

    #天气数据区分2025和2026
    df_weather_all = pd.read_csv(weather_feature_path)
    df_weather_all = weather_insert(df_weather_all)

    df_weather_all.times = pd.to_datetime(df_weather_all.times,format='%Y-%m-%d %H:%M:%S')

    df_weather_2025 = df_weather_all[df_weather_all.times.dt.year == 2025]
    df_weather_2026 = df_weather_all[df_weather_all.times.dt.year == 2026]
    df_weather_2025.reset_index()
    df_weather_2026.reset_index()

    print(f"  训练特征: {df_feat.shape}")
    print(f"  训练标签: {df_label.shape}")
    print(f"  2025日类型: {df_dateType2025.shape}")
    print(f"  2026日类型: {df_dateType2026.shape}")
    print(f"  2025天气数据: {df_weather_2025.shape}")
    print(f"  2026天气数据: {df_weather_2026.shape}")
    #开始计算竞价空间
    df_feat = price_space(df_feat)  # 数据清理清洗同时计算竞价空间

    # 按 times 内连接对齐（边界和电价）
    df_train = pd.merge(df_feat, df_label, on='times', how='inner')
    df_train['times'] = pd.to_datetime(df_train['times'])
    print(f"  电价合并后: {df_train.shape}")

    # 连接2025年天气数据
    df_train = pd.merge(df_train,df_weather_2025,on='times',how='inner')
    print(f"天气数据合并后：{df_train.shape}")


    #时间特征处理
    df_train = add_time_features(df_train) # 提取 时 分 月
    df_dateType2025['date'] = pd.to_datetime(df_dateType2025['date']).dt.date
    #训练集加入日类型 按date 外连接）
    df_train = pd.merge(df_train,df_dateType2025,on='date',how = 'inner')
    # print(f"日类型数据合并后：{df_train.shape}")


    all_features = (bound_feature + weather_feature + time_feature)

    print(df_train.columns)
    X = df_train[all_features].values
    y = df_train[target_col].values


    # 按时间顺序划分，最后20%做验证 ???
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    print(f"  训练集: {X_train.shape}, 验证集: {X_val.shape}")

    # ==================== 2. 模型训练 ====================
    print("\n[2/4] 训练模型...")# 参数设计
    model = xgb.XGBRegressor(
        n_estimators=500,  # 树的数量
        max_depth=5,  # 每棵树最大深度
        learning_rate=0.05,  # 学习率
        subsample=0.8,  # 行采样
        colsample_bytree=0.8,  # 列采样
        gamma=0.1,  # 分裂最小损失减少
        reg_alpha=0.1,  # L1 正则
        reg_lambda=1.0,  # L2 正则
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 验证集评估
    y_val_pred = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    mae = mean_absolute_error(y_val, y_val_pred)
    print(f'\n  验证集 RMSE: {rmse:.6f}, MAE: {mae:.6f}')

    #df_out1 = pd.DataFrame({'times': df_train.iloc[split_idx:,:]['times'], target_col: y_val_pred})
    #df_out1.to_csv(output1_price_path, index=False)
    #print(f'  推理结果已保存: {output1_price_path}')
    #print(f'  预测天数: {len(df_out1) // 96} 天')





    # ==================== 3. 测试集推理 ====================
    print("\n[3/4] 测试集推理...")
    df_test = pd.read_csv(test_feature_path)
    #计算竞价空间
    df_test = price_space(df_test)
    df_test['times'] = pd.to_datetime(df_test['times'])
    df_test = add_time_features(df_test)
    df_test['date'] = pd.to_datetime(df_test['date'])
    df_test = pd.merge(df_test,df_dateType2026,on='date',how = 'left')
    df_test = pd.merge(df_test, df_weather_2026, on='times', how='inner')
    X_test = df_test[all_features].values
    y_test_pred = model.predict(X_test)

    df_out = pd.DataFrame({'times': df_test['times'], target_col: y_test_pred})
    df_out.to_csv(output_price_path, index=False)
    print(f'  推理结果已保存: {output_price_path}')
    print(f'  预测天数: {len(df_out) // 96} 天')

    # ==================== 4. 生成充放电策略 ====================
    print("\n[4/4] 生成充放电策略...")
    generate_strategy(output_price_path, output_power_path)

    print("\n" + "=" * 60)
    print("Baseline运行完成！")
    print(f"提交文件: {output_power_path}")
    print("=" * 60)
    print("\n特征重要性排序(从高到低):")
    importance = model.feature_importances_
    for feat, imp in sorted(zip(all_features, importance), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.4f}")



