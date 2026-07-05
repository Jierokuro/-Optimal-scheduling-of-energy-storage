
import xarray as xr
import os
import glob
import pandas as pd
from tqdm import tqdm
import numpy as np
# 打开一个 .nc 文件（可同时打开多个，或逐个查看）

# 数据目录（请根据实际下载的数据位置修改）
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'data')
data_dir = os.path.join(data_dir, 'all_nc')
output_csv = "all_forecast_hourly.csv"   # 输出文件名
file_pattern = "*.nc"   # 匹配所有 .nc 文件


target_lat = 40.5    # 蒙西节点大致纬度（示例，换成你的实际值）
target_lon = 110.0   # 蒙西节点大致经度（示例，换成你的实际值）
lat_range = (36.2, 46.5)   # 数据覆盖的纬度范围（小值在前）
lon_range = (96.1, 118.5)  # 数据覆盖的经度范围

# 你想提取的气象变量（根据 nc 文件的变量名填写）
#variable_names = ['t2m', 'u100', 'v100', 'tp', 'tcc','sp','ghi']  # 示例：温度、风分量、辐射、降水




all_files = sorted(glob.glob(os.path.join(data_dir, '*.nc')))
print(f'找到 {len(all_files)} 个 nc 文件')



def process_one_file(file):
    # 1. 读取文件
    ds = xr.open_dataset(file)

    # 2. 对 lat 和 lon 求空间平均 → 形状 (time, lead_time, channel)
    mean_spatial = ds['data'].mean(dim=['lat', 'lon'])

    # 3. 去掉 time 维度（只有1个时间点）→ 得到 (lead_time, channel)
    mean_2d = mean_spatial.isel(time=0)  # 形状 (24, 7)

    # 4. 生成时间列：下一天的日期 + lead_time 小时
    base_date = pd.Timestamp(ds.time.values[0]).date()  # 2025-01-01
    # 下一天的日期
    next_day = base_date + pd.Timedelta(days=1)  # 2025-01-02
    # 组合：下一天 + lead_time 小时，格式 "YYYY-MM-DD HH:00"
    time_labels = [
        pd.Timestamp(year=next_day.year, month=next_day.month, day=next_day.day, hour=int(lt))
        .strftime('%Y-%m-%d %H:00')
        for lt in mean_2d.lead_time.values
    ]
    # 5. 提取数据矩阵 (24 行, 7 列)
    data_matrix = mean_2d.values

    # 6. 创建 DataFrame：行 = 时间，列 = 变量名
    df = pd.DataFrame(data_matrix,
                      index=time_labels,
                      columns=mean_2d.channel.values)


    ds.close()
    return df


all_dfs = []
for fpath in tqdm(all_files, desc="处理进度"):
    try:
        df_day = process_one_file(fpath)
        all_dfs.append(df_day)
    except Exception as e:
        print(f"处理文件 {fpath} 时出错: {e}")
        continue

print(len(all_files))
# 合并所有 DataFrame
if all_dfs:
    final_df = pd.concat(all_dfs, axis=0)
    # 按时间排序（防止文件顺序错乱）
    final_df = final_df.sort_index()
    final_df.index.name = 'times'
    # 保存 CSV
    final_df.to_csv(output_csv)
    print(f"成功保存到 {output_csv}，共 {len(final_df)} 行，{len(final_df.columns)} 列")
    print(final_df.head())
else:
    print("没有成功处理任何文件")


