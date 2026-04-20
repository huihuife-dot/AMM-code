# from datetime import datetime, timedelta
# from chinese_calendar import is_workday, is_holiday
# import numpy as np
#
#
# def build_real_time(data):
#     time_feat = []
#     for i in range(data.shape[0]):
#         _t = []
#         for j in range(data.shape[1]):
#             time = np.datetime_as_string(data[i][j], unit="m")
#             tmp = time.strip().split(":")
#             hour, minute = int(tmp[0][-2:]), int(tmp[1])
#             _tmp = tmp[0].split("-")
#             year, month, day = int(_tmp[0]), int(_tmp[1]), int(_tmp[2][:2])
#             _t.append([hour, minute, month, day])
#         time_feat.append(_t)
#
#     time_feat = np.array(time_feat)
#
#     return time_feat
#
#
# def time_id(time, time2id, period, dataset):
#     # print(time)
#     time = np.datetime_as_string(time, unit="m")
#     tmp = time.strip().split(":")
#     hour, minute = int(tmp[0][-2:]), int(tmp[1])
#     # tmp = time.strip().split()
#     # hour, minute = int(tmp[1].split(":")[0]), int(tmp[1].split(":")[1])
#
#     _tmp = tmp[0].split("-")
#     year, month, day = int(_tmp[0]), int(_tmp[1]), int(_tmp[2][:2])
#
#     time = datetime(year, month, day)
#     if is_workday(time):
#         return time2id["0:"+str(hour)+":"+str(minute)]
#     else:
#         if period:
#             return time2id["1:"+str(hour)+":"+str(minute)]
#         else:
#             if dataset in ["taxi", "bike"]:
#                 return time2id["1:"+str(hour)+":"+str(minute)] - 48
#             else:
#                 return time2id["1:"+str(hour)+":"+str(minute)] - 73
#
# def build_time_embedding(data, dataset, time2id, period):
#     """
#     Args:
#         data: numpy, (1188, 4) e.g., 2019-01-01T05:30:00.000000000'
#         dataset: "HZMetro", "SHMetro"
#     return:
#         _data: the data transformer by embedding
#         one file is saved for time2id, id2time.
#     """
#     # 5:30-11:30 interval 15 mins, 5:30-6:15 (4), 5:30-23:15 (18*4=72), 5:30-11:30 (73)
#
#     time_feat = np.zeros((data.shape))
#     for i in range(data.shape[0]):
#         for j in range(data.shape[1]):
#             time_feat[i][j] = time_id(data[i][j], time2id, period, dataset)
#     return time_feat
#
# if __name__ == "__main__":
#     build_time_embedding()







import numpy as np
from datetime import datetime

def build_daily_yearly_time_embedding(data):
    """
    input:
        data: shape [num_samples, seq_len], numpy.datetime64
        shift_h: 相位偏移量。根据分析结果，设置为 7.25
    """
    # 增加到 4 维以预留年周期位置，如果你暂时不用，可以保持 2 维
    time_feat = np.zeros((data.shape[0], data.shape[1], 2)) 
    shift_h=5
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            # 转换时间格式
            dt = np.datetime64(data[i][j]).astype('datetime64[m]').astype(datetime)

            # --- 核心修改：相位对齐 ---
            # 1. 获取当前时间的小时数（含分钟小数）
            hour_of_day = dt.hour + dt.minute / 60.0
            
            # 2. 减去偏移量并取模，将“物理 0 点”移动到凌晨 7.25 时
            # 这样处理后，编码曲线的起始点将与风速波谷对齐
            adjusted_hour = (hour_of_day - shift_h) % 24
            
            daily_angle = 2 * np.pi * adjusted_hour / 24
            time_feat[i, j, 0] = (np.sin(daily_angle) + 1.0) / 2.0
            time_feat[i, j, 1] = (np.cos(daily_angle) + 1.0) / 2.0

            # #===== 如果需要启用年周期，取消下面注释 =====
            # hour_of_year = (dt - datetime(dt.year, 1, 1)).days * 24 + hour_of_day
            # yearly_angle = 2 * np.pi * hour_of_year / 8760
            # time_feat[i, j, 2] = np.sin(yearly_angle)
            # time_feat[i, j, 3] = np.cos(yearly_angle)

    return time_feat















# # 生成周期索引，使用模型自带的周期函数
# import numpy as np
# from datetime import datetime
# # 该方法名为了方便调用，真实函数名build_hour_index
# def build_daily_yearly_time_embedding(data):
#     """
# 将 datetime64 输入转换为小时索引（0-23），用于 TGCRN 内部的 time_encoding 嵌入
#     input: data.shape = [num_samples, seq_len]，每个元素是 numpy.datetime64
#     output: time_index.shape = [num_samples, seq_len]，每个元素是整数 0-23
#     """
#     time_index = np.zeros((data.shape[0], data.shape[1]), dtype=np.int64)
#     for i in range(data.shape[0]):
#         for j in range(data.shape[1]):
#             dt = np.datetime64(data[i][j]).astype('datetime64[h]').astype(datetime)
#             time_index[i, j] = dt.hour  # 获取当前小时数，范围 0-23
#     return time_index
















if __name__ == "__main__":
    # build_time_embedding()
    build_daily_yearly_time_embedding()





























