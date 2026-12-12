import os
import glob
import netCDF4 as nc
import numpy as np
from datetime import datetime, timedelta
from torch.utils.data import Dataset
import torch

# 导入配置文件
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config_server import truth_scale_factor
import config_server as config
from data.china_mask import china_mask
from data.deterministic_calibration import (
    apply_leadwise_hurdle_quantiles,
    fit_leadwise_hurdle_quantiles,
    serialize_calibration,
    validate_calibration,
)

# ---------------------- 路径配置 ----------------------
DATA_ROOT = config.data_config["data_path"]
TRUTH_DIR = os.path.join(DATA_ROOT, "CRA_truth_nc")
FORECAST_DIR = os.path.join(DATA_ROOT, "ecmwf_tp_daily_noensmean")
# 预报时效：从 config_server 读取，主工程默认 Day 1-46。
try:
    import config_server as _config
    FORECAST_LEAD_TIME = getattr(_config, 'forecast_lead_time', 10)
except Exception:
    FORECAST_LEAD_TIME = 10

# ---------------------- 辅助函数：提取日期 ----------------------
def extract_date_from_filename(filename):
    """
    从文件名中提取日期字符串
    支持格式:
    - s2s_ecmf_20040101_tp_tp_daily.nc → "20040101"
    - CRA_truth_20040101.nc → "20040101"
    """
    import re
    match = re.search(r'(\d{8})', filename)
    if match:
        return match.group(1)
    return filename

# ---------------------- 辅助函数：获取经纬度变量 ----------------------
def get_lat_lon_vars(f):
    """从netCDF文件中获取经纬度变量名和数据"""
    lat_var_names = ["latitude", "lat", "LAT", "LATITUDE"]
    lon_var_names = ["longitude", "lon", "LON", "LONGITUDE"]
    
    lats = None
    lons = None
    lat_name = None
    lon_name = None
    
    for name in lat_var_names:
        if name in f.variables:
            lats = f.variables[name][:]
            lat_name = name
            break
    
    for name in lon_var_names:
        if name in f.variables:
            lons = f.variables[name][:]
            lon_name = name
            break
    
    return lats, lons, lat_name, lon_name


def get_var_units(var):
    """Return a normalized units string for a netCDF variable."""
    for attr in ("units", "unit"):
        if attr in var.ncattrs():
            return str(var.getncattr(attr)).strip().lower()
    return ""


def convert_accumulated_precip_to_mm(data, units="", log_prefix="", var_label="降水", truth_scale_factor=None):
    """Convert accumulated precipitation to millimeters.

    Accumulated precipitation in kg m-2 is numerically equal to millimeters of
    liquid-water depth, so it is returned unchanged.
    """
    units = (units or "").lower().replace(" ", "")
    data = np.asarray(data, dtype=np.float32)

    # 打印原始数据统计，便于调试
    if log_prefix:
        print(f"{log_prefix} {var_label}原始数据统计 - 最小值: {np.nanmin(data):.8f}, 最大值: {np.nanmax(data):.8f}, 均值: {np.nanmean(data):.8f}")

    data_max = np.nanmax(data)
    
    # 对于未知单位，根据数据范围判断
    if units in {"unknown", ""}:
        # 如果提供了真值缩放因子，使用配置的缩放因子
        if truth_scale_factor is not None and truth_scale_factor != 1.0:
            if log_prefix:
                print(f"{log_prefix} {var_label}单位为'{units}'，使用配置的缩放因子{truth_scale_factor}")
            return data * truth_scale_factor
        
        # 从数据范围来看，真值数据需要乘以约10000才能和forecast一个量级
        # 这可能是因为：
        # 1. 数据存储时使用了某种缩放因子
        # 2. 单位确实是某种微小的单位（如0.1 mm的千分之一）
        # 3. 数据是平均降水率，需要转换为累积值
        if data_max > 0 and data_max < 0.01:
            # 乘以 10000 使数据与forecast在同一个量级
            if log_prefix:
                print(f"{log_prefix} {var_label}单位为'{units}'，数据最大值{data_max:.8f}非常小，乘以10000转换为mm")
            return data * 10000.0
        # 如果数据最大值很小（< 0.1），很可能是米单位，转换为毫米
        elif data_max > 0 and data_max < 0.1:
            if log_prefix:
                print(f"{log_prefix} {var_label}单位为'{units}'，数据最大值{data_max:.8f}很小，按米单位处理，转换为mm")
            return data * 1000.0
        else:
            if log_prefix:
                print(f"{log_prefix} {var_label}单位为'{units}'，按kg/m²累积降水处理（数值等同于mm），不做单位缩放")
            return data
    
    if units in {"kgm-2", "kg/m2", "kgm**-2", "kgm^-2", "kg/m^2", "kgm−2", "kg m-2"}:
        if log_prefix:
            print(f"{log_prefix} {var_label}单位为kg/m²累积降水，数值等同于mm，不做单位缩放")
        return data

    if units in {"m", "meter", "meters"}:
        if log_prefix:
            print(f"{log_prefix} {var_label}单位为m，转换为mm")
        return data * 1000.0

    if units in {"mm", "millimeter", "millimeters"}:
        if log_prefix:
            print(f"{log_prefix} {var_label}单位为mm，不做单位缩放")
        return data

    if any(token in units for token in ("s-1", "s**-1", "s^-1", "s−1", "/s", "sec-1", "second-1")):
        raise ValueError(
            f"{var_label} variable appears to be a rate ({units}), but this dataset expects accumulated precipitation."
        )

    # 对于其他未知单位，按kg/m²处理
    if log_prefix:
        print(f"{log_prefix} 未识别{var_label}单位'{units}'，按kg/m²累积降水处理，不做单位缩放")
    return data

# ---------------------- 辅助函数：计算区域索引 ----------------------
def compute_region_indices(lats, lons, lat_range, lon_range):
    """计算给定经纬度范围内的索引（与test目录一致，使用精确范围裁剪）"""
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    
    # 处理纬度（可能是从北到南或从南到北）
    if len(lats_arr) > 1 and lats_arr[1] < lats_arr[0]:
        # 纬度从北到南递减
        lat_indices = np.where((lats_arr <= lat_range[1]) & (lats_arr >= lat_range[0]))[0]
    else:
        # 纬度从南到北递增
        lat_indices = np.where((lats_arr >= lat_range[0]) & (lats_arr <= lat_range[1]))[0]
    
    # 处理经度
    lon_indices = np.where((lons_arr >= lon_range[0]) & (lons_arr <= lon_range[1]))[0]
    
    if len(lat_indices) == 0 or len(lon_indices) == 0:
        return None, None, None, None
    
    # 与test目录一致：使用精确的lat_indices和lon_indices
    return lat_indices[0], lat_indices[-1] + 1, lon_indices[0], lon_indices[-1] + 1

# ---------------------- 构建有效样本：每个预报文件对应完整的46天真值序列 ----------------------
def find_ensemble_members(base_filename):
    """
    查找同一日期的所有11个集合预报成员文件
    返回: 11个成员文件的列表（按成员编号排序）
    """
    # 假设文件名格式: s2s_ecmf_YYYYMMDD_tp_daily.nc 或
    #                 s2s_ecmf_YYYYMMDD_member001_tp_daily.nc
    import re
    
    # 尝试不同的匹配模式
    # 模式1: 直接使用base_filename（可能已经包含所有成员在一个文件中）
    all_files = glob.glob(os.path.join(FORECAST_DIR, "s2s_ecmf_*.nc"))
    
    # 提取日期
    date_pattern = r"s2s_ecmf_(\d{8})"
    match = re.search(date_pattern, base_filename)
    if not match:
        return [base_filename]
    
    date_str = match.group(1)
    
    # 尝试找到所有成员文件
    # 模式: s2s_ecmf_YYYYMMDD_*_tp_daily.nc
    member_patterns = [
        f"s2s_ecmf_{date_str}_member*_tp_daily.nc",
        f"s2s_ecmf_{date_str}_*_tp_daily.nc",
    ]
    
    member_files = []
    for pattern in member_patterns:
        member_files = sorted(glob.glob(os.path.join(FORECAST_DIR, pattern)))
        if len(member_files) == 11:
            break
    
    # 如果找到11个成员，返回排序后的列表
    if len(member_files) == 11:
        # 按文件名排序（确保成员顺序一致）
        return sorted(member_files)
    elif len(member_files) > 0:
        print(f"[警告] 找到 {len(member_files)} 个成员文件，期望11个")
        return sorted(member_files)
    else:
        # 如果没找到成员文件，可能所有数据在一个文件中
        return [base_filename]

def build_valid_samples(start_date=None, end_date=None):
    """
    构建有效样本列表
    返回: valid_samples列表，每个元素是：预报文件 + 46天真值文件列表 + 起报日期
    """
    # 收集所有真值文件，建立日期→文件的映射
    truth_files = sorted(glob.glob(os.path.join(TRUTH_DIR, "CRA_truth_*.nc")))
    truth_date_to_file = {}
    for f in truth_files:
        date_str = extract_date_from_filename(os.path.basename(f))
        if ((start_date is None or date_str >= start_date)
                and (end_date is None or date_str <= end_date)):
            truth_date_to_file[date_str] = f
    print(f"找到 {len(truth_files)} 个真值文件")

    # 收集所有预报文件
    forecast_files_all = sorted(glob.glob(os.path.join(FORECAST_DIR, "s2s_ecmf_*.nc")))
    print(f"找到 {len(forecast_files_all)} 个预报文件")
    
    valid_samples = []
    processed_dates = set()  # 用于避免重复处理同一日期
    missing_truth_count = 0  # 记录因缺少真值而跳过的样本数
    
    for forecast_file in forecast_files_all:
        # 提取预报文件的起报日期（使用正则匹配8位日期）
        init_date_str = extract_date_from_filename(os.path.basename(forecast_file))
        
        # Filter before looking up truth sequences or ensemble files.
        last_date = (datetime.strptime(init_date_str, "%Y%m%d")
                     + timedelta(days=FORECAST_LEAD_TIME - 1)).strftime("%Y%m%d")
        if ((start_date is not None and init_date_str < start_date)
                or (end_date is not None and last_date > end_date)):
            continue

        # 如果已经处理过这个日期，跳过
        if init_date_str in processed_dates:
            continue
        processed_dates.add(init_date_str)
        
        init_date = datetime.strptime(init_date_str, "%Y%m%d")
        
        # 收集该预报文件对应的10天真值文件
        truth_files_list = []
        target_dates_list = []
        valid = True
        
        for lead_day in range(0, FORECAST_LEAD_TIME):
            target_date = init_date + timedelta(days=lead_day)
            target_date_str = target_date.strftime("%Y%m%d")
            
            # 检查该天的真值是否存在
            if target_date_str not in truth_date_to_file:
                if missing_truth_count < 3:  # 只打印前3个
                    print(f"[跳过] 日期 {init_date_str}: 缺少第{lead_day}天真值文件 {target_date_str}")
                valid = False
                missing_truth_count += 1
                break
            
            truth_files_list.append(truth_date_to_file[target_date_str])
            target_dates_list.append(target_date_str)
        
        # 只有FORECAST_LEAD_TIME天真值都存在时，才加入有效样本
        if valid:
            # 查找该日期的所有11个成员文件
            ensemble_members = find_ensemble_members(forecast_file)
            
            valid_samples.append({
                "forecast_file": forecast_file,  # 基础预报文件
                "ensemble_members": ensemble_members,  # 11个成员文件列表
                "truth_files": truth_files_list,
                "init_date": init_date_str,
                "target_dates": target_dates_list
            })

    print(f"找到 {len(valid_samples)} 个有效预报文件（{FORECAST_LEAD_TIME}天真值均存在）")
    if missing_truth_count > 0:
        print(f"因缺少真值文件跳过了 {missing_truth_count} 个预报日期")
    
    # 打印前10个样本的日期
    if len(valid_samples) > 0:
        print(f"前10个样本日期: {[s['init_date'] for s in valid_samples[:10]]}")
    
    return valid_samples

# ---------------------- 气象数据集类 ----------------------
class PrecipitationDataset(Dataset):
    def __init__(self, valid_samples, mode="train", train_ratio=0.8, region="global",
                 lat_range=None, lon_range=None, use_land_mask=True,
                 train_end_year=2021, train_end_date=None,
                 use_july_only=False,
                 use_anomaly=False, anomaly_scale="month", anomaly_max_samples_per_group=15,
                 deterministic_calibration=None, n_tp_members=10):
        """
        Args:
            valid_samples: 有效样本列表
            mode: "train"、"val" 或 "test"（当前主流程使用 train/test）
            train_ratio: 训练集比例（按年份划分时使用train_end_year）
            region: "global" 或 "china"
            lat_range: 纬度范围 (min_lat, max_lat)
            lon_range: 经度范围 (min_lon, max_lon)
            use_land_mask: 是否使用陆地掩码（处理NaN值）
            train_end_year: 训练集结束年份（含），之后的年份为测试集，默认2021
            train_end_date: 严格训练截止日期 YYYYMMDD。训练样本的最后一个
                目标日期不得晚于此日期，防止训练标签与测试期观测重叠。
            use_july_only: 是否只使用7月份样本（与test目录一致），默认False
            use_anomaly: 是否启用距平模式（输入减气候态，推理加回），默认False
            anomaly_scale: 气候态尺度 "month" 或 "pentad"
            anomaly_max_samples_per_group: 每个月/侯最多读取的样本数(用于计算气候态)
        """
        self.n_tp_members = int(n_tp_members)
        if self.n_tp_members not in (10, 11):
            raise ValueError("TP input must contain 10 members or tp plus 10 members")
        # 按起报日期排序
        valid_samples = sorted(valid_samples, key=lambda x: x["init_date"])
        if train_end_date is None:
            train_end_date = f"{train_end_year}1231"
        self.train_end_date = str(train_end_date)
        
        # 保留该选项仅供旧实验复现；主训练/测试流程不应启用它。
        if use_july_only:
            july_samples = []
            for sample in valid_samples:
                month = int(sample["init_date"][4:6])
                if month == 7:
                    july_samples.append(sample)
            print(f"筛选7月份样本: {len(july_samples)} 个")
            # use_july_only 时，不按年份划分，所有 7 月样本都作为数据集。
            self.valid_samples = july_samples
        else:
            # 严格按时间划分。训练样本的所有标签必须留在训练期内；
            # 测试样本则从切分日的下一天起报。
            train_samples = []
            test_samples = []
            for sample in valid_samples:
                init_date = sample["init_date"]
                target_dates = sample.get("target_dates", [])
                last_target_date = target_dates[-1] if target_dates else init_date
                if last_target_date <= self.train_end_date:
                    train_samples.append(sample)
                elif init_date > self.train_end_date:
                    test_samples.append(sample)
            
            if mode == "train":
                self.valid_samples = train_samples
            else:
                self.valid_samples = test_samples

            if mode == "train":
                print(f"[时间划分] 训练截止目标日期: {self.train_end_date}; "
                      f"最后一个目标日越界的年末起报样本已排除")
            else:
                print(f"[时间划分] 测试起报日期: > {self.train_end_date}; 使用全部月份")
        
        # 区域设置
        self.region = region
        self.lat_range = lat_range
        self.lon_range = lon_range
        self.use_land_mask = use_land_mask
        
        # 分别存储预报值和真值的区域索引（因为分辨率不同）
        self.forecast_lat_start = None
        self.forecast_lat_end = None
        self.forecast_lon_start = None
        self.forecast_lon_end = None
        self.truth_lat_start = None
        self.truth_lat_end = None
        self.truth_lon_start = None
        self.truth_lon_end = None
        self.forecast_lats_region = None
        self.forecast_lons_region = None
        self.truth_lats_region = None
        self.truth_lons_region = None
        
        # 陆地掩码（基于真值数据）
        self.land_mask = None
        
        # 归一化参数
        self.forecast_min = None
        self.forecast_max = None
        self.truth_min = None
        self.truth_max = None

        # 距平(Anomaly)配置
        self.use_anomaly = use_anomaly
        self.anomaly_scale = anomaly_scale
        self.anomaly_max_samples_per_group = anomaly_max_samples_per_group
        self.clim_forecast = {}  # {month/pentad_key: (H, W)} 预报气候态
        self.clim_truth = {}     # {month/pentad_key: (H, W)} 真值气候态
        self.statistical_baseline_enabled = bool(
            getattr(config, "statistical_baseline_enabled", False))
        self.deterministic_calibration = (
            validate_calibration(deterministic_calibration, FORECAST_LEAD_TIME)
            if deterministic_calibration is not None else None)

        if region == "china" and lat_range is not None and lon_range is not None:
            self._setup_region_indices(valid_samples)
        elif region == "global":
            # 全球模式也需要设置预报/真值的经纬度区域（用于重网格化）
            self._setup_global_region_indices(valid_samples)

        # 气候态只能由训练集计算；测试集稍后复用训练集字典。
        if self.use_anomaly and mode == "train":
            self._compute_climatology(valid_samples)

        # 计算归一化参数
        if mode == "train":
            self._compute_normalization_params()
        
        print(f"{mode} 集样本数: {len(self.valid_samples)}")

    def _setup_region_indices(self, valid_samples):
        """设置预报值和真值的区域索引"""
        if len(valid_samples) == 0:
            return
        
        # 1. 获取预报值的经纬度坐标
        forecast_file = valid_samples[0]["forecast_file"]
        with nc.Dataset(forecast_file, "r") as f:
            print(f"\n预报文件变量列表: {list(f.variables.keys())}")
            forecast_lats, forecast_lons, fc_lat_name, fc_lon_name = get_lat_lon_vars(f)
            
            if forecast_lats is not None and forecast_lons is not None:
                print(f"预报值使用经纬度变量: {fc_lat_name}, {fc_lon_name}")
                print(f"预报值纬度范围: [{forecast_lats.min():.2f}, {forecast_lats.max():.2f}]")
                print(f"预报值经度范围: [{forecast_lons.min():.2f}, {forecast_lons.max():.2f}]")
                
                # 计算预报值区域索引
                indices = compute_region_indices(forecast_lats, forecast_lons, 
                                                self.lat_range, self.lon_range)
                if indices[0] is not None:
                    self.forecast_lat_start, self.forecast_lat_end, \
                    self.forecast_lon_start, self.forecast_lon_end = indices
                    self.forecast_lats_region = np.asarray(
                        forecast_lats[self.forecast_lat_start:self.forecast_lat_end],
                        dtype=np.float64,
                    )
                    self.forecast_lons_region = np.asarray(
                        forecast_lons[self.forecast_lon_start:self.forecast_lon_end],
                        dtype=np.float64,
                    )
                    print(f"预报值中国区域索引: lat[{self.forecast_lat_start}:{self.forecast_lat_end}], "
                          f"lon[{self.forecast_lon_start}:{self.forecast_lon_end}]")
                else:
                    print("警告: 未在预报值中找到符合范围的经纬度")
            else:
                print("警告: 未找到预报值经纬度变量")
        
        # 2. 获取真值的经纬度坐标
        truth_file = valid_samples[0]["truth_files"][0]
        with nc.Dataset(truth_file, "r") as f:
            print(f"\n真值文件变量列表: {list(f.variables.keys())}")
            truth_lats, truth_lons, tr_lat_name, tr_lon_name = get_lat_lon_vars(f)
            
            if truth_lats is not None and truth_lons is not None:
                print(f"真值使用经纬度变量: {tr_lat_name}, {tr_lon_name}")
                print(f"真值纬度范围: [{truth_lats.min():.2f}, {truth_lats.max():.2f}]")
                print(f"真值经度范围: [{truth_lons.min():.2f}, {truth_lons.max():.2f}]")
                
                # 计算真值区域索引
                indices = compute_region_indices(truth_lats, truth_lons,
                                                self.lat_range, self.lon_range)
                if indices[0] is not None:
                    self.truth_lat_start, self.truth_lat_end, \
                    self.truth_lon_start, self.truth_lon_end = indices
                    self.truth_lats_region = np.asarray(
                        truth_lats[self.truth_lat_start:self.truth_lat_end],
                        dtype=np.float64,
                    )
                    self.truth_lons_region = np.asarray(
                        truth_lons[self.truth_lon_start:self.truth_lon_end],
                        dtype=np.float64,
                    )
                    print(f"真值中国区域索引: lat[{self.truth_lat_start}:{self.truth_lat_end}], "
                          f"lon[{self.truth_lon_start}:{self.truth_lon_end}]")
                else:
                    print("警告: 未在真值中找到符合范围的经纬度")
                
                # 3. 创建陆地掩码（基于真值数据的第一个时间步）
                if self.use_land_mask:
                    self._create_land_mask(f, truth_lats, truth_lons)
            else:
                print("警告: 未找到真值经纬度变量")

    def _setup_global_region_indices(self, valid_samples):
        """全球模式下设置预报/真值的全局经纬度索引（不裁剪，仅设置完整的经纬度数组）"""
        if len(valid_samples) == 0:
            return

        forecast_file = valid_samples[0]["forecast_file"]
        with nc.Dataset(forecast_file, "r") as f:
            forecast_lats, forecast_lons, _, _ = get_lat_lon_vars(f)
            if forecast_lats is not None and forecast_lons is not None:
                self.forecast_lats_region = np.asarray(forecast_lats[:], dtype=np.float64)
                self.forecast_lons_region = np.asarray(forecast_lons[:], dtype=np.float64)
                # 全局范围：不裁剪，start=0, end=length
                self.forecast_lat_start = 0
                self.forecast_lat_end = len(self.forecast_lats_region)
                self.forecast_lon_start = 0
                self.forecast_lon_end = len(self.forecast_lons_region)
                print(f"[Global] 预报网格: lat[{len(self.forecast_lats_region)}], lon[{len(self.forecast_lons_region)}], "
                      f"range=[{self.forecast_lats_region.min():.1f},{self.forecast_lats_region.max():.1f}] × "
                      f"[{self.forecast_lons_region.min():.1f},{self.forecast_lons_region.max():.1f}]")
            else:
                print("[Global] 警告: 未找到预报值经纬度变量")

        truth_file = valid_samples[0]["truth_files"][0]
        with nc.Dataset(truth_file, "r") as f:
            truth_lats, truth_lons, _, _ = get_lat_lon_vars(f)
            if truth_lats is not None and truth_lons is not None:
                self.truth_lats_region = np.asarray(truth_lats[:], dtype=np.float64)
                self.truth_lons_region = np.asarray(truth_lons[:], dtype=np.float64)
                self.truth_lat_start = 0
                self.truth_lat_end = len(self.truth_lats_region)
                self.truth_lon_start = 0
                self.truth_lon_end = len(self.truth_lons_region)
                print(f"[Global] 真值网格: lat[{len(self.truth_lats_region)}], lon[{len(self.truth_lons_region)}], "
                      f"range=[{self.truth_lats_region.min():.1f},{self.truth_lats_region.max():.1f}] × "
                      f"[{self.truth_lons_region.min():.1f},{self.truth_lons_region.max():.1f}]")
                if self.use_land_mask:
                    self._create_land_mask(f, truth_lats, truth_lons)
            else:
                print("[Global] 警告: 未找到真值经纬度变量")

    def _create_land_mask(self, f, lats, lons):
        """创建陆地掩码 — 与test目录一致：基于真值数据tp的NaN值生成

        CRA真值数据中，海洋区域的tp值为NaN，陆地区域为有效值。
        因此 land_mask = ~np.isnan(tp_data)，即"tp不是NaN的地方就是陆地"。
        这确保了主工程与test目录使用完全相同的land mask。

        """
        try:
            tp_var = f.variables.get("tp")
            if tp_var is None:
                self.land_mask = None
                return

            # 根据tp变量的shape提取数据（与test目录一致）
            if len(tp_var.shape) == 2:
                if self.region == "china" and self.truth_lat_start is not None:
                    sample_data = tp_var[self.truth_lat_start:self.truth_lat_end,
                                        self.truth_lon_start:self.truth_lon_end]
                else:
                    sample_data = tp_var[:, :]
            elif len(tp_var.shape) == 3:
                if self.region == "china" and self.truth_lat_start is not None:
                    sample_data = tp_var[0,
                                        self.truth_lat_start:self.truth_lat_end,
                                        self.truth_lon_start:self.truth_lon_end]
                else:
                    sample_data = tp_var[0, :, :]
            elif len(tp_var.shape) == 4:
                if self.region == "china" and self.truth_lat_start is not None:
                    sample_data = tp_var[0, 0,
                                        self.truth_lat_start:self.truth_lat_end,
                                        self.truth_lon_start:self.truth_lon_end]
                else:
                    sample_data = tp_var[0, 0, :, :]
            elif len(tp_var.shape) == 5:
                if self.region == "china" and self.truth_lat_start is not None:
                    sample_data = tp_var[0, 0, 0,
                                        self.truth_lat_start:self.truth_lat_end,
                                        self.truth_lon_start:self.truth_lon_end]
                else:
                    sample_data = tp_var[0, 0, 0, :, :]
            else:
                sample_data = tp_var[0]

            sample_data = np.asarray(np.ma.filled(sample_data, np.nan), dtype=np.float32)

            # 关键：与test目录一致，基于NaN值生成land mask
            # CRA真值数据中，海洋区域的tp值为NaN
            self.land_mask = np.isfinite(sample_data)
            if self.region == "china":
                region_lats = np.asarray(lats[self.truth_lat_start:self.truth_lat_end])
                region_lons = np.asarray(lons[self.truth_lon_start:self.truth_lon_end])
                self.land_mask &= china_mask(region_lats, region_lons)

            if self.forecast_lats_region is not None and self.truth_lats_region is not None:
                from scipy.interpolate import RegularGridInterpolator
                lat = np.asarray(self.truth_lats_region)
                lon = np.asarray(self.truth_lons_region)
                source = self.land_mask.astype(np.float32)
                if lat[0] > lat[-1]:
                    lat, source = lat[::-1], source[::-1]
                if lon[0] > lon[-1]:
                    lon, source = lon[::-1], source[:, ::-1]
                target_lat, target_lon = np.meshgrid(
                    self.forecast_lats_region, self.forecast_lons_region,
                    indexing='ij')
                nearest = RegularGridInterpolator(
                    (lat, lon), source, method='nearest', bounds_error=False,
                    fill_value=0)
                self.land_mask = nearest(np.stack((target_lat, target_lon), -1)) > .5
                if self.region == 'china':
                    self.land_mask &= china_mask(
                        self.forecast_lats_region, self.forecast_lons_region)
            land_ratio = np.mean(self.land_mask)
            print(f"[Land Mask] Created from tp NaN: shape={self.land_mask.shape}, land ratio: {land_ratio:.2%}")
            print(f"[Land Mask] 陆地像素数: {np.sum(self.land_mask)}, 海洋像素数: {self.land_mask.size - np.sum(self.land_mask)}")

        except Exception as e:
            print(f"创建陆地掩码时出错: {e}")
            import traceback
            traceback.print_exc()
            self.land_mask = None

    def _create_geographic_land_mask(self, lats, lons):
        """基于固定地理信息创建中国区域陆地掩码
        
        使用简化的中国陆地轮廓多边形判断，不依赖数据NaN值。
        陆地=True，海洋=False。
        """
        from matplotlib.path import Path
        
        # 创建经纬度网格
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        points = np.column_stack((lon_grid.ravel(), lat_grid.ravel()))
        
        # 中国陆地轮廓简化多边形（顺时针）
        # 覆盖中国大陆主要陆地区域，排除海洋
        china_land_polygon = [
            (70, 40),     # 西部边界起点
            (73, 45),
            (78, 48),
            (82, 49),
            (88, 48),
            (92, 50),
            (96, 52),
            (105, 53),   # 北部边界
            (115, 53),
            (120, 53),
            (125, 53),
            (130, 48),
            (134, 48),
            (135, 45),
            (131, 43),
            (130, 40),
            (124, 40),
            (122, 39),
            (121, 38),
            (120, 37),
            (121, 35),
            (120, 32),
            (121, 30),
            (120, 27),
            (118, 24),
            (115, 22),
            (110, 21),
            (108, 21),
            (108, 18),
            (105, 22),
            (97, 28),
            (95, 29),
            (90, 28),
            (85, 28),
            (80, 30),
            (75, 37),
            (70, 40),     # 闭合
        ]
        
        path = Path(china_land_polygon)
        mask = path.contains_points(points)
        land_mask = mask.reshape(len(lats), len(lons))
        
        return land_mask

    def _regrid_truth_to_forecast_grid(self, truth):
        """按实际经纬度插值真值，并按有效权重排除海洋 NaN。"""
        if (
            self.forecast_lats_region is None
            or self.forecast_lons_region is None
            or self.truth_lats_region is None
            or self.truth_lons_region is None
        ):
            raise ValueError('Truth regridding requires forecast and truth coordinates')

        truth = np.asarray(np.ma.filled(truth, np.nan), dtype=np.float32)
        if truth.ndim == 2:
            truth = truth[None, ...]
        if truth.ndim != 3:
            raise ValueError(f"Expected truth shape (time, lat, lon), got {truth.shape}")

        n_src_lat, n_src_lon = truth.shape[-2], truth.shape[-1]
        n_tgt_lat = len(self.forecast_lats_region)
        n_tgt_lon = len(self.forecast_lons_region)

        src_lat = np.asarray(self.truth_lats_region)
        src_lon = np.asarray(self.truth_lons_region)
        dst_lat = np.asarray(self.forecast_lats_region)
        dst_lon = np.asarray(self.forecast_lons_region)
        if (n_src_lat == n_tgt_lat and n_src_lon == n_tgt_lon
                and np.array_equal(src_lat, dst_lat)
                and np.array_equal(src_lon, dst_lon)):
            return np.maximum(np.nan_to_num(truth, nan=0.0), 0.0)
        from scipy.interpolate import RegularGridInterpolator
        if src_lat[0] > src_lat[-1]:
            src_lat, truth = src_lat[::-1], truth[:, ::-1]
        if src_lon[0] > src_lon[-1]:
            src_lon, truth = src_lon[::-1], truth[:, :, ::-1]
        points = np.stack(np.meshgrid(dst_lat, dst_lon, indexing='ij'), -1)
        # Interpolate all leads together: the trailing axis is retained by
        # RegularGridInterpolator, so each call builds only two interpolators.
        valid = np.isfinite(truth).astype(np.float32)
        values = np.where(valid > 0, truth, 0.0).transpose(1, 2, 0)
        weights = valid.transpose(1, 2, 0)
        numerator = RegularGridInterpolator(
            (src_lat, src_lon), values, bounds_error=False,
            fill_value=0.0)(points)
        denominator = RegularGridInterpolator(
            (src_lat, src_lon), weights, bounds_error=False,
            fill_value=0.0)(points)
        regridded = np.divide(
            numerator, denominator, out=np.zeros_like(numerator),
            where=denominator > 1e-6).transpose(2, 0, 1)
        return np.maximum(regridded.astype(np.float32), 0.0)
    
    def _get_clim_key(self, valid_date_str):
        """根据目标有效日期返回月/侯气候态分组 key。"""
        if self.anomaly_scale == "month":
            return int(valid_date_str[4:6])  # 月份 1-12
        else:  # pentad (侯尺度, 5天)
            dt = datetime.strptime(valid_date_str, "%Y%m%d")
            day_of_year = dt.timetuple().tm_yday
            return (day_of_year - 1) // 5 + 1  # 侯 1-73

    def _read_sample_forecast_truth_lead(self, sample, lead_index):
        """读取一个样本指定 lead 的确定性 TP 与对应目标日真值。"""
        try:
            # 预报气候态必须区分 lead time。
            with nc.Dataset(sample["forecast_file"], "r") as f:
                tp_var = f.variables.get("tp")
                if tp_var is None:
                    return None
                if self.region == "china" and self.forecast_lat_start is not None:
                    fc_data = tp_var[lead_index, self.forecast_lat_start:self.forecast_lat_end,
                                     self.forecast_lon_start:self.forecast_lon_end]
                else:
                    fc_data = tp_var[lead_index]
                fc_units = get_var_units(tp_var)
                fc_data = np.array(fc_data, dtype=np.float32)
                fc_data = convert_accumulated_precip_to_mm(fc_data, fc_units)
                fc_data = np.nan_to_num(fc_data, nan=0.0)

            with nc.Dataset(sample["truth_files"][lead_index], "r") as f:
                tp_var = f.variables["tp"]
                tr_units = get_var_units(tp_var)
                if len(tp_var.shape) == 2:
                    if self.region == "china" and self.truth_lat_start is not None:
                        tr_data = tp_var[self.truth_lat_start:self.truth_lat_end,
                                         self.truth_lon_start:self.truth_lon_end]
                    else:
                        tr_data = tp_var[:, :]
                elif len(tp_var.shape) == 3:
                    if self.region == "china" and self.truth_lat_start is not None:
                        tr_data = tp_var[0, self.truth_lat_start:self.truth_lat_end,
                                         self.truth_lon_start:self.truth_lon_end]
                    else:
                        tr_data = tp_var[0, :, :]
                else:
                    tr_data = tp_var[0]
                tr_data = np.array(tr_data, dtype=np.float32)
                tr_data = convert_accumulated_precip_to_mm(
                    tr_data, tr_units, truth_scale_factor=truth_scale_factor)
                tr_data = np.nan_to_num(tr_data, nan=0.0)
                # 重网格到预报网格
                tr_data = self._regrid_truth_to_forecast_grid(tr_data)
                if tr_data.ndim == 3:
                    tr_data = tr_data[0]

            return fc_data, tr_data
        except Exception as e:
            print(f"[气候态] 读取样本 {sample.get('init_date', '?')} lead={lead_index + 1} 失败: {e}")
            return None

    def _compute_climatology(self, all_samples):
        """按 ``(lead_index, 目标日月/侯)`` 计算训练期气候态。

        这样 Day 1--46 各自使用目标有效日期对应的气候态，不再把初始化日的
        一张二维场广播到全部时效。
        """
        print(f"\n[气候态] 开始计算 (scale={self.anomaly_scale})...")

        # 每个条目是 (sample, lead_index)，key 同时包含 lead 和目标季节。
        groups = {}
        for sample in all_samples:
            init_date = sample["init_date"]
            target_dates = sample.get("target_dates", [])
            last_target_date = target_dates[-1] if target_dates else init_date
            if last_target_date > self.train_end_date:
                continue
            for lead_index, target_date in enumerate(target_dates):
                key = (lead_index, self._get_clim_key(target_date))
                groups.setdefault(key, []).append((sample, lead_index))

        if not groups:
            raise ValueError("训练期没有可用于气候态计算的样本")
        leads_present = sorted({lead + 1 for lead, _ in groups})
        print(f"[气候态] 共 {len(groups)} 个(lead,季节)分组；覆盖 lead={leads_present[0]}-{leads_present[-1]}")
        first_group_by_lead = {
            lead: min(season for candidate_lead, season in groups if candidate_lead == lead)
            for lead in {key[0] for key in groups}
        }

        for key, samples_in_group in sorted(groups.items()):
            # 限制每组读取的样本数
            max_n = min(self.anomaly_max_samples_per_group, len(samples_in_group))
            # 均匀采样
            if len(samples_in_group) > max_n:
                indices = np.linspace(0, len(samples_in_group) - 1, max_n).astype(int)
                selected = [samples_in_group[i] for i in indices]
            else:
                selected = samples_in_group

            fc_list = []
            tr_list = []
            for s, lead_index in selected:
                result = self._read_sample_forecast_truth_lead(s, lead_index)
                if result is not None:
                    fc_list.append(result[0])
                    tr_list.append(result[1])

            if len(fc_list) > 0:
                self.clim_forecast[key] = np.mean(fc_list, axis=0).astype(np.float32)
                self.clim_truth[key] = np.mean(tr_list, axis=0).astype(np.float32)
                if key[1] == first_group_by_lead[key[0]]:
                    print(f"[气候态] lead={key[0] + 1}: 每组最多{self.anomaly_max_samples_per_group}个训练样本")

        print(f"[气候态] 计算完成: {len(self.clim_forecast)} 个分组")

    def _get_clim_forecast(self, target_date_str, lead_index):
        """获取指定目标日和 lead 的预报气候态。"""
        key = (lead_index, self._get_clim_key(target_date_str))
        return self.clim_forecast.get(key)

    def _get_clim_truth(self, target_date_str, lead_index):
        """获取指定目标日和 lead 的真值气候态。"""
        key = (lead_index, self._get_clim_key(target_date_str))
        return self.clim_truth.get(key)

    def _compute_normalization_params(self):
        """计算线性归一化参数（与test目录完全一致）
        关键：只读tp变量(1个成员)，不转单位，truth读10天
        
        距平模式下：先减气候态，再计算分位数，确保归一化范围适配距平值分布
        """
        print("\n[归一化参数] 开始计算（与test完全一致）...")

        all_forecast = []
        all_truth = []
        calibration_forecast = [[] for _ in range(FORECAST_LEAD_TIME)]
        calibration_truth = [[] for _ in range(FORECAST_LEAD_TIME)]
        sample_count = min(80, len(self.valid_samples))

        for i in range(sample_count):
            sample = self.valid_samples[i]
            target_dates = sample["target_dates"]
            physical_deterministic = None

            # 读取预报数据：只读tp变量（与test一致，不读11个成员）
            with nc.Dataset(sample["forecast_file"], "r") as f:
                tp_var = f.variables.get("tp")
                if tp_var is not None:
                    forecast_units = get_var_units(tp_var)
                    if self.region == "china" and self.forecast_lat_start is not None:
                        data = tp_var[:, self.forecast_lat_start:self.forecast_lat_end,
                                    self.forecast_lon_start:self.forecast_lon_end]
                    else:
                        data = tp_var[:]
                    data = np.array(data, dtype=np.float32)
                    if data.shape[0] > FORECAST_LEAD_TIME:
                        data = data[:FORECAST_LEAD_TIME]
                    # 关键修复：与__getitem__一致，先转mm再计算分位数
                    data = convert_accumulated_precip_to_mm(data, forecast_units)
                    data = np.nan_to_num(data, nan=0.0)
                    physical_deterministic = data.copy()
                    
                    # 预报裁剪：与__getitem__保持一致（clip在单位转换之后）
                    clip_max = getattr(config, 'forecast_clip_max', 0.0)
                    if clip_max and clip_max > 0:
                        data = np.clip(data, 0.0, clip_max)
                    
                    # 每个 lead 使用自己的目标有效日期气候态。
                    if self.use_anomaly:
                        clim_fc_seq = []
                        for lead_index, target_date in enumerate(target_dates[:data.shape[0]]):
                            clim_fc = self._get_clim_forecast(target_date, lead_index)
                            if clim_fc is None:
                                raise KeyError(f"缺少预报气候态: target={target_date}, lead={lead_index + 1}")
                            clim_fc_seq.append(clim_fc)
                        data = data - np.stack(clim_fc_seq, axis=0)
                    
                    all_forecast.append(data)

            # 读取真值数据：前10天（与test一致，不是5天）
            for j, truth_file in enumerate(sample["truth_files"]):
                if j >= FORECAST_LEAD_TIME:
                    break
                with nc.Dataset(truth_file, "r") as f:
                    tp_var = f.variables["tp"]
                    if tp_var is not None:
                        truth_units = get_var_units(tp_var)

                        if len(tp_var.shape) == 2:
                            if self.region == "china" and self.truth_lat_start is not None:
                                truth_day = tp_var[self.truth_lat_start:self.truth_lat_end,
                                                 self.truth_lon_start:self.truth_lon_end]
                            else:
                                truth_day = tp_var[:, :]
                        elif len(tp_var.shape) == 3:
                            if self.region == "china" and self.truth_lat_start is not None:
                                truth_day = tp_var[0, self.truth_lat_start:self.truth_lat_end,
                                                 self.truth_lon_start:self.truth_lon_end]
                            else:
                                truth_day = tp_var[0, :, :]
                        elif len(tp_var.shape) == 4:
                            if self.region == "china" and self.truth_lat_start is not None:
                                truth_day = tp_var[0, 0, self.truth_lat_start:self.truth_lat_end,
                                                 self.truth_lon_start:self.truth_lon_end]
                            else:
                                truth_day = tp_var[0, 0, :, :]
                        elif len(tp_var.shape) == 5:
                            if self.region == "china" and self.truth_lat_start is not None:
                                truth_day = tp_var[0, 0, 0, self.truth_lat_start:self.truth_lat_end,
                                                 self.truth_lon_start:self.truth_lon_end]
                            else:
                                truth_day = tp_var[0, 0, 0, :, :]
                        else:
                            truth_day = tp_var[0]

                        truth_day = np.asarray(
                            np.ma.filled(truth_day, np.nan), dtype=np.float32)
                        truth_day = convert_accumulated_precip_to_mm(
                            truth_day, truth_units, truth_scale_factor=truth_scale_factor
                        )

                        if self.statistical_baseline_enabled and self.deterministic_calibration is None:
                            if physical_deterministic is None:
                                raise KeyError(
                                    f"Statistical deterministic baseline requires tp: "
                                    f"{sample['forecast_file']}")
                            truth_grid = self._regrid_truth_to_forecast_grid(truth_day)
                            if truth_grid.ndim == 3:
                                truth_grid = truth_grid[0]
                            forecast_grid = physical_deterministic[j]
                            valid = np.isfinite(forecast_grid) & np.isfinite(truth_grid)
                            if self.land_mask is not None and self.land_mask.shape == valid.shape:
                                valid &= self.land_mask > 0.5
                            calibration_forecast[j].append(forecast_grid[valid].astype(np.float32))
                            calibration_truth[j].append(truth_grid[valid].astype(np.float32))
                        
                        # 距平模式：真值数据先重网格，再减气候态
                        if self.use_anomaly:
                            clim_tr = self._get_clim_truth(target_dates[j], j)
                            if clim_tr is None:
                                raise KeyError(f"缺少真值气候态: target={target_dates[j]}, lead={j + 1}")
                            truth_regrid = self._regrid_truth_to_forecast_grid(truth_day)
                            if truth_regrid.ndim == 3:
                                truth_regrid = truth_regrid[0]
                            truth_day = truth_regrid - clim_tr
                        
                        all_truth.append(truth_day)

        # 线性归一化：使用1%和99%分位数（平衡极端值处理和数据分布）
        if len(all_forecast) > 0:
            all_forecast = np.concatenate(all_forecast)
            self.forecast_min = float(np.percentile(all_forecast, 1.0))
            self.forecast_max = float(np.percentile(all_forecast, 99.0))
            if self.use_anomaly:
                print(f"[归一化参数-距平] 预报距平范围: [{self.forecast_min:.4f}, {self.forecast_max:.4f}]")
            else:
                print(f"[归一化参数] 预报值范围: [{self.forecast_min:.4f}, {self.forecast_max:.4f}]")
        else:
            self.forecast_min = 0.0
            self.forecast_max = 100.0

        if len(all_truth) > 0:
            all_truth = np.concatenate(all_truth)
            self.truth_min = float(np.nanpercentile(all_truth, 1.0))
            self.truth_max = float(np.nanpercentile(all_truth, 99.0))
            if self.use_anomaly:
                print(f"[归一化参数-距平] 真值距平范围: [{self.truth_min:.4f}, {self.truth_max:.4f}]")
            else:
                print(f"[归一化参数] 真值范围: [{self.truth_min:.4f}, {self.truth_max:.4f}]")
        else:
            self.truth_min = 0.0
            self.truth_max = 100.0

        if self.statistical_baseline_enabled and self.deterministic_calibration is None:
            self.deterministic_calibration = fit_leadwise_hurdle_quantiles(
                calibration_forecast,
                calibration_truth,
                wet_threshold=float(getattr(config, "statistical_wet_threshold_mm", 0.1)),
                smoothing_window=int(getattr(config, "statistical_lead_smoothing_days", 7)),
            )
            cutoffs = self.deterministic_calibration["cutoffs"]
            wet = self.deterministic_calibration["truth_wet_fraction"]
            print(
                "[确定性统计底图] training-only leadwise hurdle-quantile calibration; "
                f"cutoff D1/D10/D20/D30/D46={cutoffs[[0, 9, 19, 29, 45]].round(3).tolist()}; "
                f"truth wet fractions={wet[[0, 9, 19, 29, 45]].round(3).tolist()}"
            )

    def get_deterministic_calibration(self):
        if not self.statistical_baseline_enabled:
            return None
        if self.deterministic_calibration is None:
            raise RuntimeError("Statistical deterministic baseline lacks training calibration")
        return self.deterministic_calibration

    def deterministic_calibration_metadata(self):
        calibration = self.get_deterministic_calibration()
        return serialize_calibration(calibration) if calibration is not None else None

    def input_metadata(self):
        return {
            "channels": self.n_tp_members,
            "tp_members": self.n_tp_members,
            "tp_variable_names": (["tp"] if self.n_tp_members == 11 else []) +
                                 [f"tp_{i}" for i in range(2, 12)],
            "deterministic_calibration": self.deterministic_calibration_metadata(),
        }
    
    def normalize(self, data, data_type):
        """线性归一化到[-1, 1]（与test目录一致，不使用对数变换）

        forecast和truth都使用forecast的min/max归一化到同一空间，
        这样残差 = truth_norm - forecast_norm 是简单的加性校正。
        """
        if self.forecast_min is None or self.forecast_max is None:
            return data

        data = np.asarray(data, dtype=np.float32)
        # 统一使用forecast的min/max归一化（与test一致）
        # 不在分位数边界裁剪。这样 baseline 经反归一化后能严格还原原距平，
        # 测试期极端值可暂时超出[-1,1]，不会被静默压平。
        normalized = 2.0 * (data - self.forecast_min) / (self.forecast_max - self.forecast_min + 1e-8) - 1.0
        return normalized.astype(np.float32)
    
    def forecast_to_truth_space(self, forecast):
        """归一化空间转换 - 线性归一化下forecast和truth已在同一空间，直接返回"""
        return forecast

    def build_correction_target(self, forecast, truth, residual_clip_value=0.5):
        """Residual correction target in normalized truth space."""
        forecast_truth_space = self.forecast_to_truth_space(forecast)
        residual = np.clip(truth - forecast_truth_space, -residual_clip_value, residual_clip_value)
        return np.clip(residual / residual_clip_value, -1.0, 1.0)

    def denormalize(self, data, data_type):
        """线性反归一化
        normalize中forecast和truth统一用forecast的min/max归一化（保证残差空间一致），
        denormalize也统一用forecast的min/max反变换（与test一致）。
        
        距平模式下：不clip≥0（距平可以为负），由调用方在恢复物理空间后再clip。
        非距平模式下：clip≥0（降水量不能为负）。
        """
        if np.isnan(data).any():
            data = np.nan_to_num(data, nan=0.0)

        data = np.asarray(data, dtype=np.float32)

        # 统一用forecast的min/max反变换（与normalize对应）
        if self.forecast_min is not None:
            min_val = self.forecast_min
            max_val = self.forecast_max
        else:
            return np.maximum(data, 0.0)

        # 与test一致：直接反变换
        original = (data + 1.0) * 0.5 * (max_val - min_val) + min_val
        original = np.nan_to_num(original, nan=0.0)
        
        # 距平模式不clip（允许负距平），非距平模式clip≥0
        if not self.use_anomaly:
            original = np.maximum(original, 0.0)
        return original

    def __len__(self):
        return len(self.valid_samples)

    def _sample_log(self, *args, **kwargs):
        if os.environ.get("S2S_VERBOSE_DATA", "0") == "1":
            print(*args, **kwargs)

    def __getitem__(self, idx):
        sample = self.valid_samples[idx]

        # 读取预报数据：tp单独作为raw_forecast(确定性预报)，tp_2到tp_11作为forecast(10个集合成员)
        forecast_file = sample["forecast_file"]
        forecast_members = []
        forecast_units = None
        tp_data = None

        with nc.Dataset(forecast_file, "r") as f:
            # 读取tp(确定性预报)单独作为raw_forecast
            tp_var = f.variables.get("tp")
            if tp_var is not None:
                forecast_units = get_var_units(tp_var)
                if self.region == "china" and self.forecast_lat_start is not None:
                    tp_data = tp_var[:, self.forecast_lat_start:self.forecast_lat_end,
                                     self.forecast_lon_start:self.forecast_lon_end]
                else:
                    tp_data = tp_var[:]
                tp_data = np.array(tp_data, dtype=np.float32)
                if tp_data.shape[0] > FORECAST_LEAD_TIME:
                    tp_data = tp_data[:FORECAST_LEAD_TIME]
            else:
                if self.n_tp_members == 11:
                    raise ValueError(f"Missing deterministic tp in {forecast_file}")
                tp_data = np.zeros((FORECAST_LEAD_TIME, len(self.forecast_lats), len(self.forecast_lons)), dtype=np.float32)
                forecast_units = ""

            # 检查预报数据的时间维度（调试）
            if "forecast_day" in f.variables:
                forecast_day_var = f.variables["forecast_day"][:]
                if not hasattr(self, '_forecast_day_printed'):
                    self._forecast_day_printed = True
                    self._sample_log(f"[DEBUG] forecast_day 长度: {len(forecast_day_var)}")
                    self._sample_log(f"[DEBUG] forecast_day 第一个值: {forecast_day_var[0]}")
                    self._sample_log(f"[DEBUG] forecast_day 最后一个值: {forecast_day_var[-1]}")
                    self._sample_log(f"[DEBUG] forecast_day 前5个值: {forecast_day_var[:5]}")
                    self._sample_log(f"[DEBUG] forecast_day 后5个值: {forecast_day_var[-5:]}")

            # 读取tp_2到tp_11(10个集合成员)作为forecast
            ensemble_vars = [f"tp_{i}" for i in range(2, 12)]
            missing = [name for name in ensemble_vars if name not in f.variables]
            if missing:
                raise ValueError(f"Missing EC fields {missing} in {forecast_file}")
            for var_name in ensemble_vars:
                if var_name in f.variables:
                    forecast_var = f.variables[var_name]
                    if self.region == "china" and self.forecast_lat_start is not None:
                        member_data = forecast_var[:, self.forecast_lat_start:self.forecast_lat_end,
                                                   self.forecast_lon_start:self.forecast_lon_end]
                    else:
                        member_data = forecast_var[:]
                    member_data = np.array(member_data, dtype=np.float32)
                    if member_data.shape[0] > FORECAST_LEAD_TIME:
                        member_data = member_data[:FORECAST_LEAD_TIME]
                    forecast_members.append(member_data)

        # tp单位转换(确定性预报)
        tp_data = convert_accumulated_precip_to_mm(
            tp_data,
            forecast_units,
            log_prefix="[单位转换]" if not hasattr(self, '_tp_unit_converted') else "",
            var_label="tp确定性预报",
        )
        self._tp_unit_converted = True

        # 堆叠成 shape=(10, FORECAST_LEAD_TIME, lat, lon)
        forecast = np.stack(forecast_members, axis=0)

        # 打印原始预报数据（单位转换前）
        if not hasattr(self, '_forecast_data_printed'):
            self._forecast_data_printed = True
            self._sample_log(f"[DEBUG] 原始forecast数据(10成员) - 均值: {np.nanmean(forecast):.6f}, 标准差: {np.nanstd(forecast):.6f}, 最小值: {np.nanmin(forecast):.6f}, 最大值: {np.nanmax(forecast):.6f}")

        forecast = convert_accumulated_precip_to_mm(
            forecast,
            forecast_units,
            log_prefix="[单位转换]" if not hasattr(self, '_forecast_unit_converted') else "",
            var_label="预报",
        )
        self._forecast_unit_converted = True
        # tp_data and forecast are both in mm here; avoid converting tp twice.
        if self.n_tp_members == 11:
            forecast = np.concatenate((tp_data[None], forecast), axis=0)
        
        # 2. 读取46天真值数据，拼接成shape=(46, lat, lon)
        truth_list = []
        # 打印预报文件信息（调试时间对齐）
        self._sample_log(f"[时间对齐] 预报文件: {os.path.basename(sample['forecast_file'])}")
        self._sample_log(f"[时间对齐] 起报日期: {sample['init_date']}")
        
        for i, truth_file in enumerate(sample["truth_files"]):
            truth_date = os.path.basename(truth_file).split('_')[-1].replace('.nc', '')
            # 打印真值文件信息（调试时间对齐）
            if i < 3 or i > 43:  # 只打印前3天和后3天
                self._sample_log(f"[时间对齐] 第{i}天(lead={i}): {os.path.basename(truth_file)}")
            # 检查时间对齐是否正确
            if i == 0:
                expected_date = sample["init_date"]
                if truth_date != expected_date:
                    self._sample_log(f"[WARN] 时间对齐可能有问题！期望第0天为 {expected_date}，实际为 {truth_date}")
            
            with nc.Dataset(truth_file, "r") as f:
                tp_var = f.variables["tp"]
                truth_units = get_var_units(tp_var)
                # 打印tp变量的维度信息，便于调试
                if i == 0:
                    self._sample_log(f"[真值读取] tp变量维度: {tp_var.shape}")
                    # 打印变量的属性信息
                    self._sample_log(f"[真值读取] tp变量属性:")
                    for attr in tp_var.ncattrs():
                        self._sample_log(f"[真值读取]   {attr}: {tp_var.getncattr(attr)}")
                
                # 根据tp变量的维度读取数据
                if len(tp_var.shape) == 2:
                    # 直接是 (lat, lon)
                    if self.region == "china" and self.truth_lat_start is not None:
                        truth_day = tp_var[self.truth_lat_start:self.truth_lat_end,
                                         self.truth_lon_start:self.truth_lon_end]
                    else:
                        truth_day = tp_var[:, :]
                elif len(tp_var.shape) == 3:
                    # 可能是 (time, lat, lon)
                    if self.region == "china" and self.truth_lat_start is not None:
                        truth_day = tp_var[0, self.truth_lat_start:self.truth_lat_end,
                                         self.truth_lon_start:self.truth_lon_end]
                    else:
                        truth_day = tp_var[0, :, :]
                elif len(tp_var.shape) == 4:
                    # 可能是 (time, step, surface, lat, lon)
                    if self.region == "china" and self.truth_lat_start is not None:
                        truth_day = tp_var[0, 0, 0, self.truth_lat_start:self.truth_lat_end,
                                         self.truth_lon_start:self.truth_lon_end]
                    else:
                        truth_day = tp_var[0, 0, 0, :, :]
                elif len(tp_var.shape) == 5:
                    # 可能是 (time, step, surface, lat, lon)
                    if self.region == "china" and self.truth_lat_start is not None:
                        truth_day = tp_var[0, 0, 0, self.truth_lat_start:self.truth_lat_end,
                                         self.truth_lon_start:self.truth_lon_end]
                    else:
                        truth_day = tp_var[0, 0, 0, :, :]
                else:
                    # 其他维度情况，取第一个时间步
                    truth_day = tp_var[0]
                
                truth_day = np.asarray(np.ma.filled(truth_day, np.nan), dtype=np.float32)
                truth_day = convert_accumulated_precip_to_mm(
                    truth_day,
                    truth_units,
                    log_prefix="[单位转换]" if i == 0 else "",
                    var_label="真值",
                    truth_scale_factor=truth_scale_factor,
                )
                truth_list.append(truth_day)
        truth = np.stack(truth_list, axis=0)
        
        # 打印原始truth数据（单位转换前）
        if not hasattr(self, '_truth_data_printed'):
            self._truth_data_printed = True
            self._sample_log(f"[DEBUG] 原始truth数据 - 均值: {np.nanmean(truth):.6f}, 标准差: {np.nanstd(truth):.6f}, 最小值: {np.nanmin(truth):.6f}, 最大值: {np.nanmax(truth):.6f}")
        
        # 打印真值数据的统计信息，便于调试（仅首次）
        if not hasattr(self, '_first_item_processed'):
            self._first_item_processed = True
            self._sample_log(f"[真值处理] 原始真值数据统计 - 均值: {np.nanmean(truth):.6f}, 标准差: {np.nanstd(truth):.6f}, 最小值: {np.nanmin(truth):.6f}, 最大值: {np.nanmax(truth):.6f}")
        
        # build_valid_samples already pairs the forecast file with the 46 target
        # days after initialization, so no additional temporal shift is applied.
        
        # 3. Forecast missing values are zero-filled. Keep truth NaNs until
        # validity-weighted regridding so ocean cells cannot dilute land rain.
        forecast = np.nan_to_num(forecast, nan=0.0)
        tp_data = np.nan_to_num(tp_data, nan=0.0)

        # 4. 将 truth 重网格到 forecast 坐标
        truth = self._regrid_truth_to_forecast_grid(truth)
        # 检查维度匹配：forecast是(10, 46, H, W)，truth是(46, H, W)
        if len(forecast.shape) == 4:  # 10个成员
            if truth.shape != forecast.shape[1:]:
                raise ValueError(
                    f"Regridded truth shape {truth.shape} does not match forecast shape {forecast.shape}"
                )
        else:  # 1个成员（均值）
            if truth.shape != forecast.shape:
                raise ValueError(
                    f"Regridded truth shape {truth.shape} does not match forecast shape {forecast.shape}"
                )

        # 时间错位检查：计算forecast与truth不同时间的相关系数（在插值之后执行）
        if not hasattr(self, '_time_shift_checked'):
            self._time_shift_checked = True
            if truth.shape[0] > 1:
                # forecast: (10, 46, 31, 51) 或 (46, 31, 51)
                # truth: (46, 31, 51)
                # 取forecast第一天（第一个成员或均值）
                if len(forecast.shape) == 4:  # 10个成员
                    f_day0 = forecast[0, 0].flatten()  # 第一个成员第一天
                else:  # 1个成员
                    f_day0 = forecast[0].flatten()
                
                t_day0 = truth[0].flatten()
                t_day1 = truth[1].flatten()
                
                valid0 = ~np.isnan(f_day0) & ~np.isnan(t_day0)
                valid1 = ~np.isnan(f_day0) & ~np.isnan(t_day1)
                
                if valid0.sum() > 100:
                    corr0 = np.corrcoef(f_day0[valid0], t_day0[valid0])[0, 1]
                else:
                    corr0 = np.nan
                
                if valid1.sum() > 100:
                    corr1 = np.corrcoef(f_day0[valid1], t_day1[valid1])[0, 1]
                else:
                    corr1 = np.nan
                
                self._sample_log(f"[时间错位检查] forecast第0天 与 truth[0] 相关系数: {corr0:.4f}")
                self._sample_log(f"[时间错位检查] forecast第0天 与 truth[1] 相关系数: {corr1:.4f}")
                
                if corr1 > corr0 + 0.1:
                    self._sample_log(f"[WARN] 可能存在时间错位！forecast第0天 与 truth[1] 更相关")

        # 打印处理后的数据统计信息，便于调试（仅首次）
        if hasattr(self, '_first_item_processed') and self._first_item_processed:
            self._sample_log(f"[真值处理] 处理后真值数据统计 - 均值: {np.mean(truth):.6f}, 标准差: {np.std(truth):.6f}, 最小值: {np.min(truth):.6f}, 最大值: {np.max(truth):.6f}")

        # 5. 保存原始数据副本（未经归一化，用于nc文件保存和CRPS计算，与test目录一致）
        # 红线相关：raw_forecast/raw_truth/raw_ensemble 保持原始值不变
        raw_forecast = tp_data.copy()    # (T, H, W) - tp确定性预报
        raw_ensemble = forecast.copy()   # (10, T, H, W) - 10个集合成员
        raw_truth = truth.copy()        # (46, H, W)

        # 5.5 预报裁剪：仅裁剪模型输入(forecast/tp_data)，红线raw_*不变
        clip_max = getattr(config, 'forecast_clip_max', 0.0)
        if clip_max and clip_max > 0:
            forecast = np.clip(forecast, 0.0, clip_max)
            tp_data = np.clip(tp_data, 0.0, clip_max)
            if not hasattr(self, '_clip_printed'):
                self._clip_printed = True
                self._sample_log(f"[预报裁剪] 已将forecast中>{clip_max}mm的值裁剪到{clip_max}mm（红线raw_*保持不变）")

        target_schema = getattr(self, "target_schema", "legacy_anomaly")
        direct_target = target_schema in (
            "ensemble_direct_v1", "deterministic_calibrated_direct_v1",
            "deterministic_lead_adaptive_v2", "deterministic_lead_adaptive_v3",
            "subseasonal_distribution_v1", "subseasonal_distribution_v2",
            "subseasonal_distribution_v3", "subseasonal_distribution_v4",
            "subseasonal_ordinal_distribution_v5",
            "subseasonal_dynamical_distribution_v6",
                                 "subseasonal_calibrated_distribution_v7",
                                 "subseasonal_hybrid_statistical_v8")
        # Inputs may remain anomalies; direct targets/baseline stay in mm space.
        if target_schema == "deterministic_calibrated_direct_v1":
            if self.deterministic_calibration is None:
                raise RuntimeError("Deterministic calibrated target requires training-only calibration")
            direct_baseline = apply_leadwise_hurdle_quantiles(
                raw_forecast[:, 0] if raw_forecast.ndim == 4 else raw_forecast,
                self.deterministic_calibration,
            )
        elif target_schema in ("deterministic_lead_adaptive_v2",
                               "deterministic_lead_adaptive_v3",
                               "subseasonal_distribution_v1",
                               "subseasonal_distribution_v2",
                               "subseasonal_distribution_v3",
                               "subseasonal_distribution_v4",
                               "subseasonal_ordinal_distribution_v5",
                               "subseasonal_dynamical_distribution_v6",
                            "subseasonal_calibrated_distribution_v7",
                            "subseasonal_hybrid_statistical_v8"):
            direct_baseline = raw_forecast[:, 0] if raw_forecast.ndim == 4 else raw_forecast
        else:
            direct_baseline = raw_ensemble.mean(axis=0) if direct_target else None
        # 6. 距平变换：逐 lead 使用目标有效日期气候态。
        clim_forecast_seq = None
        clim_truth_seq = None
        if self.use_anomaly:
            fc_clims, tr_clims = [], []
            for lead_index, target_date in enumerate(sample["target_dates"][:truth.shape[0]]):
                fc_clim = self._get_clim_forecast(target_date, lead_index)
                tr_clim = self._get_clim_truth(target_date, lead_index)
                if fc_clim is None or tr_clim is None:
                    raise KeyError(
                        f"样本 {sample['init_date']} 缺少气候态: "
                        f"target={target_date}, lead={lead_index + 1}"
                    )
                fc_clims.append(fc_clim)
                tr_clims.append(tr_clim)
            clim_forecast_seq = np.stack(fc_clims, axis=0).astype(np.float32)
            clim_truth_seq = np.stack(tr_clims, axis=0).astype(np.float32)
            forecast = forecast - clim_forecast_seq[np.newaxis, :, :, :]
            tp_data = tp_data - clim_forecast_seq
            if not direct_target:
                truth = truth - clim_truth_seq
            if not hasattr(self, '_anomaly_printed'):
                self._anomaly_printed = True
                self._sample_log(f"[距平] 逐时效气候态: fc均值={np.mean(clim_forecast_seq):.4f}, tr均值={np.mean(clim_truth_seq):.4f}")

        # 7. 归一化处理（距平模式下对距平值归一化）
        forecast = self.normalize(forecast, "forecast")
        baseline = self.normalize(direct_baseline if direct_target else tp_data, "forecast")
        truth = self.normalize(truth, "truth")

        # 打印归一化后的数据统计信息，便于调试（仅首次）
        if hasattr(self, '_first_item_processed') and self._first_item_processed:
            self._sample_log(f"[真值处理] 归一化后真值数据统计 - 均值: {np.mean(truth):.6f}, 标准差: {np.std(truth):.6f}, 最小值: {np.min(truth):.6f}, 最大值: {np.max(truth):.6f}")

        # 5. 调整维度顺序：(10, T, lat, lon) -> (T, 10, lat, lon)，时间为第一维，成员作为通道
        # forecast: (10, T, H, W) -> (T, 10, H, W)，truth: (T, H, W) -> (T, 1, H, W)
        if len(forecast.shape) == 4:  # 10个成员
            T_steps = forecast.shape[1]
            forecast = np.transpose(forecast, (1, 0, 2, 3))  # (T, 10, H, W)
            raw_ensemble = np.transpose(raw_ensemble, (1, 0, 2, 3))  # (T, 10, H, W)
            raw_forecast = np.expand_dims(raw_forecast, axis=1)  # (T, 1, H, W)
            truth = np.expand_dims(truth, axis=1)  # (T, 1, H, W)
            raw_truth = np.expand_dims(raw_truth, axis=1)  # (T, 1, H, W)
        else:  # 1个成员（均值）
            T_steps = forecast.shape[0]
            forecast = np.expand_dims(forecast, axis=1)  # (T, 1, H, W)
            raw_forecast = np.expand_dims(raw_forecast, axis=1)  # (T, 1, H, W)
            raw_ensemble = np.expand_dims(raw_ensemble, axis=1)  # (T, 1, H, W)
            truth = np.expand_dims(truth, axis=1)  # (T, 1, H, W)
            raw_truth = np.expand_dims(raw_truth, axis=1)  # (T, 1, H, W)

        baseline = np.expand_dims(baseline, axis=1)

        # 构建逐时效气候态张量，用于物理空间损失和推理还原。
        clim_truth_tensor = None
        clim_forecast_tensor = None
        if self.use_anomaly and clim_truth_seq is not None:
            if direct_target:
                clim_truth_seq = np.zeros_like(clim_truth_seq)  # direct-mm decoder adds no climatology
            clim_truth_tensor = torch.from_numpy(clim_truth_seq[:, np.newaxis, :, :].copy())
            clim_forecast_tensor = torch.from_numpy(clim_forecast_seq[:, np.newaxis, :, :].copy())

        # 6. 转为Tensor
        forecast = torch.from_numpy(forecast)
        truth = torch.from_numpy(truth)
        baseline = torch.from_numpy(baseline.astype(np.float32))
        raw_forecast = torch.from_numpy(raw_forecast)
        raw_truth = torch.from_numpy(raw_truth)
        raw_ensemble = torch.from_numpy(raw_ensemble)

        # 5. 处理陆地掩码
        land_mask_tensor = None
        if self.land_mask is not None:
            land_mask_tensor = torch.from_numpy(self.land_mask.astype(np.float32))

        result = {
            "forecast": forecast,
            "raw_forecast": raw_forecast,
            "raw_ensemble": raw_ensemble,
            "truth": truth,
            "baseline": baseline,
            "raw_baseline": torch.from_numpy(
                direct_baseline[:, np.newaxis].astype(np.float32)) if direct_target else raw_forecast,
            "raw_truth": raw_truth,
            "init_date": sample["init_date"],
            "target_dates": sample["target_dates"]
        }
        from data.forecast_context import forecast_context
        result['forecast_context'] = forecast_context(
            sample['target_dates'][:len(forecast)],
            self.forecast_lats_region, self.forecast_lons_region, raw_ensemble)
        if result['forecast_context'].shape[-2:] != forecast.shape[-2:]:
            raise ValueError('Forecast coordinates do not match the actual model grid')

        if clim_truth_tensor is not None:
            result["clim_truth"] = clim_truth_tensor
            result["clim_forecast"] = clim_forecast_tensor
        
        if land_mask_tensor is not None:
            result["land_mask"] = land_mask_tensor
        
        return result
