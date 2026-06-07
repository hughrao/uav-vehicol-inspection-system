# UAVsimulate — 无人机巡检仿真系统

> 基于优先级的基站聚类与混合群智能算法的无人机巡检路径规划仿真平台
>
> 毕设项目 | Graduation Thesis Project

## 项目概述

本项目针对山区无人机基站巡检场景，构建了一套完整的仿真与优化系统。系统包含基站点布局、道路网络建模、三维地形生成、优先级感知聚类算法、群智能路径规划算法及多场景对比分析等模块。

**地图范围**：36 km × 24 km | **海拔范围**：80 m ~ 2280 m | **基站数量**：50 个（三级优先级）

---

## 项目结构

```
UAVsimulate/
├── station_data.py              # 基站数据定义（50 个基站，3 级优先级）
├── road_network.py              # 道路网络建模（节点/路径定义、Catmull-Rom 插值、最近点查询）
├── uav_map.py                   # Tkinter 交互式地图 GUI（地形渲染、道路绘制、基站可视化）
├── priority_kmeans.py           # 优先级感知的 K-Means / K-Medoids 聚类算法
├── kmeans_stop_points.py        # K-Means 停靠点计算工具（含道路匹配）
├── kmeans_compare.py            # 优先级 K-Means vs 普通 K-Means 对比实验
├── kmedoids_compare.py          # 优先级 K-Medoids vs 普通 K-Medoids 对比实验
├── aco_route.py                 # 蚁群算法 (ACO) 道路网络车辆路径规划
├── hybrid_gwo_aco_3d.py        # 混合 ACO-GWO 算法三维 UAV 路径规划（地形感知）
├── comparison_figure.py        # 三场景对比图（基线/拥堵/恶劣天气）
├── metrics_bar_chart.py         # DRL 动态调度 vs 传统静态算法指标对比柱状图
├── *.png                        # 各模块生成的对比图和结果图
└── __pycache__/                 # Python 缓存
```

---

## 模块详解

### 1. 数据层

#### [station_data.py](station_data.py) — 基站数据

定义 `BaseStation` 数据类（名称、坐标 x/y、优先级 priority），包含 50 个默认基站，分布在山脊、山谷、盆地等不同地形区域。优先级分为三级：

| 优先级 | 含义 | 数量 |
|--------|------|------|
| 1 | 最高优先级（核心基站） | 12 |
| 2 | 中等优先级 | 21 |
| 3 | 普通优先级 | 17 |

#### [road_network.py](road_network.py) — 道路网络

- 定义道路节点（57 个）和道路路径（21 条），覆盖全地图
- 使用 **Catmull-Rom 样条插值** 生成平滑道路曲线
- 提供最近点投影查询接口（点到道路最近点及距离）

### 2. 可视化

#### [uav_map.py](uav_map.py) — 交互式地图

基于 Tkinter 的 GUI 交互地图，展示：
- **地形层**：基于合成地形函数的高度颜色渐变渲染（从蓝色低海拔到米色高海拔）
- **道路层**：双线绘制（深色边缘 + 浅色路面），带样条平滑
- **基站层**：三角形(★1) / 圆形(★2) / 正方形(★3) 区分优先级
- **停靠点层**：十字标记表示聚类中心（K-Means 结果）
- 比例尺、网格线（每 4 km）、图例

运行方式：
```bash
python uav_map.py
```

### 3. 聚类算法

#### [priority_kmeans.py](priority_kmeans.py) — 核心聚类算法

实现了两种优先级感知的聚类算法：

**优先级加权 K-Means（Priority-Weighted K-Means）**：
- 使用加权距离度量：`d_weighted = euclidean_distance × priority_weight`
- K-Means++ 初始化（基于加权距离分布采样）
- 加权质心更新：高优先级基站对中心有更强拉力
- 参数：`DEFAULT_PRIORITY_DISTANCE_WEIGHTS = {1: 2.0, 2: 1.0, 3: 0.5}`

**优先级加权 K-Medoids（Priority-Weighted K-Medoids）**：
- 中心点必须选自道路网络节点（保证可达性）
- 站驱动的 K-Medoids++ 初始化（先在站点空间采样，再映射到最近路网节点）
- 碰撞避免机制（不同簇选取不同候选节点）

输出 `StopPointCluster` 对象，包含簇中心坐标、成员站点列表、代表性站点、加权代价等。

#### [kmeans_compare.py](kmeans_compare.py) — K-Means 对比实验

对比**优先级感知 K-Means** 与 **普通 K-Means**（均匀权重）在同一数据集上的表现：

- 左右双面板可视化（簇中心位移、道路投影距离）
- 控制台输出指标对比表（加权总代价、平均道路距离、中心偏移）
- 输出图：`kmeans_compare.png`

```bash
python kmeans_compare.py --k 6 --seed 7
```

#### [kmedoids_compare.py](kmedoids_compare.py) — K-Medoids 对比实验

对比**有/无优先级权重的 K-Medoids**：

- 双面板可视化（左侧无优先级，右侧有优先级）
- 统计 P1 站点到中心的最大/平均距离
- 输出图：`kmedoids_compare.png`

```bash
python kmedoids_compare.py --k 6 --seed 7
```

#### [kmeans_stop_points.py](kmeans_stop_points.py) — 停靠点工具

命令行工具，计算 K-Means 停靠点并匹配到最近道路点：

```bash
python kmeans_stop_points.py --k 6 --output-plot kmeans_stop_points.png
```

支持 CSV 导入/导出、自定义优先级权重。

### 4. 路径规划算法

#### [aco_route.py](aco_route.py) — 蚁群算法 (ACO) 路径规划

在道路网络上规划巡检车辆路径：

- **K-Medoids** 确定道路上的停靠点（medoid 节点）
- **Dijkstra** 计算停靠点间最短路径
- **ACO（蚁群优化）** 求解 TSP（最小化总行驶距离）
  - 参数可调：蚁群数量、迭代次数、信息素权重 α、启发式权重 β、蒸发率
- 高亮绘制 ACO 最优路线及行驶方向箭头

```bash
python aco_route.py --k 6 --ants 30 --aco-iter 300
```

输出图：`aco_route.png`

#### [hybrid_gwo_aco_3d.py](hybrid_gwo_aco_3d.py) — 混合 ACO-GWO 三维路径规划

**核心算法贡献**：混合蚁群-灰狼优化算法，综合三维地形与基站优先级进行 UAV 巡检路径规划。

**特点**：
- **三维地形感知**：路径代价 = 3D 距离 + 爬升惩罚（不单纯优化 2D 距离）
- **优先级奖励**：高优先级站点获得更多访问奖励
- **混合策略**：
  - ACO 作为主要优化器，利用信息素引导搜索
  - GWO（灰狼优化器）作为多样性注入器，帮助跳出局部最优
  - 狼-信息素仅在 α 狼严格优于最优蚁时沉积
  - 最佳蚁注入到最弱狼中，维持种群多样性
  - 停滞检测 + α 狼溶液扰动信息素场
- **2-opt 局部搜索**加速收敛
- **支持 3 种高度模式**：地形跟随、巡航高度、平滑包络

```bash
# 运行混合 ACO-GWO
python hybrid_gwo_aco_3d.py --clusters 6 --iterations 100 --wolves 18 --ants 24

# 对比模式：纯 ACO vs 混合 ACO-GWO
python hybrid_gwo_aco_3d.py --compare
```

输出图：`hybrid_gwo_aco_cluster_3d.png`、`aco_vs_hybrid_c3.png`、`aco_vs_hybrid_energy.png`

### 5. 综合对比

#### [comparison_figure.py](comparison_figure.py) — 三场景对比

生成三个典型运行场景的对比图：

| 场景 | P_min | K | 含义 |
|------|-------|---|------|
| Baseline（基线） | 3（全站） | 8 | 标准运营，覆盖所有 50 个基站 |
| Congestion（拥堵） | 2（中高优） | 5 | 通信拥堵，仅巡检优先 1+2 的 ~30 站 |
| Severe Weather（恶劣天气） | 1（最高优） | 3 | 极端天气，仅巡检 12 个最高优先级核心站 |

```bash
python comparison_figure.py
```

输出图：`comparison_figure.png`

#### [metrics_bar_chart.py](metrics_bar_chart.py) — 指标对比柱状图

DRL 动态调度 vs 传统静态算法在三个维度的对比：

- **核心基站覆盖率**：91.8% vs 67.5%（**+36%**）
- **系统安全存活率**：95.4% vs 72.3%（**+32%**）
- **任务执行总成本**：458.2 vs 817.6（**-44%**）

```bash
python metrics_bar_chart.py
```

输出图：`metrics_bar_chart.png`

---

## 技术栈

| 类别 | 技术 |
|------|------|
| 语言 | Python 3.7+ |
| GUI | Tkinter |
| 可视化 | Matplotlib（2D/3D）、NumPy |
| 算法 | K-Means、K-Medoids、ACO (蚁群优化)、GWO (灰狼优化)、Dijkstra |
| 数据结构 | Data Classes、类型标注 |

---

## 快速开始

### 环境要求

```bash
pip install matplotlib numpy
```

### 运行交互式地图

```bash
python uav_map.py
```

### 运行完整的聚类对比实验

```bash
# K-Means 对比（优先级 vs 普通）
python kmeans_compare.py --k 6

# K-Medoids 对比（优先级 vs 普通）
python kmedoids_compare.py --k 6

# 停靠点计算 + 道路匹配
python kmeans_stop_points.py --k 6
```

### 运行路径规划实验

```bash
# ACO 路径规划
python aco_route.py --k 6 --ants 30 --aco-iter 300

# 混合 ACO-GWO 三维路径规划
python hybrid_gwo_aco_3d.py --clusters 6 --iterations 100

# 纯 ACO vs ACO-GWO 对比
python hybrid_gwo_aco_3d.py --compare
```

### 运行综合评估

```bash
# 三场景对比
python comparison_figure.py

# 指标对比
python metrics_bar_chart.py
```

---

## 算法流程概览

```
基站数据 (50 个, 3 级优先级)
        │
        ▼
优先级感知 K-Means / K-Medoids 聚类
        │
        ▼
确定 K 个停靠点 (Stop Points)
        │
        ▼
┌───────┴────────────────────────┐
│  道路网络                         │
│  ┌─────────────────────────┐    │
│  │ Dijkstra 最短路径计算    │    │
│  └───────────┬─────────────┘    │
│              ▼                   │
│  停靠点间距离矩阵                 │
│              │                   │
│    ┌─────────┴─────────┐        │
│    ▼                   ▼         │
│  ACO (TSP 求解)    ACO-GWO      │
│  (道路网络)        (3D 地形)     │
│    │                   │         │
│    ▼                   ▼         │
│  最优巡检路径      三维飞行路径   │
└──────────────────────────────────┘
```

---

## 核心创新点

1. **优先级感知聚类**：在 K-Means/K-Medoids 中引入优先级权重，使高优先级基站获得更优的停靠点位置
2. **K-Medoids + 道路网络**：将聚类中心强制约束在道路节点上，保证巡检车辆可达性
3. **混合 ACO-GWO 算法**：融合蚁群算法的收敛性与灰狼算法的多样性，有效避免局部最优
4. **三维地形感知路径规划**：路径代价考虑 3D 距离和爬升惩罚，而非简单的 2D 欧氏距离
5. **多场景自适应**：根据通信状况、天气条件动态调整巡检范围（P_min 和 K 参数）

---

## 输出图表说明

| 图表文件 | 生成脚本 | 内容说明 |
|----------|----------|----------|
| `kmeans_compare.png` | `kmeans_compare.py` | 优先级 K-Means vs 普通 K-Means 双面板对比 |
| `kmedoids_compare.png` | `kmedoids_compare.py` | 优先级 K-Medoids vs 普通 K-Medoids 双面板对比 |
| `kmeans_stop_points.png` | `kmeans_stop_points.py` | 停靠点与最近道路点匹配图 |
| `aco_route.png` | `aco_route.py` | ACO 最优路线图（道路网络高亮） |
| `hybrid_gwo_aco_cluster_3d.png` | `hybrid_gwo_aco_3d.py` | 三维地形 + UAV 路径图 |
| `aco_vs_hybrid_c3.png` | `hybrid_gwo_aco_3d.py --compare` | 纯 ACO vs ACO-GWO 三维对比 |
| `aco_vs_hybrid_energy.png` | `hybrid_gwo_aco_3d.py --compare` | 纯 ACO vs ACO-GWO 能耗对比 |
| `comparison_figure.png` | `comparison_figure.py` | 三场景（基线/拥堵/恶劣天气）对比 |
| `metrics_bar_chart.png` | `metrics_bar_chart.py` | DRL vs 传统算法指标对比 |

---

## License

本项目为毕业设计学术用途，仅供学习参考。
