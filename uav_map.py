import math
import tkinter as tk

from priority_kmeans import DEFAULT_PRIORITY_DISTANCE_WEIGHTS, run_priority_kmeans
from station_data import BaseStation, DEFAULT_STATIONS, clone_stations


MAP_WIDTH = 36000
MAP_HEIGHT = 24000
BACKGROUND = "#d7e1c8"
ALTITUDE_MIN = 80
ALTITUDE_MAX = 2280
DEFAULT_STOP_POINT_COUNT = 6
DEFAULT_STOP_POINT_SEED = 7


class UAVMapApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("UAV 巡检地图")
        self.root.geometry("1440x900")
        self.root.minsize(1080, 720)
        self.root.configure(bg="#f1efe6")

        self.scale = 0.03
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.terrain_signature = None
        self.terrain_photo = None

        self.terrain = self.build_terrain()
        self.roads = self.build_roads()
        self.stations = self.build_stations()
        self.stop_clusters = self.build_stop_clusters()

        self.build_layout()
        self.bind_events()

        self.root.after(80, self.fit_map)

    def build_layout(self) -> None:
        outer = tk.Frame(self.root, bg="#f1efe6")
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        sidebar = tk.Frame(outer, width=300, bg="#f8f5ed", highlightthickness=1, highlightbackground="#d2c8b4")
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)

        title = tk.Label(
            sidebar,
            text="无人机巡检地图",
            bg="#f8f5ed",
            fg="#2d352c",
            font=("Microsoft YaHei UI", 20, "bold"),
        )
        title.pack(anchor="w", padx=18, pady=(18, 10))

        desc = (
            "地图范围：36 km × 24 km\n"
            "地形颜色表示海拔渐变\n"
            "视图固定显示，不可拖动缩放"
        )
        tk.Label(
            sidebar,
            text=desc,
            justify="left",
            bg="#f8f5ed",
            fg="#4f5d4d",
            font=("Microsoft YaHei UI", 11),
            wraplength=250,
        ).pack(anchor="w", padx=18, pady=(0, 18))

        self.build_legend(sidebar)

        tip = "优先级 1 / 2 / 3 基站分别用三角形、圆形、正方形表示，山脊区域也布置了巡检基站。"
        tk.Label(
            sidebar,
            text=tip,
            justify="left",
            bg="#f8f5ed",
            fg="#6d7462",
            font=("Microsoft YaHei UI", 10),
            wraplength=250,
        ).pack(anchor="w", padx=18, pady=14)

        canvas_wrap = tk.Frame(outer, bg="#c8d3be", highlightthickness=1, highlightbackground="#9daf98")
        canvas_wrap.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(
            canvas_wrap,
            bg=BACKGROUND,
            highlightthickness=0,
            cursor="arrow",
        )
        self.canvas.pack(fill="both", expand=True)

    def build_legend(self, parent: tk.Frame) -> None:
        section = tk.Frame(parent, bg="#f8f5ed")
        section.pack(fill="x", padx=18)

        tk.Label(
            section,
            text="海拔图例",
            bg="#f8f5ed",
            fg="#334231",
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        terrain_items = [
            (self.altitude_color(180), "80 - 250 m"),
            (self.altitude_color(420), "250 - 550 m"),
            (self.altitude_color(800), "550 - 950 m"),
            (self.altitude_color(1250), "950 - 1450 m"),
            (self.altitude_color(1750), "1450 - 1900 m"),
            (self.altitude_color(2140), "1900 - 2280 m"),
        ]
        for color, label in terrain_items:
            row = tk.Frame(section, bg="#f8f5ed")
            row.pack(fill="x", pady=3)
            swatch = tk.Canvas(row, width=28, height=16, bg="#f8f5ed", highlightthickness=0)
            swatch.pack(side="left")
            swatch.create_rectangle(2, 2, 26, 14, fill=color, outline="#6f7667")
            tk.Label(
                row,
                text=label,
                bg="#f8f5ed",
                fg="#4f5d4d",
                font=("Microsoft YaHei UI", 10),
            ).pack(side="left", padx=8)

        tk.Label(
            section,
            text="基站优先级",
            bg="#f8f5ed",
            fg="#334231",
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(anchor="w", pady=(18, 10))

        station_items = [
            ("triangle", "#e4572e", "优先级 1"),
            ("circle", "#2e86ab", "优先级 2"),
            ("square", "#5b8c3d", "优先级 3"),
        ]
        for shape, color, label in station_items:
            row = tk.Frame(section, bg="#f8f5ed")
            row.pack(fill="x", pady=3)
            icon = tk.Canvas(row, width=28, height=18, bg="#f8f5ed", highlightthickness=0)
            icon.pack(side="left")
            if shape == "triangle":
                icon.create_polygon(14, 2, 2, 16, 26, 16, fill=color, outline="#2f2f2f")
            elif shape == "circle":
                icon.create_oval(4, 2, 24, 16, fill=color, outline="#2f2f2f")
            else:
                icon.create_rectangle(5, 3, 23, 16, fill=color, outline="#2f2f2f")
            tk.Label(
                row,
                text=label,
                bg="#f8f5ed",
                fg="#4f5d4d",
                font=("Microsoft YaHei UI", 10),
            ).pack(side="left", padx=8)

        row = tk.Frame(section, bg="#f8f5ed")
        row.pack(fill="x", pady=(10, 3))
        icon = tk.Canvas(row, width=28, height=18, bg="#f8f5ed", highlightthickness=0)
        icon.pack(side="left")
        icon.create_oval(6, 3, 22, 15, fill="#fff5ce", outline="#7a5417", width=2)
        icon.create_line(14, 1, 14, 17, fill="#7a5417", width=1)
        icon.create_line(2, 9, 26, 9, fill="#7a5417", width=1)
        tk.Label(
            row,
            text="Stop point",
            bg="#f8f5ed",
            fg="#4f5d4d",
            font=("Microsoft YaHei UI", 10),
        ).pack(side="left", padx=8)

    def bind_events(self) -> None:
        self.canvas.bind("<Configure>", lambda _event: self.fit_map())

    def build_terrain(self):
        return {
            "min_altitude": ALTITUDE_MIN,
            "max_altitude": ALTITUDE_MAX,
            "stops": [
                (80, (88, 144, 196)),
                (260, (113, 172, 118)),
                (560, (154, 188, 104)),
                (950, (197, 181, 109)),
                (1350, (182, 151, 95)),
                (1750, (141, 112, 78)),
                (2280, (223, 216, 207)),
            ],
        }

    def sample_height(self, x: float, y: float) -> float:
        nx = x / MAP_WIDTH
        ny = y / MAP_HEIGHT

        basin = -0.52 * math.exp(-(((nx - 0.13) ** 2) / 0.010 + ((ny - 0.57) ** 2) / 0.028))
        plateau = 0.22 * math.sin(nx * math.pi * 1.9 - 0.7) + 0.18 * math.cos(ny * math.pi * 2.5 + 0.45)
        ridge_main = 0.42 * math.exp(-(((nx - 0.69) ** 2) / 0.018 + ((ny - 0.34) ** 2) / 0.024))
        ridge_east = 0.50 * math.exp(-(((nx - 0.83) ** 2) / 0.012 + ((ny - 0.74) ** 2) / 0.025))
        ridge_north = 0.34 * math.exp(-(((nx - 0.46) ** 2) / 0.016 + ((ny - 0.15) ** 2) / 0.019))
        ridge_south = 0.28 * math.exp(-(((nx - 0.36) ** 2) / 0.022 + ((ny - 0.81) ** 2) / 0.032))
        long_wave = 0.14 * math.sin((nx * 1.35 + ny * 0.85) * math.pi * 2.6)
        micro = (
            0.08 * math.sin(nx * math.pi * 12.5 + ny * math.pi * 6.4)
            + 0.05 * math.cos(nx * math.pi * 18.0 - ny * math.pi * 11.0)
            + 0.03 * math.sin((nx * 0.6 + ny * 1.1) * math.pi * 28.0)
        )

        value = basin + plateau + ridge_main + ridge_east + ridge_north + ridge_south + long_wave + micro
        return max(-1.0, min(1.0, value))

    def elevation_to_altitude(self, elevation: float) -> float:
        normalized = (elevation + 1.0) * 0.5
        return ALTITUDE_MIN + normalized * (ALTITUDE_MAX - ALTITUDE_MIN)

    def terrain_rgb(self, elevation: float):
        altitude = self.elevation_to_altitude(elevation)
        stops = self.terrain["stops"]
        for index in range(len(stops) - 1):
            alt0, color0 = stops[index]
            alt1, color1 = stops[index + 1]
            if altitude <= alt1:
                ratio = (altitude - alt0) / (alt1 - alt0)
                return (
                    int(color0[0] + (color1[0] - color0[0]) * ratio),
                    int(color0[1] + (color1[1] - color0[1]) * ratio),
                    int(color0[2] + (color1[2] - color0[2]) * ratio),
                )
        return stops[-1][1]

    def altitude_color(self, altitude: float) -> str:
        r, g, b = self.terrain_rgb(((altitude - ALTITUDE_MIN) / (ALTITUDE_MAX - ALTITUDE_MIN)) * 2 - 1)
        return f"#{r:02x}{g:02x}{b:02x}"

    def terrain_color(self, elevation: float) -> str:
        r, g, b = self.terrain_rgb(elevation)
        return f"#{r:02x}{g:02x}{b:02x}"

    def build_roads(self):
        nodes = {
            "A0": (0, 11000),
            "A1": (4200, 10600),
            "A2": (9000, 10350),
            "A3": (14000, 10450),
            "A4": (19500, 10800),
            "A5": (24800, 10650),
            "A6": (30100, 9950),
            "A7": (36000, 9300),
            "B0": (9800, 0),
            "B1": (10000, 2800),
            "B2": (10800, 6300),
            "B3": (12100, 9800),
            "B4": (14000, 10450),
            "B5": (15100, 13800),
            "B6": (15800, 17600),
            "B7": (16400, 21400),
            "B8": (16800, 24000),
            "C0": (0, 4200),
            "C1": (4200, 5200),
            "C2": (8600, 7100),
            "C3": (12100, 9800),
            "C4": (16500, 12100),
            "C5": (21200, 14500),
            "C6": (26000, 16900),
            "C7": (31500, 19200),
            "C8": (36000, 21000),
            "D0": (0, 18800),
            "D1": (4200, 18000),
            "D2": (8200, 16800),
            "D3": (11800, 15200),
            "D4": (15100, 13800),
            "D5": (19200, 12600),
            "D6": (23800, 12200),
            "D7": (28700, 12800),
            "D8": (34000, 14600),
            "D9": (36000, 15200),
            "E0": (25500, 0),
            "E1": (26800, 2200),
            "E2": (28700, 4600),
            "E3": (31500, 7200),
            "E4": (33800, 8500),
            "G0": (0, 1700),
            "G1": (3600, 2100),
            "G2": (7200, 1800),
            "G3": (9800, 0),
            "H0": (9800, 0),
            "H1": (13200, 1400),
            "H2": (17800, 1900),
            "H3": (22400, 1300),
            "H4": (25500, 0),
            "J1": (17600, 3400),
            "J2": (17000, 5200),
            "J3": (16900, 7100),
            "J4": (17600, 8800),
            "J5": (18600, 9850),
            "K1": (27300, 6000),
            "K2": (25700, 7600),
            "K3": (24400, 9300),
            "I0": (25500, 0),
            "I1": (28700, 1200),
            "I2": (31800, 2300),
            "I3": (34200, 1700),
            "I4": (36000, 2400),
            "F1": (6100, 8200),
            "F2": (10300, 12900),
            "F3": (22000, 12300),
            "F4": (26700, 12800),
            "F5": (28600, 14900),
            "F6": (9800, 18800),
            "F7": (25700, 14200),
            "F8": (28400, 16500),
            "F9": (5200, 8700),
            "L1": (19300, 22300),
            "L2": (23000, 23200),
            "L3": (26700, 22900),
            "L4": (29600, 21400),
        }

        road_paths = [
            ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"],
            ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"],
            ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
            ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9"],
            ["E0", "E1", "E2", "E3", "E4", "A7"],
            ["A1", "F1", "B3"],
            ["A2", "F2", "D4"],
            ["A4", "F3", "C5"],
            ["A5", "F4", "F5", "C6"],
            ["D2", "F6", "B6"],
            ["D6", "F7", "F8", "C7"],
            ["C1", "F9", "D1"],
            ["G0", "G1", "G2", "G3"],
            ["H0", "H1", "H2", "H3", "H4"],
            ["I0", "I1", "I2", "I3", "I4"],
            ["H2", "J1", "J2", "J3", "J4", "J5", "A4"],
            ["E2", "K1", "K2", "K3", "A5"],
            ["G2", "B1"],
            ["H2", "B1", "E1"],
            ["I2", "E2"],
            ["B7", "L1", "L2", "L3", "L4", "C7"],
        ]

        roads = []
        for node_names in road_paths:
            points = [nodes[name] for name in node_names]
            roads.append({"points": self.interpolate_path(points, 20)})
        return roads

    def interpolate_path(self, points, steps_per_segment):
        if len(points) < 2:
            return points[:]
        expanded = [points[0], *points, points[-1]]
        result = []
        for idx in range(1, len(expanded) - 2):
            p0 = expanded[idx - 1]
            p1 = expanded[idx]
            p2 = expanded[idx + 1]
            p3 = expanded[idx + 2]
            for step in range(steps_per_segment):
                t = step / steps_per_segment
                t2 = t * t
                t3 = t2 * t
                x = 0.5 * (
                    (2 * p1[0])
                    + (-p0[0] + p2[0]) * t
                    + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                    + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
                )
                y = 0.5 * (
                    (2 * p1[1])
                    + (-p0[1] + p2[1]) * t
                    + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                    + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
                )
                result.append((x, y))
        result.append(points[-1])
        return result

    def build_stations(self):
        return clone_stations(DEFAULT_STATIONS)

    def build_stop_clusters(self):
        return run_priority_kmeans(
            stations=self.stations,
            k=DEFAULT_STOP_POINT_COUNT,
            priority_distance_weights=dict(DEFAULT_PRIORITY_DISTANCE_WEIGHTS),
            seed=DEFAULT_STOP_POINT_SEED,
        )

    def fit_map(self) -> None:
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        if width <= 1 or height <= 1:
            return
        padding = 80
        self.scale = min((width - padding) / MAP_WIDTH, (height - padding) / MAP_HEIGHT)
        self.offset_x = (width - MAP_WIDTH * self.scale) / 2
        self.offset_y = (height - MAP_HEIGHT * self.scale) / 2
        self.redraw()

    def to_screen(self, x: float, y: float):
        return x * self.scale + self.offset_x, y * self.scale + self.offset_y

    def redraw(self) -> None:
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        self.draw_terrain()
        self.draw_grid()
        self.draw_roads()
        self.draw_stations()
        self.draw_stop_points()
        self.draw_scale()

    def draw_terrain(self) -> None:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        factor = 2 if max(width, height) <= 1600 else 3
        image_width = max(1, width // factor + 1)
        image_height = max(1, height // factor + 1)
        signature = (image_width, image_height, factor, round(self.scale, 5), round(self.offset_x, 1), round(self.offset_y, 1))
        if signature != self.terrain_signature or self.terrain_photo is None:
            ppm_header = f"P6 {image_width} {image_height} 255\n".encode("ascii")
            pixels = bytearray(image_width * image_height * 3)
            index = 0
            for screen_y in range(image_height):
                world_y = min(
                    MAP_HEIGHT,
                    max(0.0, ((screen_y * factor + factor * 0.5) - self.offset_y) / self.scale),
                )
                for screen_x in range(image_width):
                    world_x = min(
                        MAP_WIDTH,
                        max(0.0, ((screen_x * factor + factor * 0.5) - self.offset_x) / self.scale),
                    )
                    red, green, blue = self.terrain_rgb(self.sample_height(world_x, world_y))
                    pixels[index] = red
                    pixels[index + 1] = green
                    pixels[index + 2] = blue
                    index += 3
            base_image = tk.PhotoImage(data=ppm_header + bytes(pixels), format="PPM")
            self.terrain_photo = base_image.zoom(factor, factor) if factor > 1 else base_image
            self.terrain_signature = signature
        self.canvas.create_image(0, 0, image=self.terrain_photo, anchor="nw")

    def draw_grid(self) -> None:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        step = 4000
        for x in range(0, MAP_WIDTH + 1, step):
            sx0, sy0 = self.to_screen(x, 0)
            sx1, sy1 = self.to_screen(x, MAP_HEIGHT)
            if sx0 < -60 or sx0 > width + 60:
                continue
            self.canvas.create_line(sx0, sy0, sx1, sy1, fill="#ffffff", width=1, dash=(4, 6), stipple="gray50")
            if 0 <= sx0 <= width:
                self.canvas.create_text(
                    sx0 + 6,
                    18,
                    text=f"{x // 1000} km",
                    anchor="nw",
                    fill="#4d5c4a",
                    font=("Consolas", 10),
                )
        for y in range(0, MAP_HEIGHT + 1, step):
            sx0, sy0 = self.to_screen(0, y)
            sx1, sy1 = self.to_screen(MAP_WIDTH, y)
            if sy0 < -40 or sy0 > height + 40:
                continue
            self.canvas.create_line(sx0, sy0, sx1, sy1, fill="#ffffff", width=1, dash=(4, 6), stipple="gray50")
            if 0 <= sy0 <= height:
                self.canvas.create_text(
                    10,
                    sy0 - 4,
                    text=f"{y // 1000} km",
                    anchor="sw",
                    fill="#4d5c4a",
                    font=("Consolas", 10),
                )

    def draw_roads(self) -> None:
        edge_width = max(1.8, self.scale * 120)
        road_width = max(1.0, self.scale * 72)
        for road in self.roads:
            screen_points = []
            for x, y in road["points"]:
                sx, sy = self.to_screen(x, y)
                screen_points.extend((sx, sy))
            self.canvas.create_line(
                screen_points,
                fill="#6f6559",
                width=edge_width,
                smooth=True,
                splinesteps=24,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )
            self.canvas.create_line(
                screen_points,
                fill="#d6c7ae",
                width=road_width,
                smooth=True,
                splinesteps=24,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )

    def draw_stations(self) -> None:
        color_map = {1: "#e4572e", 2: "#2e86ab", 3: "#5b8c3d"}
        for station in self.stations:
            sx, sy = self.to_screen(station.x, station.y)
            size = max(4.8, min(9.2, self.scale * 210))
            color = color_map[station.priority]

            if station.priority == 1:
                points = [sx, sy - size, sx - size * 0.95, sy + size * 0.8, sx + size * 0.95, sy + size * 0.8]
                self.canvas.create_polygon(points, fill=color, outline="#1f1f1f", width=1.0)
            elif station.priority == 2:
                self.canvas.create_oval(sx - size, sy - size, sx + size, sy + size, fill=color, outline="#1f1f1f", width=1.0)
            else:
                self.canvas.create_rectangle(
                    sx - size,
                    sy - size,
                    sx + size,
                    sy + size,
                    fill=color,
                    outline="#1f1f1f",
                    width=1.0,
                )

            if self.scale >= 0.024 or station.priority == 1:
                self.canvas.create_text(
                    sx + size + 4,
                    sy - size - 2,
                    text=station.name,
                    anchor="sw",
                    fill="#1f2b1d",
                    font=("Microsoft YaHei UI", 8, "bold"),
                )

    def draw_stop_points(self) -> None:
        for cluster in self.stop_clusters:
            sx, sy = self.to_screen(cluster.center_x, cluster.center_y)
            radius = max(7.0, min(13.0, self.scale * 260))
            self.canvas.create_oval(
                sx - radius,
                sy - radius,
                sx + radius,
                sy + radius,
                fill="#fff5ce",
                outline="#7a5417",
                width=2.2,
            )
            self.canvas.create_line(sx, sy - radius - 3, sx, sy + radius + 3, fill="#7a5417", width=1.4)
            self.canvas.create_line(sx - radius - 3, sy, sx + radius + 3, sy, fill="#7a5417", width=1.4)
            self.canvas.create_text(
                sx + radius + 5,
                sy - radius - 2,
                text="T{0}".format(cluster.cluster_id),
                anchor="sw",
                fill="#5c3d0a",
                font=("Consolas", 9, "bold"),
            )

    def draw_scale(self) -> None:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        bar_world = 5000
        bar_px = bar_world * self.scale
        if bar_px < 60:
            bar_world = 10000
            bar_px = bar_world * self.scale

        x0 = width - bar_px - 60
        y0 = height - 44
        self.canvas.create_rectangle(x0 - 12, y0 - 18, x0 + bar_px + 12, y0 + 18, fill="#f4f0e4", outline="#c3b89e")
        self.canvas.create_line(x0, y0, x0 + bar_px, y0, fill="#312c28", width=4)
        self.canvas.create_line(x0, y0 - 8, x0, y0 + 8, fill="#312c28", width=3)
        self.canvas.create_line(x0 + bar_px, y0 - 8, x0 + bar_px, y0 + 8, fill="#312c28", width=3)
        self.canvas.create_text(
            x0 + bar_px / 2,
            y0 - 12,
            text=f"{bar_world // 1000} km",
            fill="#413c35",
            font=("Consolas", 11, "bold"),
        )


def main() -> None:
    root = tk.Tk()
    app = UAVMapApp(root)
    app.redraw()
    root.mainloop()


if __name__ == "__main__":
    main()
