import sys
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from analyzer import MapAnalyzer, PathGraph
from pathfinder import PathFinder
from visualizer import Visualizer


class MapCanvas(QWidget):
    point_selected = None

    def __init__(self, parent=None):
        super().__init__(parent)

        self.image = None
        self.graph = None
        self.visualizer = None
        self.start_node = None
        self.goal_node = None
        self.wall_mode = False
        self.wall_thickness = 7
        self.wall_strokes = []
        self.current_stroke = None
        self.is_drawing = False

        self.setMinimumSize(800, 600)

    def set_image(self, image):
        self.image = image
        self.update()

    def set_graph(self, graph: PathGraph):
        self.graph = graph
        self.visualizer = Visualizer(graph)
        self.update()

    def update_state(self, current_node, visited_node, path, path_cost=None):
        if self.visualizer is None:
            return

        self.visualizer.update(current_node, visited_node, path, path_cost)
        self.update()

    def set_wall_thickness(self, thickness):
        self.wall_thickness = max(1, int(thickness))
        self.update()

    def set_wall_mode(self, enabled):
        self.wall_mode = enabled

        if not enabled:
            self.is_drawing = False
            self.current_stroke = None

        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def clear_walls(self):
        self.wall_strokes.clear()
        self.current_stroke = None
        self.is_drawing = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self.wall_mode:
            point = self._image_point(event.position().toPoint())
            if point is None:
                return

            self.is_drawing = True
            self.current_stroke = [point]
            self.wall_strokes.append(self.current_stroke)
            self.update()
            return

        if self.graph is None:
            return

        point = self._image_point(event.position().toPoint())
        if point is None:
            return

        if self.point_selected is not None:
            self.point_selected(point[0], point[1])

    def mouseMoveEvent(self, event):
        if not self.wall_mode or not self.is_drawing or self.current_stroke is None:
            return

        point = self._image_point(event.position().toPoint())
        if point is None:
            return

        previous = self.current_stroke[-1]
        dx = point[0] - previous[0]
        dy = point[1] - previous[1]

        if dx * dx + dy * dy < 4:
            return

        self.current_stroke.append(point)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return

        if not self.wall_mode:
            return

        self.is_drawing = False
        self.current_stroke = None
        self.update()

    def create_wall_mask(self):
        if self.image is None:
            return None

        width = self.image.width()
        height = self.image.height()
        mask = np.zeros((height, width), dtype=np.uint8)

        for stroke in self.wall_strokes:
            if len(stroke) < 2:
                continue

            points = np.array(
                [[int(round(x)), int(round(y))] for x, y in stroke], dtype=np.int32
            )

            cv2.polylines(
                mask,
                [points],
                False,
                255,
                thickness=self.wall_thickness,
                lineType=cv2.LINE_AA,
            )

        return mask.astype(bool)

    def paintEvent(self, event):
        if self.image is None:
            return

        painter = QPainter(self)

        try:
            target = self._image_rect()

            painter.drawPixmap(target, QPixmap.fromImage(self.image))
            self._draw_walls(painter, target)

            if self.graph is None or self.visualizer is None:
                return

            scale_x = target.width() / self.image.width()
            scale_y = target.height() / self.image.height()

            self._draw_visited(painter, target, scale_x, scale_y)
            self._draw_best_path(painter, target, scale_x, scale_y)
            self._draw_current(painter, target, scale_x, scale_y)
            self._draw_marker(
                painter,
                target,
                scale_x,
                scale_y,
                self.start_node,
                QColor(0, 200, 0),
            )
            self._draw_marker(
                painter,
                target,
                scale_x,
                scale_y,
                self.goal_node,
                QColor(0, 100, 255),
            )

        finally:
            painter.end()

    def _draw_walls(self, painter, target):
        if not self.wall_strokes:
            return

        pen = QPen(QColor(255, 0, 0))
        scale = min(
            target.width() / self.image.width(),
            target.height() / self.image.height(),
        )
        pen.setWidth(max(1, int(round(self.wall_thickness * scale))))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

        painter.setPen(pen)

        for stroke in self.wall_strokes:
            if len(stroke) < 2:
                continue

            for index in range(len(stroke) - 1):
                x1, y1 = stroke[index]
                x2, y2 = stroke[index + 1]

                painter.drawLine(
                    int(target.left() + x1 * target.width() / self.image.width()),
                    int(target.top() + y1 * target.height() / self.image.height()),
                    int(target.left() + x2 * target.width() / self.image.width()),
                    int(target.top() + y2 * target.height() / self.image.height()),
                )

    def _draw_visited(self, painter, target, scale_x, scale_y):
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 200, 0, 100))

        for x, y in self.visualizer.visited_positions():
            px = target.left() + x * scale_x
            py = target.top() + y * scale_y
            painter.drawEllipse(int(px - 2), int(py - 2), 4, 4)

    def _draw_best_path(self, painter, target, scale_x, scale_y):
        path = self.visualizer.best_path_positions

        if len(path) < 2:
            return

        pen = QPen(QColor(255, 60, 60))
        pen.setWidth(max(3, int(min(scale_x, scale_y) * 0.8)))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        painter.setPen(pen)

        for index in range(len(path) - 1):
            x1, y1 = path[index]
            x2, y2 = path[index + 1]

            painter.drawLine(
                int(target.left() + x1 * scale_x),
                int(target.top() + y1 * scale_y),
                int(target.left() + x2 * scale_x),
                int(target.top() + y2 * scale_y),
            )

    def _draw_current(self, painter, target, scale_x, scale_y):
        position = self.visualizer.current_position

        if position is None:
            return

        x, y = position

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 140, 0))

        radius = max(4, int(min(scale_x, scale_y) * 1.5))

        painter.drawEllipse(
            int(target.left() + x * scale_x - radius),
            int(target.top() + y * scale_y - radius),
            radius * 2,
            radius * 2,
        )

    def _draw_marker(self, painter, target, scale_x, scale_y, node_id, color):
        if node_id is None:
            return

        node = self.graph.nodes.get(node_id)
        if node is None:
            return

        radius = max(7, int(min(scale_x, scale_y) * 2))

        painter.setPen(QPen(Qt.GlobalColor.white, 2))
        painter.setBrush(color)

        painter.drawEllipse(
            int(target.left() + node.x * scale_x - radius),
            int(target.top() + node.y * scale_y - radius),
            radius * 2,
            radius * 2,
        )

    def _image_rect(self):
        if self.image is None:
            return self.rect()

        image_ratio = self.image.width() / self.image.height()
        widget_ratio = self.width() / self.height()

        if image_ratio > widget_ratio:
            width = self.width()
            height = int(width / image_ratio)
        else:
            height = self.height()
            width = int(height * image_ratio)

        x = (self.width() - width) // 2
        y = (self.height() - height) // 2

        return self.rect().adjusted(x, y, x - self.width() + width, y - self.height() + height)

    def _image_point(self, position):
        target = self._image_rect()

        if not target.contains(position):
            return None

        x = (position.x() - target.left()) * self.image.width() / target.width()
        y = (position.y() - target.top()) * self.image.height() / target.height()

        return x, y


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("PathTrace")
        self.resize(1200, 850)

        self.analyzer = MapAnalyzer()
        self.pathfinder = PathFinder()

        self.graph = None
        self.image = None
        self.image_path = None

        self.search_iterator = None
        self.search_running = False
        self.search_paused = False
        self.search_finished = False
        self.recommended_wall_thickness = 7

        self.start_position = None
        self.goal_position = None

        self.canvas = MapCanvas()
        self.canvas.point_selected = self.points_selected

        self.open_button = QPushButton("이미지 열기")
        self.wall_button = QPushButton("벽 추가")
        self.wall_done_button = QPushButton("벽 추가 완료")
        self.clear_walls_button = QPushButton("벽 초기화")
        self.start_button = QPushButton("탐색 시작")
        self.pause_button = QPushButton("일시정지")
        self.resume_button = QPushButton("재개")
        self.stop_button = QPushButton("탐색 중단")
        self.restart_button = QPushButton("다시 시작")
        self.export_button = QPushButton("결과 내보내기")

        self.algorithm_box = QComboBox()
        self.algorithm_box.addItems(["BFS", "DFS", "Dijkstra", "A*"])
        self.algorithm_box.setCurrentText("A*")

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 100)
        self.speed_slider.setValue(50)

        self.wall_thickness_label = QLabel("벽 두께")

        self.wall_thickness_slider = QSlider(Qt.Orientation.Horizontal)
        self.wall_thickness_slider.setRange(1, 30)
        self.wall_thickness_slider.setValue(self.recommended_wall_thickness)

        self.wall_thickness_value_label = QLabel(
            f"{self.recommended_wall_thickness} px"
        )

        self.search_time = QDoubleSpinBox()
        self.search_time.setRange(0, 3600)
        self.search_time.setDecimals(2)
        self.search_time.setSingleStep(0.5)
        self.search_time.setValue(0)
        self.search_time.setSuffix(" s")

        self.status_label = QLabel("이미지를 열어주세요.")
        self.stats_label = QLabel("")

        controls = QHBoxLayout()
        controls.addWidget(self.open_button)
        controls.addWidget(self.algorithm_box)
        controls.addWidget(self.wall_button)
        controls.addWidget(self.wall_done_button)
        controls.addWidget(self.clear_walls_button)
        controls.addWidget(self.start_button)
        controls.addWidget(self.pause_button)
        controls.addWidget(self.resume_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.restart_button)
        controls.addWidget(self.export_button)

        settings = QHBoxLayout()
        settings.addWidget(QLabel("속도"))
        settings.addWidget(self.speed_slider)
        settings.addWidget(self.wall_thickness_label)
        settings.addWidget(self.wall_thickness_slider)
        settings.addWidget(self.wall_thickness_value_label)
        settings.addWidget(QLabel("추가 탐색 시간"))
        settings.addWidget(self.search_time)

        layout = QVBoxLayout()
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status_label)
        layout.addWidget(self.stats_label)
        layout.addLayout(settings)
        layout.addLayout(controls)

        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        self.timer = QTimer()
        self.timer.timeout.connect(self.next_search_step)

        self.open_button.clicked.connect(self.open_image)
        self.wall_button.clicked.connect(self.start_wall_mode)
        self.wall_done_button.clicked.connect(self.finish_walls)
        self.clear_walls_button.clicked.connect(self.clear_walls)
        self.start_button.clicked.connect(self.start_search)
        self.pause_button.clicked.connect(self.pause_search)
        self.resume_button.clicked.connect(self.resume_search)
        self.stop_button.clicked.connect(self.stop_search)
        self.restart_button.clicked.connect(self.restart_search)
        self.export_button.clicked.connect(self.export_result)

        self.algorithm_box.currentTextChanged.connect(self.change_algorithm)
        self.speed_slider.valueChanged.connect(self.update_timer)
        self.wall_thickness_slider.valueChanged.connect(self.update_wall_thickness)

        self.wall_button.setEnabled(False)
        self.wall_done_button.setEnabled(False)
        self.clear_walls_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.export_button.setEnabled(False)

        self.canvas.set_wall_thickness(self.recommended_wall_thickness)

    def _estimate_wall_thickness(self, image_path):
        try:
            gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return 7

            _, binary = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            white_pixels = int(np.count_nonzero(binary))
            black_pixels = int(binary.size - white_pixels)

            if white_pixels >= black_pixels:
                walkable = binary
            else:
                walkable = cv2.bitwise_not(binary)

            distance = cv2.distanceTransform(walkable, cv2.DIST_L2, 5)
            values = distance[distance > 1.0]

            if values.size == 0:
                return 7

            corridor_radius = float(np.percentile(values, 20))
            recommended = int(round(corridor_radius * 0.5))
            recommended = max(1, min(20, recommended))

            return recommended

        except Exception:
            return 7

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "이미지 선택", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if not path:
            return

        try:
            image = QImage(path)
            if image.isNull():
                raise ValueError("이미지를 불러올 수 없습니다.")

            graph = self.analyzer.analyze(path)

            self.image = image
            self.image_path = path
            self.graph = graph

            self.recommended_wall_thickness = self._estimate_wall_thickness(path)

            self.wall_thickness_slider.blockSignals(True)
            self.wall_thickness_slider.setValue(self.recommended_wall_thickness)
            self.wall_thickness_slider.blockSignals(False)
            self.wall_thickness_value_label.setText(
                f"{self.recommended_wall_thickness} px"
            )
            self.canvas.set_wall_thickness(self.recommended_wall_thickness)

            self.start_position = None
            self.goal_position = None

            self.canvas.wall_strokes.clear()
            self.canvas.current_stroke = None

            self.canvas.set_image(image)
            self.canvas.set_graph(graph)

            self.status_label.setText("시작점을 지정해주세요.")
            self.stats_label.setText("")

            self.wall_button.setEnabled(False)
            self.wall_done_button.setEnabled(False)
            self.clear_walls_button.setEnabled(False)
            self.start_button.setEnabled(False)

            self.pause_button.setEnabled(False)
            self.resume_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.search_iterator = None
            self.search_running = False
            self.search_paused = False
            self.search_finished = False

        except Exception as error:
            self.status_label.setText(f"이미지 분석 실패: {error}")

    def points_selected(self, x, y):
        if self.graph is None or self.canvas.wall_mode:
            return

        try:
            node_id = self.analyzer.attach_point(self.graph, x, y)
        except ValueError:
            self.status_label.setText("이 위치는 이동 가능한 통로가 아닙니다.")
            return

        if self.canvas.start_node is None:
            self.canvas.start_node = node_id
            self.start_position = (x, y)
            self.status_label.setText("도착점을 지정해주세요.")
            self.canvas.update()
            return

        if self.canvas.goal_node is None:
            if node_id == self.canvas.start_node:
                self.status_label.setText("시작점과 다른 위치를 선택해주세요.")
                return

            self.canvas.goal_node = node_id
            self.goal_position = (x, y)
            self.status_label.setText("필요하다면 벽을 추가해주세요.")
            self.wall_button.setEnabled(True)
            self.canvas.update()

    def start_wall_mode(self):
        if self.graph is None:
            return

        if self.canvas.start_node is None or self.canvas.goal_node is None:
            self.status_label.setText("먼저 시작점과 도착점을 지정해주세요.")
            return

        self.canvas.set_wall_mode(True)
        self.wall_button.setEnabled(False)
        self.wall_done_button.setEnabled(True)
        self.clear_walls_button.setEnabled(True)
        self.start_button.setEnabled(False)

        self.status_label.setText("마우스로 추가할 벽을 그려주세요.")

    def clear_walls(self):
        self.canvas.clear_walls()
        self.status_label.setText("추가한 벽을 모두 제거했습니다.")

    def finish_walls(self):
        if self.image_path is None:
            return

        wall_mask = self.canvas.create_wall_mask()
        if wall_mask is None:
            return

        if not np.any(wall_mask):
            self.canvas.set_wall_mode(False)
            self.wall_done_button.setEnabled(False)
            self.clear_walls_button.setEnabled(False)
            self.start_button.setEnabled(
                self.canvas.start_node is not None
                and self.canvas.goal_node is not None
            )
            self.status_label.setText("벽 추가 완료. 탐색을 시작할 수 있습니다.")
            return

        try:
            graph = self.analyzer.analyze(
                self.image_path, boundary_mask=wall_mask
            )
            self.graph = graph

            self.canvas.set_graph(graph)

            if self.start_position is not None:
                self.canvas.start_node = self.analyzer.attach_point(
                    graph, self.start_position[0], self.start_position[1]
                )
            if self.goal_position is not None:
                self.canvas.goal_node = self.analyzer.attach_point(
                    graph, self.goal_position[0], self.goal_position[1]
                )
            reachable = False
            if self.canvas.start_node is not None and self.canvas.goal_node is not None:
                reachable = self.analyzer.is_reachable(graph, self.canvas.start_node, self.canvas.goal_node)

            self.canvas.set_wall_mode(False)
            self.wall_done_button.setEnabled(False)
            self.clear_walls_button.setEnabled(False)

            if reachable:
                self.start_button.setEnabled(True)
                self.status_label.setText(
                    "벽 추가 완료. START와 GOAL이 연결되어 있습니다."
                )
            else:
                self.start_button.setEnabled(False)
                self.status_label.setText(
                    "START와 GOAL이 연결되어 있지 않습니다."
                )

            self.canvas.update()

        except Exception as error:
            self.status_label.setText(f"벽 처리 실패: {error}")
            self.start_button.setEnabled(False)

    def start_search(self):
        if self.graph is None:
            return

        start_node = self.canvas.start_node
        goal_node = self.canvas.goal_node

        if start_node is None or goal_node is None:
            return

        self.pathfinder.set_algorithm(self.algorithm_box.currentText())
        self.search_iterator = self.pathfinder.search(self.graph, start_node, goal_node, self.search_time.value())

        self.search_running = True
        self.search_paused = False
        self.search_finished = False

        self.start_button.setEnabled(False)
        self.wall_button.setEnabled(False)
        self.pause_button.setEnabled(True)
        self.resume_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.export_button.setEnabled(False)

        self.status_label.setText("탐색 중...")
        self.update_timer()
        self.timer.start()

    def next_search_step(self):
        if not self.search_running:
            return

        try:
            event = next(self.search_iterator)
            self.canvas.update_state(event.node_id, event.visited_node, event.path, event.path_cost)

            if event.path is not None:
                self.status_label.setText("경로 발견")

        except StopIteration:
            self.finish_search()

    def pause_search(self):
        if not self.search_running:
            return

        self.timer.stop()
        self.pathfinder.pause()

        self.search_running = False
        self.search_paused = True

        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(True)
        self.stop_button.setEnabled(True)

        self.status_label.setText("일시정지됨 — 재개할 수 있습니다.")

    def resume_search(self):
        if not self.search_paused or self.search_iterator is None:
            return

        self.pathfinder.resume()

        self.search_paused = False
        self.search_running = True

        self.pause_button.setEnabled(True)
        self.resume_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.status_label.setText("탐색 재개...")
        self.update_timer()
        self.timer.start()

    def stop_search(self):
        self.timer.stop()
        self.pathfinder.stop()

        self.search_iterator = None
        self.search_running = False
        self.search_paused = False
        self.search_finished = False

        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.export_button.setEnabled(False)

        self.start_button.setEnabled(
            self.canvas.start_node is not None
            and self.canvas.goal_node is not None
        )

        self.status_label.setText("탐색 중단")

    def restart_search(self):
        self.stop_search()

        self.canvas.start_node = None
        self.canvas.goal_node = None
        self.start_position = None
        self.goal_position = None

        self.canvas.wall_strokes.clear()
        self.canvas.current_stroke = None
        self.canvas.set_wall_mode(False)

        self.search_paused = False
        self.search_finished = False

        self.resume_button.setEnabled(False)
        self.export_button.setEnabled(False)

        if self.canvas.visualizer:
            self.canvas.visualizer.reset()

        self.canvas.update()

        if self.graph is None:
            self.status_label.setText("이미지를 열어주세요.")
        else:
            self.status_label.setText("시작점을 지정해주세요.")

        self.wall_button.setEnabled(False)
        self.wall_done_button.setEnabled(False)
        self.clear_walls_button.setEnabled(False)
        self.start_button.setEnabled(False)

    def finish_search(self):
        self.timer.stop()

        self.search_running = False
        self.search_paused = False
        self.search_finished = True
        self.search_iterator = None

        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.export_button.setEnabled(True)

        self.status_label.setText("탐색 완료")

    def update_wall_thickness(self, value):
        value = int(value)
        self.wall_thickness_value_label.setText(f"{value} px")
        self.canvas.set_wall_thickness(value)

    def export_result(self):
        if self.image is None or not self.search_finished:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "탐색 결과 저장", "PathTrace_result.png", "PNG Image (*.png)"
        )

        if not path:
            return

        try:
            pixmap = self.canvas.grab()

            if not pixmap.save(path, "PNG"):
                raise IOError("PNG 파일 저장에 실패했습니다.")

            self.status_label.setText(f"결과 저장 완료: {path}")

        except Exception as error:
            self.status_label.setText(f"결과 저장 실패: {error}")

    def change_algorithm(self, algorithm):
        if not self.search_running:
            self.pathfinder.set_algorithm(algorithm)

    def update_timer(self):
        speed = self.speed_slider.value()
        interval = max(10, 1000 // max(1, speed))
        self.timer.setInterval(interval)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())