"""Pygame rendering for the track, cars, controls, statistics, and chart."""

from __future__ import annotations

import math

import pygame

from neural_racing.car import Car
from neural_racing.collision import car_corners
from neural_racing.sensors import cast_sensors
from neural_racing.tracks import Track
from neural_racing.training.trainer import Trainer


BG = (14, 22, 32)
PANEL = (20, 30, 42)
PANEL_HI = (28, 41, 56)
TEXT = (232, 240, 247)
MUTED = (143, 160, 178)
CYAN = (65, 202, 246)
GREEN = (91, 239, 160)
RED = (244, 90, 99)
YELLOW = (255, 194, 84)


class Renderer:
    def __init__(self, screen: pygame.Surface, width: int, height: int):
        self.screen = screen
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("segoeui", 17)
        self.small = pygame.font.SysFont("segoeui", 13)
        self.bold = pygame.font.SysFont("segoeui", 19, bold=True)
        self.title = pygame.font.SysFont("segoeui", 26, bold=True)
        self.buttons: dict[str, pygame.Rect] = {}
        self.palette = [
            (55, 194, 246), (100, 152, 255), (96, 234, 194),
            (199, 131, 255), (255, 177, 94), (106, 224, 240),
            (236, 119, 167),
        ]

    def render(
        self,
        trainer: Trainer,
        track: Track,
        running: bool,
        speed: int,
        show_sensors: bool,
        best_only: bool,
        best_index: int,
    ) -> None:
        self.screen.fill(BG)
        self._current_track = track
        self._current_sensors = trainer.config.sensors
        self._draw_track(track)
        self._draw_cars(trainer.cars, show_sensors, best_only, best_index)
        self._draw_header(trainer, track, running, speed)
        self._draw_panel(trainer, track, running, speed, show_sensors, best_only)
        pygame.display.flip()

    def _draw_track(self, track: Track) -> None:
        play = pygame.Rect(0, 66, 1090, self.height - 66)
        self.screen.fill((29, 57, 45), play)
        # A quiet grid gives the track a game-board feel without stealing attention.
        for x in range(0, play.width, 42):
            pygame.draw.line(self.screen, (34, 64, 50), (x, 66), (x, self.height), 1)
        for y in range(66, self.height, 42):
            pygame.draw.line(self.screen, (34, 64, 50), (0, y), (1090, y), 1)
        polygon = [(round(x), round(y)) for x, y in track.road_polygon]
        pygame.draw.polygon(self.screen, (18, 25, 32), polygon)
        inner = [(round(x), round(y)) for x, y in track.left_boundary]
        outer = [(round(x), round(y)) for x, y in track.right_boundary]
        pygame.draw.lines(self.screen, (223, 230, 227), False, inner, 3)
        pygame.draw.lines(self.screen, (223, 230, 227), False, outer, 3)
        for index in range(0, len(track.centerline), 6):
            x, y = track.centerline[index]
            pygame.draw.circle(self.screen, (61, 70, 76), (round(x), round(y)), 2)
        self._draw_line_mark(track.start, track.tangent_at(0), track.width, start=True)
        self._draw_line_mark(track.finish, track.tangent_at(track.length), track.width, start=False)

    def _draw_line_mark(self, point, tangent, width, start: bool) -> None:
        normal = (-tangent[1], tangent[0])
        a = (point[0] - normal[0] * width / 2, point[1] - normal[1] * width / 2)
        b = (point[0] + normal[0] * width / 2, point[1] + normal[1] * width / 2)
        a, b = (round(a[0]), round(a[1])), (round(b[0]), round(b[1]))
        pygame.draw.line(self.screen, (244, 246, 246), a, b, 9)
        pygame.draw.line(self.screen, GREEN if start else YELLOW, a, b, 3)
        label = "START" if start else "FINISH"
        text = self.small.render(label, True, GREEN if start else YELLOW)
        label_y = point[1] - width / 2 - 20 if start else point[1] - 24
        self.screen.blit(text, (point[0] + 8, round(label_y)))

    def _draw_cars(self, cars: list[Car], show_sensors: bool, best_only: bool, best_index: int) -> None:
        active = [(i, car) for i, car in enumerate(cars) if not best_only or i == best_index]
        if show_sensors and cars:
            selected = cars[best_index]
            _, rays = cast_sensors(
                selected.position,
                selected.heading,
                self._current_track,
                self._current_sensors,
            )
            for start, end in rays:
                pygame.draw.line(
                    self.screen,
                    (245, 190, 73, 130),
                    (round(start[0]), round(start[1])),
                    (round(end[0]), round(end[1])),
                    1,
                )
                pygame.draw.circle(self.screen, YELLOW, (round(end[0]), round(end[1])), 2)
        for index, car in active:
            color = RED if car.crashed else GREEN if index == best_index else self.palette[index % len(self.palette)]
            corners = car_corners(
                car.position,
                car.heading,
                car.physics.car_length,
                car.physics.car_width,
            )
            points = [(round(x), round(y)) for x, y in corners]
            pygame.draw.polygon(self.screen, (9, 13, 18), [(x + 2, y + 3) for x, y in points])
            pygame.draw.polygon(self.screen, color, points)
            pygame.draw.polygon(self.screen, (233, 245, 249), points, 1)
            nose = (
                car.x + math.cos(car.heading) * car.physics.car_length * 0.34,
                car.y + math.sin(car.heading) * car.physics.car_length * 0.34,
            )
            pygame.draw.circle(self.screen, (245, 249, 250), (round(nose[0]), round(nose[1])), 2)
            if car.finished:
                pygame.draw.circle(self.screen, GREEN, (round(car.x), round(car.y)), 13, 2)

    def _draw_header(self, trainer: Trainer, track: Track, running: bool, speed: int) -> None:
        pygame.draw.rect(self.screen, (12, 18, 27), (0, 0, self.width, 66))
        self.screen.blit(self.title.render("NEURAL RACING", True, TEXT), (24, 13))
        self.screen.blit(self.small.render("SENSORS IN  •  LEARNING OUT", True, CYAN), (255, 25))
        label = "RUNNING" if running else "PAUSED"
        pygame.draw.circle(self.screen, GREEN if running else YELLOW, (880, 32), 5)
        self.screen.blit(self.font.render(label, True, TEXT), (894, 21))
        self.screen.blit(self.small.render(f"{track.name}   ·   {speed}×", True, MUTED), (985, 25))

    def _draw_panel(
        self,
        trainer: Trainer,
        track: Track,
        running: bool,
        speed: int,
        show_sensors: bool,
        best_only: bool,
    ) -> None:
        x, width = 1090, self.width - 1090
        pygame.draw.rect(self.screen, PANEL, (x, 66, width, self.height - 66))
        left = x + 22
        self.screen.blit(self.bold.render("LIVE SESSION", True, TEXT), (left, 91))
        summary = trainer.summary
        stats = [
            ("GENERATION", f"{summary.generation:03d}"),
            ("POPULATION", str(len(trainer.cars))),
            ("ON TRACK", str(summary.alive)),
            ("CRASHED", str(summary.crashed)),
            ("FINISHED", str(summary.finished)),
        ]
        for idx, (label, value) in enumerate(stats):
            yy = 128 + idx * 31
            self.screen.blit(self.small.render(label, True, MUTED), (left, yy))
            if label == "CRASHED" and summary.crashed:
                color = RED
            elif label == "FINISHED" and summary.finished:
                color = GREEN
            else:
                color = TEXT
            self.screen.blit(self.font.render(value, True, color), (x + width - 52, yy - 3))
        pygame.draw.line(self.screen, (48, 63, 77), (left, 291), (x + width - 20, 291), 1)
        stats_obj = trainer.last_stats
        fitness = trainer.evolution.best_fitness
        average = stats_obj.average_fitness if stats_obj else 0.0
        best_distance = stats_obj.best_distance if stats_obj else summary.best_distance
        rows = [("BEST FITNESS", fitness), ("AVG FITNESS", average), ("BEST DISTANCE", best_distance)]
        for idx, (label, value) in enumerate(rows):
            yy = 305 + idx * 28
            self.screen.blit(self.small.render(label, True, MUTED), (left, yy))
            value_text = "—" if not math.isfinite(value) else f"{value:,.1f}"
            self.screen.blit(self.font.render(value_text, True, GREEN if idx == 0 else TEXT), (x + 168, yy - 3))

        self.screen.blit(self.bold.render("RACE CONTROLS", True, TEXT), (left, 405))
        self.buttons = {}
        button_specs = [
            ("start", "Pause" if running else "Start"),
            ("reset", "Reset"),
            ("next", "Next gen"),
            ("speed", f"Speed  {speed}×"),
            ("track", "Track  <  >"),
            ("sensors", f"Sensors  {'ON' if show_sensors else 'OFF'}"),
            ("best_only", "View  Best" if best_only else "View  All cars"),
            ("save", "Save best"),
            ("load", "Load / replay"),
            ("random", "New random track"),
            ("population", f"Population  {len(trainer.cars)}"),
        ]
        button_w, button_h, gap = 143, 32, 9
        for idx, (key, label) in enumerate(button_specs):
            row, col = divmod(idx, 2)
            rect = pygame.Rect(left + col * (button_w + gap), 435 + row * 39, button_w, button_h)
            self.buttons[key] = rect
            hovered = rect.collidepoint(pygame.mouse.get_pos())
            color = (40, 63, 81) if hovered else PANEL_HI
            pygame.draw.rect(self.screen, color, rect, border_radius=7)
            pygame.draw.rect(self.screen, (57, 79, 98), rect, 1, border_radius=7)
            rendered = self.small.render(label, True, TEXT)
            self.screen.blit(rendered, rendered.get_rect(center=rect.center))

        chart_top = 680
        self.screen.blit(self.bold.render("FITNESS HISTORY", True, TEXT), (left, chart_top))
        chart = pygame.Rect(left, chart_top + 32, width - 43, 108)
        pygame.draw.rect(self.screen, (15, 23, 33), chart, border_radius=7)
        history = trainer.evolution.history[-50:]
        if len(history) >= 2:
            max_v = max(1.0, max(max(item.best_fitness, item.average_fitness) for item in history))
            for index in range(1, len(history)):
                x1 = chart.left + (index - 1) * chart.width / (len(history) - 1)
                x2 = chart.left + index * chart.width / (len(history) - 1)
                yb1 = chart.bottom - history[index-1].best_fitness / max_v * (chart.height - 12) - 6
                yb2 = chart.bottom - history[index].best_fitness / max_v * (chart.height - 12) - 6
                ya1 = chart.bottom - history[index-1].average_fitness / max_v * (chart.height - 12) - 6
                ya2 = chart.bottom - history[index].average_fitness / max_v * (chart.height - 12) - 6
                pygame.draw.line(self.screen, GREEN, (x1, yb1), (x2, yb2), 2)
                pygame.draw.line(self.screen, CYAN, (x1, ya1), (x2, ya2), 2)
        else:
            hint = self.small.render("Run a few generations to see learning", True, MUTED)
            self.screen.blit(hint, hint.get_rect(center=chart.center))
        self.screen.blit(self.small.render("BEST", True, GREEN), (left, 824))
        self.screen.blit(self.small.render("AVERAGE", True, CYAN), (left + 57, 824))
        self.screen.blit(self.small.render("SPACE start/pause  N next  +/- speed", True, MUTED), (left, 848))
        shortcuts = self.small.render("1–3 track  S sensors  B best  C save  L replay", True, MUTED)
        self.screen.blit(shortcuts, (left, 870))

    def clicked(self, position: tuple[int, int]) -> str | None:
        for key, rect in self.buttons.items():
            if rect.collidepoint(position):
                return key
        return None
