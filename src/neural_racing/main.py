"""Interactive Pygame application entry point."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pygame
import torch

from neural_racing.ai.network import load_genome
from neural_racing.config import AppConfig
from neural_racing.tracks import Track, predefined_tracks, random_track
from neural_racing.training.checkpoint import save_checkpoint
from neural_racing.training.chart import save_fitness_chart
from neural_racing.training.trainer import Trainer
from neural_racing.visualization.renderer import Renderer


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "checkpoints" / "best.pt"
CHART = ROOT / "checkpoints" / "fitness-history.png"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pygame.init()
    torch.set_num_threads(1)
    pygame.display.set_caption("Neural Racing — Autonomous Learning Lab")
    config = AppConfig()
    screen = pygame.display.set_mode((config.window_width, config.window_height))
    clock = pygame.time.Clock()
    renderer = Renderer(screen, config.window_width, config.window_height)
    tracks = predefined_tracks()
    track_index = 1
    track = tracks[track_index]
    trainer = Trainer(config, track)
    running = False
    show_sensors = True
    best_only = False
    speed_index = 0
    random_seed = 0
    alive = True

    def save_best() -> None:
        save_checkpoint(CHECKPOINT, trainer.evolution.best_genome, trainer.evolution.generation,
                        trainer.evolution.best_fitness if trainer.evolution.best_fitness != float("-inf") else 0.0,
                        trainer.track.name, config.evolution.seed)
        logging.info("Saved best model to %s", CHECKPOINT)

    def load_best() -> None:
        nonlocal trainer
        genome, metadata = load_genome(str(CHECKPOINT))
        trainer.evolution.population = [genome.copy() for _ in trainer.evolution.population]
        trainer.evolution.best_genome = genome.copy()
        trainer.evolution.best_fitness = float(metadata.get("fitness", 0.0))
        trainer._spawn_generation()
        logging.info(
            "Loaded generation %s, fitness %.1f — replay begins",
            metadata.get("generation", "?"),
            metadata.get("fitness", 0.0),
        )

    def handle_action(action: str) -> None:
        nonlocal running, trainer, speed_index, track_index, track, show_sensors, best_only, random_seed, config
        if action == "start":
            running = not running
        elif action == "reset":
            trainer = Trainer(config, track)
            running = False
        elif action == "next":
            old_best = trainer.evolution.best_fitness
            trainer.finish_generation()
            if trainer.evolution.best_fitness > old_best:
                save_best()
        elif action == "speed":
            speed_index = (speed_index + 1) % len(config.speeds)
        elif action == "track":
            track_index = (track_index + 1) % len(tracks)
            track = tracks[track_index]
            trainer.set_track(track)
        elif action == "sensors":
            show_sensors = not show_sensors
        elif action == "best_only":
            best_only = not best_only
        elif action == "save":
            save_best()
        elif action == "load":
            try:
                load_best()
            except (FileNotFoundError, ValueError, OSError) as error:
                logging.warning("Could not load checkpoint: %s", error)
        elif action == "random":
            random_seed += 1
            track = random_track(config.evolution.seed + random_seed)
            trainer.set_track(track)
        elif action == "population":
            sizes = (20, 50, 100, 150, 200)
            current = config.evolution.population_size
            next_size = sizes[(sizes.index(current) + 1) % len(sizes)] if current in sizes else 100
            config = replace(config, evolution=replace(config.evolution, population_size=next_size))
            trainer = Trainer(config, track)
            running = False

    while alive:
        clock.tick(config.fps)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                alive = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked = renderer.clicked(event.pos)
                if clicked:
                    handle_action(clicked)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    alive = False
                elif event.key == pygame.K_SPACE:
                    handle_action("start")
                elif event.key == pygame.K_r:
                    handle_action("reset")
                elif event.key == pygame.K_n:
                    handle_action("next")
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    speed_index = min(len(config.speeds) - 1, speed_index + 1)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed_index = max(0, speed_index - 1)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    track_index = event.key - pygame.K_1
                    track = tracks[track_index]
                    trainer.set_track(track)
                elif event.key == pygame.K_s:
                    show_sensors = not show_sensors
                elif event.key == pygame.K_b:
                    best_only = not best_only
                elif event.key == pygame.K_c:
                    handle_action("save")
                elif event.key == pygame.K_l:
                    handle_action("load")
                elif event.key == pygame.K_g:
                    handle_action("random")
                elif event.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    handle_action("population")

        if running:
            before_generation = trainer.evolution.generation
            old_best = trainer.evolution.best_fitness
            trainer.update(config.speeds[speed_index])
            if trainer.evolution.generation != before_generation:
                if trainer.evolution.best_fitness > old_best:
                    save_best()
                if len(trainer.evolution.history) % 5 == 0:
                    save_fitness_chart(trainer.evolution.history, CHART)
        best_index = max(
            range(len(trainer.cars)),
            key=lambda i: trainer.cars[i].max_progress - trainer.cars[i].initial_progress,
        )
        renderer.render(
            trainer,
            trainer.track,
            running,
            config.speeds[speed_index],
            show_sensors,
            best_only,
            best_index,
        )

    pygame.quit()


if __name__ == "__main__":
    main()
