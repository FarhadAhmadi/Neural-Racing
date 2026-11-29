"""Write a shareable fitness history image with Matplotlib."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_racing.ai.evolution import GenerationStats


def save_fitness_chart(history: list[GenerationStats], path: str | Path) -> None:
    if not history:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    generations = [item.generation for item in history]
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#101722")
    ax.set_facecolor("#101722")
    ax.plot(generations, [item.best_fitness for item in history], color="#63f5a5", label="Best")
    ax.plot(generations, [item.average_fitness for item in history], color="#50c8ff", label="Average")
    ax.tick_params(colors="#aebaca")
    for spine in ax.spines.values():
        spine.set_color("#344252")
    ax.grid(color="#273442", alpha=0.8)
    ax.legend(facecolor="#182331", labelcolor="#eaf1f7")
    ax.set_xlabel("Generation", color="#eaf1f7")
    ax.set_ylabel("Fitness", color="#eaf1f7")
    fig.tight_layout()
    fig.savefig(target, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
