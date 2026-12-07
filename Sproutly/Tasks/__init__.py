"""Task plugin exports for Sproutly.Tasks."""

from __future__ import annotations

from Sproutly.Tasks.base import TaskPlugin
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask

__all__ = [
    "ImageClassificationTask",
    "TaskPlugin",
    "TextClassificationTask",
]
