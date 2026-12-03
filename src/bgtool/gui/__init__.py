"""PySide6 GUI package for bgtool."""

from bgtool.gui.app import main
from bgtool.gui.crop_panel import CropPanel
from bgtool.gui.image_canvas import CoordinateMapper, ImageCanvas, PreviewBackground
from bgtool.gui.main_window import MainWindow
from bgtool.gui.object_list_panel import ObjectListPanel
from bgtool.gui.segmentation_panel import SegmentationPanel

__all__ = [
    "CoordinateMapper",
    "CropPanel",
    "ImageCanvas",
    "MainWindow",
    "ObjectListPanel",
    "PreviewBackground",
    "SegmentationPanel",
    "main",
]
