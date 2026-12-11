"""Dataset-format adapter implementations."""

from src.data.adapters.base_adapter import DatasetAdapter
from src.data.adapters.coco_camera_traps import CocoCameraTrapsAdapter
from src.data.adapters.coco_adapter import CocoAdapter
from src.data.adapters.custom_adapter import CustomAdapter
from src.data.adapters.folder_classification import FolderClassificationAdapter
from src.data.adapters.yolo_adapter import YoloAdapter

__all__ = [
    "DatasetAdapter",
    "CocoCameraTrapsAdapter",
    "CocoAdapter",
    "CustomAdapter",
    "FolderClassificationAdapter",
    "YoloAdapter",
]
