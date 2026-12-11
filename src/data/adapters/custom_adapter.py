"""Fallback adapter for image directories with no confident format signal."""

from src.data.adapters.base_adapter import DatasetAdapter


class CustomAdapter(DatasetAdapter):
    format_name = "custom"
