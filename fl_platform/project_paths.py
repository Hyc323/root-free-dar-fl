"""项目目录与JSON配置读取，不依赖某位成员电脑上的绝对路径。"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
PARTITIONS_DIR = PROJECT_ROOT / 'data' / 'partitions'
RESULTS_DIR = PROJECT_ROOT / 'results'


def read_config(filename):
    return json.loads((PROJECT_ROOT / 'configs' / filename).read_text(encoding='utf-8'))
