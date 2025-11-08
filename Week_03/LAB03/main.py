import sys
import platform
import os
import math
import time
import statistics as stats
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("pandas:", pd.__version__)
print("polars:", pl.__version__)
print("pyarrow:", pa.__version__)

# Создание структуры каталогов
LAB_ROOT = Path.cwd().resolve()
DATA = LAB_ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROC = DATA / "processed"
REPORTS = LAB_ROOT / "reports"

for p in (RAW, INTERIM, PROC, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

print("Структура каталогов создана ✅")
print("RAW:", RAW)
print("PROC:", PROC)
print("REPORTS:", REPORTS)
