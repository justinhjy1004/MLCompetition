"""Paths, column groups and constants shared by every notebook and script."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "train.csv"
TEST_CSV = ROOT / "data" / "test_nolabels.csv"
FIGURES_DIR = ROOT / "outputs" / "figures"
TABLES_DIR = ROOT / "outputs" / "tables"

SEED = 42

ID = "ID"
TARGET = "scenario"
CLASSES = ["indoor", "outdoor"]

## Feature Groups
SIGNAL = ["LTE_PCell_RSRP", "LTE_PCell_RSRQ", "LTE_PCell_RSSI", "LTE_PCell_SINR"]
LINK = [
    "LTE_PCell_CQI",
    "LTE_PCell_MCS",
    "LTE_CQI_ServingCells_Avg",
    "LTE_MCS_ServingCells_Avg",
]
NUMERIC = SIGNAL + LINK + ["LTE_CarrierCount"]
CATEGORICAL = ["MNC", "LTE_PCell_Modulation", "NR_Presence"]
FEATURES = NUMERIC + CATEGORICAL

# Everything that comes from the radio measurement itself (not operator / 5G flag).
RADIO = NUMERIC + ["LTE_PCell_Modulation"]

MODULATION_ORDER = ["QPSK", "16QAM", "64QAM", "256QAM"]

## Rename Labels
LABELS = {
    "LTE_PCell_RSRP": "RSRP (dBm)",
    "LTE_PCell_RSRQ": "RSRQ (dB)",
    "LTE_PCell_RSSI": "RSSI (dBm)",
    "LTE_PCell_SINR": "SINR (dB)",
    "LTE_PCell_CQI": "CQI",
    "LTE_PCell_MCS": "MCS",
    "LTE_CQI_ServingCells_Avg": "CQI, cell avg",
    "LTE_MCS_ServingCells_Avg": "MCS, cell avg",
    "LTE_CarrierCount": "Carriers",
    "LTE_PCell_Modulation": "Modulation",
    "MNC": "Operator",
    "NR_Presence": "5G flag",
}
