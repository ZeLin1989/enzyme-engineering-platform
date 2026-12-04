"""Extensible enzyme-engineering track registry.

Track metadata is descriptive configuration, not evidence of a trained task model.
"""
from copy import deepcopy

TRACKS = {
    "nitrogenase": {
        "label": "固氮酶与生物固氮",
        "scope": "NifH、NifDK 组分及电子传递相关蛋白；具体任务需固定组分和测定条件。",
        "targets": ["specific_activity", "electron_transfer", "stability"],
        "status": "configuration_only",
    },
    "paclitaxel": {
        "label": "紫杉醇生物合成",
        "scope": "TXS、DBAT 及紫杉醇途径其他酶；不同反应步骤必须分别定义底物与标签。",
        "targets": ["specific_activity", "conversion", "stability"],
        "status": "configuration_only",
    },
    "plant_natural_products": {
        "label": "植物天然产物生物合成",
        "scope": "萜类、生物碱、黄酮等植物天然产物途径酶。",
        "targets": ["specific_activity", "conversion", "selectivity"],
        "status": "configuration_only",
    },
    "industrial_biocatalysis": {
        "label": "工业生物催化",
        "scope": "水解酶、氧化还原酶、转移酶及其他工业生物催化酶。",
        "targets": ["specific_activity", "conversion", "selectivity", "stability"],
        "status": "configuration_only",
    },
    "enzyme_stability": {
        "label": "酶稳定性与耐受性",
        "scope": "热稳定性、pH 稳定性、有机溶剂耐受性等；各指标必须分开建模。",
        "targets": ["Tm", "half_life", "residual_activity"],
        "status": "configuration_only",
    },
    "custom": {
        "label": "自定义酶工程赛道",
        "scope": "用户定义酶、反应、底物、宿主和实验标签。",
        "targets": ["user_defined"],
        "status": "configuration_only",
    },
}


def list_tracks():
    return [{"id": key, **deepcopy(value)} for key, value in TRACKS.items()]


def get_track(track_id: str, custom_label: str | None = None):
    if track_id not in TRACKS:
        raise ValueError(f"未知赛道：{track_id}")
    result = deepcopy(TRACKS[track_id])
    if track_id == "custom" and custom_label and custom_label.strip():
        result["label"] = custom_label.strip()[:80]
    return result
