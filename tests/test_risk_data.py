import pandas as pd

from qms_copilot.risk.data import FEATURES_CAT, FEATURES_NUM, LEAKY_COLUMNS, load_xy


def _tiny_csv(tmp_path):
    df = pd.DataFrame({
        "date": ["2026-03-01", "2026-04-02", "2026-05-03", "2026-06-04"],
        "product_type": ["plate", "pipe", "plate", "fastener"],
        "steel_thickness_mm": [5.0, 3.0, 8.0, 2.0],
        "steel_si_pct": [0.02, 0.05, 0.2, 0.01],
        "bath_temp_c": [447.0, 448.0, 449.0, 446.0],
        "immersion_time_s": [150, 120, 200, 90],
        "withdrawal_speed_m_min": [1.5, 1.2, 1.9, 1.1],
        "surface_area_m2": [3.0, 2.0, 5.0, 0.1],
        "disposition": ["accept", "redip", "reject", "repair"],
        # leaky columns that must never reach X
        "coating_mean_um": [90, 50, 70, 60],
        "result": ["pass", "pass", "fail", "pass"],
    })
    path = tmp_path / "tiny.csv"
    df.to_csv(path, index=False)
    return path


def test_target_marks_redip_and_reject_only(tmp_path):
    X, y = load_xy(_tiny_csv(tmp_path))
    assert y.tolist() == [0, 1, 1, 0]  # accept, redip, reject, repair


def test_no_leaky_columns_in_features(tmp_path):
    X, _ = load_xy(_tiny_csv(tmp_path))
    assert not set(X.columns) & set(LEAKY_COLUMNS)


def test_feature_columns_are_exactly_the_declared_ones(tmp_path):
    X, _ = load_xy(_tiny_csv(tmp_path))
    assert set(X.columns) == set(FEATURES_NUM + FEATURES_CAT + ["month"])
    assert X["month"].tolist() == [3, 4, 5, 6]
