import numpy as np
from prompt_transfer import datasets, metrics, prompts


def ring(n=41, r_out=15, r_in=9):
    y, x = np.ogrid[:n, :n]
    d = np.hypot(x - n // 2, y - n // 2)
    return (d <= r_out) & (d >= r_in)


def test_ideal_point_stays_in_ring_wall():
    g = ring()
    x, y = prompts.ideal_point(g)
    assert g[int(y), int(x)]
    cy, cx = np.argwhere(g).mean(0)
    assert not g[int(round(cy)), int(round(cx))]  # centroid is in the cavity


def test_ideal_box_is_tight():
    g = np.zeros((20, 30), bool); g[4:9, 3:8] = True
    assert prompts.ideal_box(g) == (3.0, 4.0, 8.0, 9.0)


def test_simulate_is_deterministic_and_bounded():
    g = np.zeros((60, 60), bool); g[5:25, 5:25] = True; g[40:50, 40:55] = True
    a, b = prompts.simulate("img1", g), prompts.simulate("img1", g)
    assert a == b and len(a) == 2 and a[0].area == 400
    assert prompts.simulate("img2", g)[0].point_pert != a[0].point_pert
    for c in a:
        x0, y0, x1, y1 = c.box_ideal
        w, h = x1 - x0, y1 - y0
        for got, want, lim in zip(c.box_pert, c.box_ideal, (w, h, w, h)):
            assert abs(got - want) <= 0.1 * lim + 1e-9
        assert c.box_pert[2] > c.box_pert[0] and c.box_pert[3] > c.box_pert[1]


def test_scores():
    g = np.zeros((10, 10), bool); g[:, :5] = True
    m = np.zeros((10, 10), bool); m[:, :10] = True
    s = metrics.scores(m, g)
    assert abs(s["dice"] - 2 * 50 / 150) < 1e-12 and s["iou"] == 0.5 and s["recall"] == 1.0 and s["precision"] == 0.5
    e = metrics.scores(np.zeros_like(g), g)
    assert e == {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    assert metrics.scores(g, g)["dice"] == 1.0


def test_false_alarm_threshold():
    m = np.zeros((10, 10), bool); m.flat[:50] = True
    assert not metrics.false_alarm(m)
    m.flat[50] = True
    assert metrics.false_alarm(m)


def test_hc18_outline_is_filled(tmp_path):
    from PIL import Image
    from skimage.draw import ellipse, ellipse_perimeter
    filled = np.zeros((300, 400), dtype=bool)
    filled[ellipse(150, 200, 90, 140)] = True
    outline = np.zeros((300, 400), dtype=np.uint8)
    outline[ellipse_perimeter(150, 200, 90, 140)] = 255
    Image.fromarray(outline).save(tmp_path / "000_HC_Annotation.png")
    Image.fromarray(np.zeros((300, 400), dtype=np.uint8)).save(tmp_path / "000_HC.png")
    (item,) = datasets.hc18(tmp_path)
    assert item.image_id == "000_HC" and item.image.shape == (300, 400, 3)
    assert metrics.scores(item.mask, filled)["dice"] > 0.97


def test_split_keeps_groups_together_and_is_30_70():
    import pandas as pd
    from prompt_transfer import splits
    t = pd.DataFrame({"image_id": [f"i{k}" for k in range(40)], "group": [f"p{k // 2}" for k in range(40)]})
    a, b = splits.assign(t, "demo"), splits.assign(t, "demo")
    assert a.equals(b)                                        # same seed, same split
    assert (a.groupby("group").part.nunique() == 1).all()     # a patient is never in both parts
    assert a[a.part == "calibration"].group.nunique() == 6    # 30 % of 20 patients


def test_cmmd_polygon_is_filled():
    from prompt_transfer import cmmd
    square = np.array([(2, 2), (8, 2), (8, 8), (2, 8)], dtype=float)  # (x, y) corners
    m = cmmd.fill([square], (12, 12))
    assert m[5, 5] and not m[0, 0] and not m[10, 10]
    assert 36 <= m.sum() <= 49


def test_selection_rule_prefers_low_effort_only_when_close():
    import pandas as pd
    from prompt_transfer import selection
    rng = np.random.default_rng(0)
    n = 200
    base = pd.DataFrame({"source": "demo", "group": [f"p{k}" for k in range(n)], "box": 0.80 + rng.normal(0, 0.05, n)})
    close = base.assign(text=base.box - 0.005, point=base.box - 0.005)   # all within the margin
    far = base.assign(text=base.box - 0.50, point=base.box - 0.10)       # only box is good enough
    assert selection.recommend(close)["choice"] == "text"
    assert selection.recommend(far)["choice"] == "box"


def test_taxonomy_classes():
    from prompt_transfer import taxonomy
    def disk(cx, cy, r, n=100):
        y, x = np.ogrid[:n, :n]
        return np.hypot(x - cx, y - cy) <= r
    ref, empty = disk(50, 50, 15), np.zeros((100, 100), dtype=bool)
    assert taxonomy.classify(ref, ref) is None                              # perfect: not a failure
    assert taxonomy.classify(disk(50, 50, 10), empty) == "False alarm"
    assert taxonomy.classify(empty, empty) is None
    assert taxonomy.classify(empty, ref) == "Miss"
    assert taxonomy.classify(disk(15, 15, 12), ref) == "Wrong target"
    assert taxonomy.classify(disk(50, 50, 30), ref) == "Leakage"
    assert taxonomy.classify(disk(50, 50, 8), ref) == "Under-segmentation"
    assert taxonomy.classify(disk(56, 50, 15), ref) == "Boundary error"
    wall = disk(50, 50, 20) & ~disk(50, 50, 12)                              # ring, like a heart wall
    assert taxonomy.classify(disk(50, 50, 20), wall, hollow_target=True) == "Hollow filled"


def test_dmid_non_mass_regions_are_removed():
    m = np.zeros((60, 60), dtype=bool)
    m[5:15, 5:15] = True      # region around a mass
    m[40:50, 40:50] = True    # region around a calcification
    out = datasets.mass_only(m, [(True, 10, 10), (False, 45, 45)])
    assert out[10, 10] and not out[45, 45]
    m[30, 30] = True          # a stray dot
    assert not datasets.drop_specks(m)[30, 30] and datasets.drop_specks(m)[10, 10]


def test_taxonomy_fragmentation_and_unclassified():
    from prompt_transfer import taxonomy
    def disk(cx, cy, r, n=100):
        y, x = np.ogrid[:n, :n]
        return np.hypot(x - cx, y - cy) <= r
    ref = disk(50, 50, 15)
    pieces = disk(50, 50, 9) | disk(15, 15, 7) | disk(85, 85, 7)             # three regions for one target
    assert taxonomy.classify(pieces, ref) == "Fragmentation"
    assert taxonomy.classify(disk(68, 50, 15), ref) == "Unclassified"        # low overlap, fits no rule


def test_split_by_stratum():
    import pandas as pd
    from prompt_transfer import splits
    t = pd.DataFrame({"group": [f"g{k}" for k in range(30)], "kind": ["mass"] * 20 + ["normal"] * 10})
    a = splits.assign(t, "demo", by="kind")
    assert (a[a.part == "calibration"].kind.value_counts() == pd.Series({"mass": 6, "normal": 3})).all()   # 30 % of each


def test_per_image_table():
    import pandas as pd
    from prompt_transfer import selection
    rows = [("a", "text", "mass", 0.2), ("a", "text", "tumor", 0.4), ("a", "point", "ideal", 0.9), ("a", "point", "perturbed", 0.7),
            ("a", "box", "ideal", 0.95), ("a", "box", "perturbed", 0.8)]
    grid = pd.DataFrame(rows, columns=["image_id", "prompt", "variant", "dice"]).assign(target=1, source="demo", group="p1")
    row = selection.per_image(grid).loc["a"]
    assert abs(row.text - 0.3) < 1e-12 and row.point == 0.7 and row.box == 0.8      # text: mean of phrasings; perturbed by default
    assert selection.per_image(grid, "ideal").loc["a"].box == 0.95


def test_bootstrap_resamples_groups_and_is_paired():
    import pandas as pd
    from prompt_transfer import selection
    rng = np.random.default_rng(1)
    v = pd.DataFrame({"a": rng.uniform(0, 1, 120)})
    v["b"] = v.a + 0.1                                                      # b is always 0.1 above a
    groups = pd.Series([f"p{k // 2}" for k in range(120)])                  # two images per patient
    strata = pd.Series(["x"] * 60 + ["y"] * 60)
    boot = selection.boot_means(v, groups, strata, n_boot=500)
    assert boot.shape == (500, 2)
    assert np.allclose(boot[:, 1] - boot[:, 0], 0.1)                        # the same patients are drawn for both columns
    lo, hi = selection.interval(v.a, groups, strata)
    assert lo < v.a.mean() < hi and hi - lo < 0.25


def test_grid_helpers():
    import pandas as pd
    from pathlib import Path
    from prompt_transfer import data
    t = pd.DataFrame({"prompt": ["text", "point", "box"], "variant": ["heart wall", "ideal", "perturbed"]})
    assert list(data.kind(t)) == ["text", "point ideal", "box perturbed"]
    assert data.mask_file(Path("m"), "img1", "text", "heart wall").name == "img1__text__heart_wall.png"
    assert prompts.phrases("cmmd") == prompts.phrases("dmid") and prompts.phrases("hc18") == ["fetal head"]


def test_perturbed_point_inside_flag():
    g = np.zeros((80, 80), bool); g[20:60, 20:60] = True
    for k in range(20):
        (c,) = prompts.simulate(f"img{k}", g)
        x, y = c.point_pert
        assert c.point_pert_inside == bool(g[int(round(y)), int(round(x))])
