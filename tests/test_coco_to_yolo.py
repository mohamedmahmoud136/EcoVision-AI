import json
from pathlib import Path

import yaml
from PIL import Image

from src.detection.coco_to_yolo import (
    YoloPrepConfig,
    build_category_mapping,
    coco_bbox_to_yolo,
    run_coco_to_yolo_preparation,
)


def _save_img(path: Path, size: tuple[int, int] = (100, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(90, 140, 190)).save(path)


def test_category_mapping_handles_nonconsecutive_ids() -> None:
    cats = [
        {"id": 42, "name": "Can", "supercategory": "Metal"},
        {"id": 5, "name": "Bottle", "supercategory": "Plastic"},
        {"id": 100, "name": "Wrapper", "supercategory": "Plastic"},
    ]
    mapping = build_category_mapping(cats)
    assert mapping["num_classes"] == 3
    assert mapping["coco_to_yolo"] == {"5": 0, "42": 1, "100": 2}
    assert mapping["yolo_to_coco"] == {"0": 5, "1": 42, "2": 100}
    assert mapping["names"] == ["Bottle", "Can", "Wrapper"]


def test_coco_bbox_to_yolo_normalizes_accurately() -> None:
    xc, yc, bw, bh = coco_bbox_to_yolo([10.0, 20.0, 40.0, 20.0], image_width=100, image_height=80)
    assert abs(xc - 0.30) < 1e-8
    assert abs(yc - 0.375) < 1e-8
    assert abs(bw - 0.40) < 1e-8
    assert abs(bh - 0.25) < 1e-8


def test_preparation_multi_ann_empty_labels_rare_classes_and_immutability(tmp_path: Path) -> None:
    source = tmp_path / "cleaned"
    data = source / "data"
    categories = [
        {"id": 10, "name": "Bottle"},
        {"id": 25, "name": "Can"},
        {"id": 99, "name": "RareCap"},
        {"id": 105, "name": "UnusedClass"},
    ]
    images = []
    annotations = []
    ann_id = 1
    for i in range(1, 11):
        rel = f"images/batch_1/img_{i:02d}.jpg"
        _save_img(data / rel, (100, 80))
        images.append({"id": i, "file_name": rel, "width": 100, "height": 80})
        if i == 10:
            continue  # Leave image 10 without annotations to test empty label file
        annotations.append({"id": ann_id, "image_id": i, "category_id": 10, "bbox": [10, 10, 20, 20]})
        ann_id += 1
        if i % 2 == 0:
            annotations.append({"id": ann_id, "image_id": i, "category_id": 25, "bbox": [40, 20, 30, 30]})
            ann_id += 1
        if i == 1:
            annotations.append({"id": ann_id, "image_id": i, "category_id": 99, "bbox": [5, 5, 10, 10]})
            ann_id += 1

    ann_path = data / "annotations.json"
    ann_path.write_text(json.dumps({"images": images, "categories": categories, "annotations": annotations}), encoding="utf-8")
    original_bytes = ann_path.read_bytes()

    out_a = tmp_path / "yolo_a"
    res_a = tmp_path / "res_a"
    summary_a = run_coco_to_yolo_preparation(YoloPrepConfig(source_dir=source, output_dir=out_a, results_dir=res_a, seed=42))

    assert ann_path.read_bytes() == original_bytes
    assert summary_a["validation"]["passed"] is True
    assert summary_a["num_classes"] == 4
    assert summary_a["splits"]["train"]["images"] == 7
    assert summary_a["splits"]["val"]["images"] == 2
    assert summary_a["splits"]["test"]["images"] == 1
    assert summary_a["validation"]["total_coco_boxes"] == len(annotations)
    assert summary_a["validation"]["total_yolo_boxes"] == len(annotations)

    # Empty label file exists for image 10
    empty_labels = list((out_a / "labels").rglob("img_10.txt"))
    assert len(empty_labels) == 1
    assert empty_labels[0].read_text(encoding="utf-8") == ""

    # Multiple annotations preserved in label file for image 1 (which has Bottle + RareCap)
    img1_labels = list((out_a / "labels").rglob("img_01.txt"))
    assert len(img1_labels) == 1
    assert len(img1_labels[0].read_text(encoding="utf-8").strip().splitlines()) == 2

    # Rare/absent classes are explicitly reported
    assert "UnusedClass" in summary_a["splits"]["train"]["absent_categories"]
    assert "UnusedClass" in summary_a["splits"]["val"]["absent_categories"]
    assert "UnusedClass" in summary_a["splits"]["test"]["absent_categories"]

    # data.yaml and category_mapping.json preserve non-consecutive mapping
    loaded_yaml = yaml.safe_load((out_a / "data.yaml").read_text(encoding="utf-8"))
    assert loaded_yaml["nc"] == 4
    assert loaded_yaml["names"] == {0: "Bottle", 1: "Can", 2: "RareCap", 3: "UnusedClass"}

    # Split isolation
    split_ids = []
    for s in ("train", "val", "test"):
        manifest = out_a / "split_manifests" / f"{s}.csv"
        lines = manifest.read_text(encoding="utf-8").strip().splitlines()[1:]
        split_ids.append({int(line.split(",")[0]) for line in lines})
    assert split_ids[0].isdisjoint(split_ids[1])
    assert split_ids[0].isdisjoint(split_ids[2])
    assert split_ids[1].isdisjoint(split_ids[2])
    assert set().union(*split_ids) == set(range(1, 11))

    # Reproducibility with same seed
    out_b = tmp_path / "yolo_b"
    res_b = tmp_path / "res_b"
    summary_b = run_coco_to_yolo_preparation(YoloPrepConfig(source_dir=source, output_dir=out_b, results_dir=res_b, seed=42))
    for s in ("train", "val", "test"):
        assert (out_a / "split_manifests" / f"{s}.csv").read_text(encoding="utf-8") == (
            out_b / "split_manifests" / f"{s}.csv"
        ).read_text(encoding="utf-8")
    assert summary_b["validation"]["passed"] is True
