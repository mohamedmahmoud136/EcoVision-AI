# TACO Detection Dataset Audit

## Scope

This audit reads COCO annotations and image files without changing original dataset files.

## Dataset counts

- Images declared: 1500
- Annotations declared: 4784
- Categories declared: 60
- Image files missing: 0
- Images without annotations: 0
- Valid annotations: 4784
- Invalid annotations: 0

## Validation

- COCO structural validation: PASS
- Duplicate image IDs: 0
- Duplicate image filenames: 0
- Duplicate annotation IDs: 0
- Invalid category IDs: 0
- Invalid bounding box format: 0
- Nonpositive bounding boxes: 0
- Bounding boxes outside COCO image dimensions: 0
- Bounding boxes outside actual decoded image dimensions: 0
- Annotation references to unknown images: 0
- EXIF-normalized image dimensions that differ from COCO metadata: 0
- Raw file dimensions that differ from COCO metadata: 152

## Artifacts

CSV files contain every inventory and annotation validation record. Invalid records are retained with their validation errors.