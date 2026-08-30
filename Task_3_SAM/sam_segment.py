import cv2
import numpy as np
from pathlib import Path
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

IMAGE_PATH = Path(
    "/home/diyag/borde_assignment/20210226-0740-OD-24classes/images/val/00000000.jpg"
)

CHECKPOINT = Path(
    "/home/diyag/borde_assignment/sam_vit_b_01ec64.pth"
)

OUTPUT_DIR = Path("/home/diyag/Borde_Submission/Task_3_SAM")
CROP_DIR = OUTPUT_DIR / "cropped_objects"

CROP_DIR.mkdir(parents=True, exist_ok=True)

print("Loading image...")
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Loading SAM ViT-B...")
sam = sam_model_registry["vit_b"](checkpoint=str(CHECKPOINT))
sam.to(device="cpu")

mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=16,
    pred_iou_thresh=0.86,
    stability_score_thresh=0.90,
    min_mask_region_area=500,
)

print("Generating masks...")
masks = mask_generator.generate(image_rgb)

print(f"Total masks generated: {len(masks)}")

# Sort largest masks first
masks = sorted(masks, key=lambda x: x["area"], reverse=True)

saved = 0

for i, mask_data in enumerate(masks):
    mask = mask_data["segmentation"]
    x, y, w, h = mask_data["bbox"]

    x = int(x)
    y = int(y)
    w = int(w)
    h = int(h)

    if w <= 0 or h <= 0:
        continue

    # Extract bounding-box region
    crop = image_rgb[y:y+h, x:x+w]

    # Apply segmentation mask
    mask_crop = mask[y:y+h, x:x+w]

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = crop
    rgba[:, :, 3] = mask_crop.astype(np.uint8) * 255

    output_path = CROP_DIR / f"object_{saved+1:03d}.png"
    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    )

    saved += 1

print(f"Saved {saved} cropped objects.")
print(f"Crops saved to: {CROP_DIR}")
