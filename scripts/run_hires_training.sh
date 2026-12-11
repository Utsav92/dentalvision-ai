#!/bin/sh
# Training queue: tooth segmentation, then Phase 7 (640 px, 1280 px, tile model).
# One at a time, batch 4.
# Safe to re-run: finished runs are skipped and a partial run is resumed.
cd "$(dirname "$0")/.." || exit 1
P=.venv/bin/python

train() {
    name=$1; shift
    run=experiments/detector/$name
    if [ -f "$run/run_summary.json" ]; then echo "SKIP $name (finished)"; return; fi
    echo "START $name $(date '+%H:%M')"
    if [ -f "$run/weights/last.pt" ]; then
        $P -u training/train_detector.py --name "$name" --resume --set "$@" > "outputs/train_$name.log" 2>&1
    else
        $P -u training/train_detector.py --name "$name" --set "$@" > "outputs/train_$name.log" 2>&1
    fi
    status=$?
    echo "END $name exit=$status $(date '+%H:%M')"
    [ $status -eq 0 ] || exit $status
}

# 32-class FDI tooth segmentation. fliplr must stay 0: a flip swaps tooth numbers.
train yolo11s_seg_teeth batch=4 patience=15 model=yolo11s-seg.pt data=datasets/processed/teeth_seg/data.yaml fliplr=0.0

# Same LR schedule as the 960 px baseline; early-stop patience shortened to 10.
train yolo11s_640 batch=4 imgsz=640 patience=10
train yolo11s_1280 batch=4 imgsz=1280 patience=10
train yolo11s_tiles960 batch=4 patience=10 data=datasets/processed/yolo4_tiles/data.yaml
echo "QUEUE_COMPLETE"
