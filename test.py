from pathlib import Path
from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 優先載入 train-5 的 best.pt，若不存在則退回 train-4
    candidate_weights = [
        Path(r"runs\detect\train\weights\best.pt"),
    ]
    weights_path = next((p for p in candidate_weights if p.exists()), None)

    if weights_path is None:
        raise FileNotFoundError(
            "找不到 best.pt 權重檔，請確認 runs\\detect\\train-5 或 train-4 是否已訓練完成。"
        )

    print(f"使用權重檔：{weights_path}")
    model = YOLO(str(weights_path))

    # 2. 丟入圖片進行推論
    source_img = Path("test5.jpg")
    if not source_img.exists():
        raise FileNotFoundError(f"找不到測試圖片：{source_img.resolve()}")

    results = model.predict(
        source=str(source_img),
        conf=0.1,      # 信心度門檻，可依需求調高（如 0.25）或調低（如 0.05）
        imgsz=640,     # 與訓練時一致的輸入尺寸
        save=True,     # 把畫好框的結果存到 runs/detect/predict...
        device=0,      # 使用 GPU 推論
    )

    # 3. 印出偵測到的數量與類別，並跳出結果視窗方便直接看
    boxes = results[0].boxes
    print(f"偵測到的物件數量：{len(boxes)}")
    results[0].show()