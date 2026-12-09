from ultralytics import YOLO

if __name__ == '__main__':
    # 載入最新的 YOLO 輕量版模型
    model = YOLO("yolo11n.pt")
    
    print("🚀 開始使用 GPU 訓練寶特瓶辨識模型...")
    
    # 開始訓練
    results = model.train(
    data="data.yaml",
    epochs=10,
    imgsz=640,
    device=0,
    batch=4,      # <--- 這裡要補上逗號
    patience=30,   # <--- 這裡的拼字要改對 (patience)
    workers=0
    )