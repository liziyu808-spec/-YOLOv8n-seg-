from ultralytics import YOLO


def main():
    print("🚀 系统启动：准备加载/下载 YOLOv8 预训练模型...")

    # 1. 加载官方模型（极其核心：如果本地没有 yolov8n-seg.pt，这一行会自动触发下载！）
    model = YOLO("yolov8n-seg.pt")

    print("✅ 模型加载成功！开始炼丹（训练）...")

    # 2. 开始微调训练
    # data: 精确指向你旁边的 111 文件夹里的 yaml 文件
    results = model.train(
        data="222/data.yaml",
        epochs=100,  # 跑 100 轮
        imgsz=640,  # 咱们之前定好的不拉伸尺寸
        batch=16,  # 每次喂给显卡 16 张图（如果显存爆了提示 OutOfMemory，把这里改成 8 或 4）
        device="0",  # 使用显卡训练。💡【极其重要】如果报错找不到显卡，请把这里改成 device="cpu"
        workers=4,  # 开启4个线程读取数据，加速训练
        name="amtc_smart_desk"  # 你的项目名字
    )

    print("\n🎉 恭喜！模型训练彻底完成！")
    print("请在左侧目录寻找: runs/segment/amtc_smart_desk/weights/best.pt")
    print("这就是你专属的、绝版的桌面管家大脑！")


if __name__ == '__main__':
    main()