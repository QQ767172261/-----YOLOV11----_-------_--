智慧电力设备-
**受电弓设备检测数据集，2676张，yolo，voc，coco三种标注方式
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ca2dbfd3371544adb803d4ad6b0f469e.png)

图像尺寸:640*640
类别数量:3类
训练集图像数量:2275; 验证集图像数量:265； 测试集图像数量:136
类别名称: 每一类图像数 ，每一类标注数
条带 / 钢带 2675,2677
接触点 2625,2649
立柱 / 桅杆 786,795
image num: 267
模型代码：附全部训练及测试源代码，模型训练使用yolov11n训练，50个epoch训练结果，map如描述图所示。
qt界面：运行界面采用pyqt5编写， 附全部源代码，支持图片、视频及摄像头进行检测: 界面可实时显示目标位置、目标总数、置信度等信息: 支持检测结果保存;本项目已经训练好模型，配置好环境后可直接使用，运行效果见描述图像
系统环境：python=3.8 opencv-python PyQt5 torch
文件：
1.完整的数据集文件（包括图像，yolo格式的txt文件、yaml文件，voc格式的xml文件等）
2.模型代码完整程序文件（.py .pt等)
3.qt界面源文件、图标（.ui、.qrc、.py等）**

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/22fe415ccb634d339497f8ae47ac8f30.png)

集成了**高精度模型（mAP@0.5 达 0.923）**与**完整的 PyQt5 可视化界面**，是一个典型的工业级 AI 落地项目。

我给大家写下从 YOLOv11 模型训练到 PyQt5 界面逻辑的完整流程。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/84cf2e02c1d94c64b94a081064fe85cb.png)
### 项目文件结构清单![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/766e4183855146a99cef6331b164403f.png)


建议按照以下结构组织你的项目文件，以确保代码能够正确调用模型和资源：

| 文件夹/文件 | 说明 | 关键内容 |
| :--- | :--- | :--- |
| **`/dataset`** | 数据集根目录 | 存放所有原始图片与标注文件 |
| `/images` | 图片数据 | `train`, `val`, `test` 三个子文件夹 |
| `/labels` | YOLO标注 | 对应的 `.txt` 文件 (归一化坐标) |
| `pantograph.yaml` | 数据集配置 | 定义路径、类别数(nc:3)、类别名称 |
| **`/models`** | 模型权重 | `best.pt` (训练好的YOLOv11权重) |
| **`/ui`** | 界面资源 | `main_window.ui` (Qt Designer设计文件), `icons.qrc` |
| **`train.py`** | 训练入口 | YOLOv11 训练脚本 |
| **`main.py`** | 系统入口 | PyQt5 主程序，负责调用模型和显示界面 |
| **`requirements.txt`** | 环境依赖 | `torch`, `ultralytics`, `PyQt5`, `opencv-python` |

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b4c8998c779640c191054c56f7fe9c17.png)
### 核心代码实现

#### 数据集配置 (`pantograph.yaml`)

首先，需要在数据集目录下创建配置文件，告诉 YOLO 模型如何读取数据。

```yaml
# dataset/pantograph.yaml
path: ./dataset  # 数据集根路径
train: images/train  # 训练集图片路径
val: images/val      # 验证集图片路径
test: images/test    # 测试集图片路径

# 类别信息
nc: 3
names: ['strip', 'contact_point', 'mast'] 
```

#### YOLOv11 模型训练代码 (`train.py`)

使用 Ultralytics 库进行模型训练。由于受电弓的“条带”和“立柱”属于细长物体，建议保持较高的输入分辨率（如 640）。

```python
from ultralytics import YOLO

def train_pantograph_model():
    # 1. 加载 YOLOv11 nano 模型 (轻量级，适合实时检测)
    # 如果需要更高精度，可改为 'yolov11s.pt' 或 'yolov11m.pt'
    model = YOLO('yolov11n.pt') 

    # 2. 开始训练
    results = model.train(
        data='dataset/pantograph.yaml', # 数据集配置文件路径
        epochs=50,                      # 训练轮数
        imgsz=640,                      # 输入图像尺寸
        batch=16,                       # 批次大小 (根据显存调整)
        name='pantograph_v11',          # 训练任务名称
        project='runs/train',           # 保存项目的根目录
        device=0,                       # 使用 GPU (0表示第一张显卡), CPU则设为 'cpu'
        patience=10,                    # 早停策略，10轮无提升则停止
        save=True,                      # 保存模型权重
        save_period=5                   # 每5轮保存一次
    )

if __name__ == '__main__':
    train_pantograph_model()
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6af65c37c44f4fee9f68642b2351c390.png)

#### PyQt5 检测系统主程序 (`main.py`)

这是系统的核心，负责加载界面、调用 YOLO 模型进行推理，并将结果显示在表格和图像区域。

```python
import sys
import cv2
import torch
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QTableWidgetItem, QMessageBox
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from ultralytics import YOLO

# --- 假设你已经通过 pyuic5 将 .ui 文件转换为了 ui_main.py ---
# from ui_main import Ui_MainWindow 

class DetectionThread(QThread):
    # 自定义信号，用于传递检测结果
    result_signal = pyqtSignal(object, float) 

    def __init__(self, model, source):
        super().__init__()
        self.model = model
        self.source = source # 图片路径或视频流
        self.running = True

    def run(self):
        # 推理逻辑
        results = self.model(self.source, stream=True) # stream=True 用于视频/摄像头
        for r in results:
            if not self.running:
                break
            # 处理单帧结果
            im_array = r.plot() # 绘制检测结果
            im = QImage(im_array.data, im_array.shape[1], im_array.shape[0], QImage.Format_RGB888).rgbSwapped()
            self.result_signal.emit(im, r.speed['inference']) # 发送图像和推理时间
        self.running = False

class PantographSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        # self.ui = Ui_MainWindow()
        # self.ui.setupUi(self)
        
        # --- 模拟界面初始化 ---
        self.setWindowTitle("基于YOLOv11的受电弓设备检测系统")
        self.setGeometry(100, 100, 1200, 800)
        
        # 1. 加载模型
        self.model = YOLO('models/best.pt') # 加载训练好的权重
        self.current_image_path = ""

        # 2. 绑定按钮事件 (伪代码，需对应你的UI对象名)
        # self.ui.btn_load_image.clicked.connect(self.load_image)
        # self.ui.btn_detect.clicked.connect(self.detect_image)

    def load_image(self):
        # 打开文件对话框
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", ".", "Image Files (*.png *.xpm *.jpg)")
        if file_path:
            self.current_image_path = file_path
            # 显示原图
            pixmap = QPixmap(file_path).scaled(640, 640, Qt.KeepAspectRatio)
            # self.ui.label_image.setPixmap(pixmap)

    def detect_image(self):
        if not self.current_image_path:
            return
            
        # 执行推理
        results = self.model(self.current_image_path)
        result = results[0]
        
        # 1. 绘制结果
        im_array = result.plot() # 获取绘制了边框的图像
        im = QImage(im_array.data, im_array.shape[1], im_array.shape[0], QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(im).scaled(640, 640, Qt.KeepAspectRatio)
        # self.ui.label_image.setPixmap(pixmap)

        # 2. 更新表格信息
        # self.ui.table_results.setRowCount(0) # 清空表格
        boxes = result.boxes
        for box in boxes:
            # 获取数据
            cls_id = int(box.cls[0])
            conf = box.conf[0].item()
            xyxy = box.xyxy[0].tolist()
            label = result.names[cls_id]

            # 插入表格行
            row_position = self.ui.table_results.rowCount()
            self.ui.table_results.insertRow(row_position)
            
            self.ui.table_results.setItem(row_position, 0, QTableWidgetItem(str(row_position + 1)))
            self.ui.table_results.setItem(row_position, 1, QTableWidgetItem(label))
            self.ui.table_results.setItem(row_position, 2, QTableWidgetItem(f"{conf:.2f}"))
            self.ui.table_results.setItem(row_position, 3, QTableWidgetItem(f"{xyxy}"))

        # 3. 更新统计信息
        # self.ui.label_count.setText(f"目标数目: {len(boxes)}")
        # self.ui.label_time.setText(f"用时: {result.speed['inference'] / 1000:.3f}s")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = PantographSystem()
    window.show()
    sys.exit(app.exec_())
```

### 代码关键点解析

1. **模型加载**：`YOLO('models/best.pt')` 直接加载你训练好的权重，无需重新定义网络结构。
2. **结果可视化**：`result.plot()` 是 Ultralytics 库非常方便的函数，它会自动在图像上画出边界框和标签，返回的是 NumPy 数组，可以直接转换为 Qt 的 `QImage`。
3. **表格交互**：通过 `table_results.setItem` 动态填充检测结果，实现了截图中右下角的数据列表功能。
4. **线程处理**：对于视频或摄像头检测，必须使用 `QThread`（如代码中的 `DetectionThread`），否则界面会因为推理计算而卡死。

你可以将上述代码填入对应的文件中，配置好环境后即可运行。
