# Homework A2 - Streamlit 图像处理工具箱

入口：`app.py`

## 功能
- 空间滤波：Box / Gaussian / Median / Sobel
- 梯度方向分析：选取局部区域并绘制方向直方图
- 频率域滤波：低通 / 高通，以及图像变换对频谱影响

## 本地运行
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud 部署
1. 将本目录作为一个独立 GitHub 仓库推送（仓库根目录包含 `app.py` 与 `requirements.txt`）
2. 在 Streamlit Community Cloud 新建 App
3. Main file path 填：`app.py`
