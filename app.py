import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 设置页面布局
st.set_page_config(page_title="图像处理工具箱", layout="wide")
st.title("🎨 模式识别与图像处理实验平台")
st.markdown("---")

# ------------------------------
# 辅助函数
# ------------------------------
@st.cache_data
def load_image(uploaded_file):
    """从上传的文件加载图像并转为BGR（OpenCV格式）"""
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img
    return None

def show_image(img, caption="", use_rgb=True, width=400):
    """在Streamlit中显示图像（自动转换颜色）"""
    if img is None:
        return
    if use_rgb and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    st.image(img, caption=caption, width=width)

# 空间滤波器
def apply_box_filter(img, ksize):
    return cv2.blur(img, (ksize, ksize))

def apply_gaussian_filter(img, ksize, sigma):
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)

def apply_median_filter(img, ksize):
    return cv2.medianBlur(img, ksize)

def apply_sobel(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.hypot(sobelx, sobely)
    sobel = np.uint8(np.clip(sobel, 0, 255))
    return cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)

# 傅里叶变换相关
def fft_image(img, gray=True):
    """计算图像的频谱（幅度谱）"""
    if gray:
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = img.copy()
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.log(1 + np.abs(fshift))
    magnitude_spectrum = np.uint8(255 * magnitude_spectrum / np.max(magnitude_spectrum))
    return magnitude_spectrum, fshift

def apply_freq_filter(fshift, filter_type, D0=30, n=2):
    """在频率域应用低通或高通滤波器"""
    rows, cols = fshift.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    if filter_type == "低通":
        # 理想低通
        for i in range(rows):
            for j in range(cols):
                if np.sqrt((i - crow) ** 2 + (j - ccol) ** 2) <= D0:
                    mask[i, j] = 1
    else:  # 高通
        for i in range(rows):
            for j in range(cols):
                if np.sqrt((i - crow) ** 2 + (j - ccol) ** 2) >= D0:
                    mask[i, j] = 1
    fshift_filtered = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    img_back = np.uint8(img_back)
    return img_back, mask

# 梯度方向直方图（局部区域）
def compute_gradient_direction(img, x, y, w, h):
    """计算指定矩形区域的梯度方向直方图，返回角度数组和直方图数据"""
    roi = img[y:y+h, x:x+w]
    if len(roi.shape) == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # 使用Sobel计算梯度
    grad_x = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    # 忽略梯度幅值过小的点
    valid = magnitude > 10
    angles = angle[valid]
    return angles

# 图像变换（旋转、平移、缩放）
def transform_image(img, angle=0, tx=0, ty=0, scale=1.0):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    # 旋转矩阵
    M_rot = cv2.getRotationMatrix2D(center, angle, scale)
    # 平移矩阵
    M_trans = np.float32([[1, 0, tx], [0, 1, ty]])
    # 先旋转缩放，再平移
    img_rot = cv2.warpAffine(img, M_rot, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img_trans = cv2.warpAffine(img_rot, M_trans, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img_trans

# ------------------------------
# 侧边栏：功能选择
# ------------------------------
option = st.sidebar.selectbox(
    "选择功能",
    ("空间滤波器", "图像梯度演示", "频率域滤波")
)

# 全局上传图像控件（所有功能共享）
uploaded_file = st.sidebar.file_uploader("上传图像", type=["jpg", "jpeg", "png"])
# 若未上传，提供示例图像
if uploaded_file is None:
    st.sidebar.info("未上传图像，将使用内置棋盘格示例")
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    # 绘制棋盘格
    square_size = 50
    for i in range(0, 400, square_size):
        for j in range(0, 400, square_size):
            if (i // square_size + j // square_size) % 2 == 0:
                color = (255, 255, 255)
            else:
                color = (0, 0, 0)
            img[i:i+square_size, j:j+square_size] = color
else:
    img = load_image(uploaded_file)

if img is None:
    st.warning("请上传图像或使用示例图像。")
    st.stop()

# ------------------------------
# 1. 空间滤波器
# ------------------------------
if option == "空间滤波器":
    st.header("🖌️ 空间图像滤波器")
    col1, col2 = st.columns(2)
    with col1:
        show_image(img, "原始图像", width=300)
    
    filter_type = st.selectbox("滤波器类型", ("Box", "Gaussian", "Median", "Sobel"))
    ksize = st.slider("核大小 (奇数)", min_value=3, max_value=15, step=2, value=3)
    if filter_type == "Gaussian":
        sigma = st.slider("Sigma", min_value=0.1, max_value=5.0, value=1.0)
    
    if st.button("应用滤波"):
        with st.spinner("处理中..."):
            if filter_type == "Box":
                filtered = apply_box_filter(img, ksize)
            elif filter_type == "Gaussian":
                filtered = apply_gaussian_filter(img, ksize, sigma)
            elif filter_type == "Median":
                filtered = apply_median_filter(img, ksize)
            elif filter_type == "Sobel":
                filtered = apply_sobel(img)
        with col2:
            show_image(filtered, f"{filter_type} 滤波结果", width=300)

# ------------------------------
# 2. 图像梯度演示（局部区域梯度方向）
# ------------------------------
elif option == "图像梯度演示":
    st.header("📐 图像梯度方向分析")
    st.markdown("框选图像中的局部区域，计算该区域内每个像素的梯度方向，并显示直方图。")
    col1, col2 = st.columns(2)
    with col1:
        # 显示图像并允许用户框选（使用滑块指定矩形）
        show_image(img, "原始图像（请在右侧设置矩形区域）", width=400)
    
    # 获取图像尺寸
    h, w = img.shape[:2]
    with col2:
        st.subheader("选择局部区域")
        x = st.slider("左上角 X", 0, w-10, w//4)
        y = st.slider("左上角 Y", 0, h-10, h//4)
        rect_w = st.slider("宽度", 10, w-x, 100)
        rect_h = st.slider("高度", 10, h-y, 100)
        # 显示矩形区域预览
        img_copy = img.copy()
        cv2.rectangle(img_copy, (x, y), (x+rect_w, y+rect_h), (0, 255, 0), 2)
        show_image(img_copy, "框选区域预览", width=400)
    
    if st.button("计算梯度方向"):
        angles = compute_gradient_direction(img, x, y, rect_w, rect_h)
        if len(angles) == 0:
            st.warning("所选区域内梯度幅值过小，无法计算有效方向。")
        else:
            # 绘制直方图 - 这里将标签改为英文
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(angles, bins=36, range=(0, 360), alpha=0.7, edgecolor='black')
            ax.set_title(f"Gradient Direction Histogram (Region {x},{y} {rect_w}x{rect_h})")  # 英文标题
            ax.set_xlabel("Angle (degrees)")  # 英文横坐标
            ax.set_ylabel("Frequency")        # 英文纵坐标
            st.pyplot(fig)
            # 计算主方向
            hist, bins = np.histogram(angles, bins=36, range=(0, 360))
            main_angle = bins[np.argmax(hist)] + 5  # 粗略估计
            st.info(f"主梯度方向约为 {main_angle:.1f}°")

# ------------------------------
# 3. 频率域滤波与谱图分析
# ------------------------------
elif option == "频率域滤波":
    st.header("🌊 频率域图像处理")
    tab1, tab2 = st.tabs(["低通/高通滤波", "旋转/平移/缩放对频谱的影响"])
    
    with tab1:
        st.subheader("傅里叶变换与滤波")
        col1, col2 = st.columns(2)
        with col1:
            show_image(img, "原始图像", width=300)
        # 计算原始频谱并显示
        mag_spectrum, fshift = fft_image(img)
        with col2:
            show_image(mag_spectrum, "幅度谱 (对数变换)", width=300, use_rgb=False)
        
        filter_type = st.radio("滤波器类型", ("低通", "高通"))
        D0 = st.slider("截止频率 (D0)", min_value=5, max_value=150, value=30)
        if st.button("应用频率域滤波"):
            filtered_img, mask = apply_freq_filter(fshift, filter_type, D0)
            col1, col2, col3 = st.columns(3)
            with col1:
                show_image(filtered_img, f"{filter_type}滤波结果", width=300, use_rgb=False)
            with col2:
                # 显示滤波器掩模（可选）
                mask_vis = np.uint8(255 * mask)
                show_image(mask_vis, "滤波器掩模", width=300, use_rgb=False)
            # 显示滤波后的频谱
            _, fshift_filtered = fft_image(filtered_img, gray=True)
            mag_filtered, _ = fft_image(filtered_img, gray=True)
            with col3:
                show_image(mag_filtered, "滤波后幅度谱", width=300, use_rgb=False)
    
    with tab2:
        st.subheader("图像变换对频谱的影响")
        st.markdown("对原图像进行旋转、平移、缩放，观察幅度谱的变化（对数显示）。")
        col1, col2 = st.columns(2)
        with col1:
            show_image(img, "原始图像", width=300)
            # 原始频谱
            orig_spec, _ = fft_image(img)
            show_image(orig_spec, "原始频谱", width=300, use_rgb=False)
        
        with col2:
            angle = st.slider("旋转角度 (度)", -180, 180, 0)
            tx = st.slider("水平平移 (像素)", -100, 100, 0)
            ty = st.slider("垂直平移 (像素)", -100, 100, 0)
            scale = st.slider("缩放因子", 0.2, 2.0, 1.0, step=0.05)
            if st.button("应用变换并查看频谱"):
                transformed = transform_image(img, angle, tx, ty, scale)
                show_image(transformed, "变换后图像", width=300)
                trans_spec, _ = fft_image(transformed)
                show_image(trans_spec, "变换后频谱", width=300, use_rgb=False)
                st.caption("注意：平移几乎不影响幅度谱（仅相位变化）；旋转会导致频谱同角度旋转；缩放会导致频谱反向缩放。")
