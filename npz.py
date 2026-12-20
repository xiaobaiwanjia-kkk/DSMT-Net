import numpy as np
import matplotlib.pyplot as plt

# 加载结果文件
data = np.load("Cri_detection_results.npz")

# 取出检测结果
detec_result = data['detection_map']

# 画图（和原来一样）
plt.imshow(detec_result.reshape(400, 400), cmap='gray')
plt.axis('off')
plt.show()