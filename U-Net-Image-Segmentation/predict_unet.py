import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from model.unet_model import unet

# بناء النموذج وتحميل الأوزان
model = unet()
model.load_weights('model/unet_weights.h5')

# تحميل الصورة
image = tf.keras.preprocessing.image.load_img('images/image.jpg', color_mode='grayscale', target_size=(256, 256))
image = tf.keras.preprocessing.image.img_to_array(image)
image = np.expand_dims(image, axis=0) / 255.0

# التنبؤ
prediction = model.predict(image)

# عرض النتائج
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(image.squeeze(), cmap='gray')
plt.title('Original Image')

plt.subplot(1, 2, 2)
plt.imshow(prediction.squeeze(), cmap='gray')
plt.title('Segmentation Map')

plt.show()
