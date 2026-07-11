import numpy as np
import cv2

with np.load("mnist.npz") as data:
    print(data['x_train'].shape)
    print(data['y_train'].shape)

    image = data['x_train'][0]
    #image = cv2.cvtColor("troi", cv2.COLOR_GRAY2BGR)
#     image = cv2.imread("troi dep.png")
#     image[:,:,0]=0
#     image[:,:,2]=0

# #     image[:,:,0]  # Blue
# # image[:,:,1]  # Green
# # image[:,:,2]  # Red
#    # cv2.imwrite("troi dep.png", image)

#     # image = cv2.imread("troi dep.png")

    cv2.imwrite("test2.png", image)

print("Done")