from torchvision.datasets import MNIST
dataset= MNIST("data", train= True, download=True)

index= 500
image, label= dataset[index]
image.show()
print(image)
print(label)