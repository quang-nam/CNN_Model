import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MNISTDataset
from model import AdvancedCNN

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset
train_dataset = MNISTDataset(
    data_path="/home/students/Documents/demo/data/MNIST/raw",
    is_train=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4
)

# Model
model = AdvancedCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 10

for epoch in range(num_epochs):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)
        # làm sạch buffer ko nhất thiết cần nhớ lại bước phía trước 
        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward() # backpropagation de tinh gradient

        optimizer.step() # update tham số mô hình 

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Loss: {running_loss/len(train_loader):.4f}"
    )