from torch.utils.data import Dataset, DataLoader
import idx2numpy
import os
import torch

class MNISTDataset(Dataset):

    def __init__(self, data_path, is_train=True, transform=None):

        if is_train:

            image_file = os.path.join(
                data_path,
                "train-images-idx3-ubyte"
            )

            label_file = os.path.join(
                data_path,
                "train-labels-idx1-ubyte"
            )

        else:

            image_file = os.path.join(
                data_path,
                "t10k-images-idx3-ubyte"
            )

            label_file = os.path.join(
                data_path,
                "t10k-labels-idx1-ubyte"
            )

        self.images = idx2numpy.convert_from_file(image_file)
        self.labels = idx2numpy.convert_from_file(label_file)
        self.transform= transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]
        if self.transform:
            image= self.transform(image)
        else:
            image= torch.tensor(image, dtype=torch.float32)
            image= image.unsqueeze(0)/255;
        label= torch.tensor(label, dtype= torch.long)
        return image, label


if __name__ == "__main__":

    data_path = "/home/students/Documents/demo/data/MNIST/raw"

    dataset = MNISTDataset(data_path, is_train=True)

    dataloader= DataLoader(
        dataset= dataset,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        num_workers=4
    )
    for images, labels in dataloader:
        print(images.shape, labels.shape)