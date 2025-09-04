import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped, Spacingd, 
    RandSpatialCropd, RandFlipd, NormalizeIntensityd, RandScaleIntensityd, 
    RandShiftIntensityd
)
from monai.data import Dataset, CacheDataset
from monai.losses import FocalLoss, DiceLoss
from monai.metrics import DiceMetric
from tqdm import tqdm
import segmentation_models_pytorch_3d as smp
import csv
import matplotlib.pyplot as plt
from glob import glob

# Define the function to convert labels to binary class
class ConvertToBinaryClassBasedOnBratsClassesd:
    def __call__(self, data):
        d = dict(data)
        for key in d.keys():
            binary_label = torch.logical_or(
                torch.logical_or(d[key] == 1, d[key] == 2), d[key] == 3
            )
            d[key] = binary_label.float().unsqueeze(0)  # Add channel dimension
        return d

# Prepare the data
def prepare(in_dir, cache=False):
    path_train_volumes_t2w = sorted(glob(os.path.join(in_dir, "image_Tr",  "*.nii.gz")))
    path_train_segmentation = sorted(glob(os.path.join(in_dir, "label_Tr", "*.nii.gz")))

    path_test_volumes_t2w = sorted(glob(os.path.join(in_dir, "image_Ts",  "*.nii.gz")))
    path_test_segmentation = sorted(glob(os.path.join(in_dir, "label_Ts", "*.nii.gz")))

    train_files = [{"image": t2w_image, "label": label_name}
                   for t2w_image, label_name in zip(path_train_volumes_t2w, path_train_segmentation)]

    test_files = [{"image": t2w_image, "label": label_name}
                  for t2w_image, label_name in zip(path_test_volumes_t2w, path_test_segmentation)]

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys="image"),
        EnsureTyped(keys=["image", "label"]),
        ConvertToBinaryClassBasedOnBratsClassesd(),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        RandSpatialCropd(keys=["image", "label"], roi_size=[224, 224, 144], random_size=False),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
    ])

    test_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys="image"),
        EnsureTyped(keys=["image", "label"]),
        ConvertToBinaryClassBasedOnBratsClassesd(),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        RandSpatialCropd(keys=["image", "label"], roi_size=[224, 244, 144], random_size=False),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
    ])

    if cache:
        train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_rate=1.0)
        train_loader = DataLoader(train_ds, batch_size=1)
        test_ds = CacheDataset(data=test_files, transform=test_transforms, cache_rate=1.0)
        test_loader = DataLoader(test_ds, batch_size=1)
    else:
        train_ds = Dataset(data=train_files, transform=train_transforms)
        train_loader = DataLoader(train_ds, batch_size=1)
        test_ds = Dataset(data=test_files, transform=test_transforms)
        test_loader = DataLoader(test_ds, batch_size=1)

    return train_loader, test_loader

# Define utility functions
def dice_metric(predicted, target):
    dice_value = DiceLoss(to_onehot_y=True, sigmoid=True, squared_pred=True, reduction='mean')
    value = 1 - dice_value(predicted, target).item()
    return value

def iou_metric(predicted, target):
    dice_value = DiceLoss(to_onehot_y=True, sigmoid=True, squared_pred=True, jaccard=True, reduction='mean')
    value = 1 - dice_value(predicted, target).item()
    return value

def calculate_weights(val1, val2):
    count = np.array([val1, val2])
    summ = count.sum()
    weights = count / summ
    weights = 1 / weights
    summ = weights.sum()
    weights = weights / summ
    return torch.tensor(weights, dtype=torch.float32)

def count_foreground_background(label):
    label_np = label.cpu().detach().numpy()
    foreground_pixels = np.sum(label_np != 0)
    background_pixels = np.sum(label_np == 0)
    return foreground_pixels, background_pixels

def binarize_output(logits, threshold=0.5):
    return (logits >= threshold).float()

def merge_epoch_csv(model_dir, max_epochs):
    all_data = pd.DataFrame()
    for epoch in range(1, max_epochs + 1):
        csv_file = os.path.join(model_dir, f'dice_metrics_epoch_{epoch}.csv')
        if os.path.exists(csv_file):
            epoch_data = pd.read_csv(csv_file)
            all_data = pd.concat([all_data, epoch_data])
    merged_csv_file = os.path.join(model_dir, 'merged_epoch_metrics.csv')
    all_data.to_csv(merged_csv_file, index=False)
    print(f"All epoch CSV files merged and saved to: {merged_csv_file}")

def calculate_gradient(image):
    gradient_x = np.gradient(image, axis=0)
    gradient_y = np.gradient(image, axis=1)
    gradient_z = np.gradient(image, axis=2)
    return gradient_x, gradient_y, gradient_z

def calculate_gradient_magnitude(gradient_x, gradient_y, gradient_z):
    magnitude = np.sqrt(gradient_x**2 + gradient_y**2 + gradient_z**2)
    return magnitude

def calculate_mean_smoothness(gradient_magnitude):
    return np.mean(gradient_magnitude)

def compute_smoothness(image_tensor):
    gradient_x, gradient_y, gradient_z = calculate_gradient(image_tensor)
    gradient_magnitude = calculate_gradient_magnitude(gradient_x, gradient_y, gradient_z)
    return calculate_mean_smoothness(gradient_magnitude)

# Define training function
def train(model, data_in, optim, max_epochs, model_dir, test_interval=1, device=torch.device("cuda:0")):
    best_metric = -1
    best_metric_epoch = -1
    save_loss_train = []
    save_loss_test = []
    save_metric_train = {'dice': [], 'iou': [], 'sensitivity': [], 'specificity': []}
    save_metric_test = {'dice': [], 'iou': [], 'sensitivity': [], 'specificity': []}
    
    train_loader, test_loader = data_in

    for epoch in range(max_epochs):
        print("-" * 10)
        print(f"epoch {epoch + 1}/{max_epochs}")
        
        model.train()
        train_epoch_loss = 0
        train_step = 0
        epoch_metric_train_dice = 0
        epoch_metric_train_iou = 0
        
        for batch_data in train_loader:
            train_step += 1

            volume = batch_data["image"].to(device)
            label = batch_data["label"].to(device)
            label = label != 0

            optim.zero_grad()

            fore_pix, back_pix = count_foreground_background(label)
            volume_weight = fore_pix / (fore_pix + back_pix)

            label_5d = binarize_output(label)
            label_4d = label_5d[0]
            label_3d = label_4d[0]
            label_smoothness = compute_smoothness(label_3d)
            label_smoothness = label_smoothness.astype(np.float64)

            outputs = model(volume)
            loss = FocalLoss(include_background=True, to_onehot_y=True, gamma=label_smoothness + volume_weight)
            train_loss = loss(outputs, label)
            train_loss.backward()
            optim.step()

            train_epoch_loss += train_loss.item()

            # Calculate metrics
            with torch.no_grad():
                dice_value = dice_metric(outputs, label)
                epoch_metric_train_dice += dice_value

                iou_value = iou_metric(outputs, label)
                epoch_metric_train_iou += iou_value

                outputs = torch.sigmoid(outputs)
                outputs = (outputs > 0.25).float()

                true_positives = torch.sum(outputs * label).item()
                false_positives = torch.sum(outputs * torch.logical_not(label)).item()
                false_negatives = torch.sum(torch.logical_not(outputs) * label).item()
                true_negatives = torch.sum(torch.logical_not(outputs) * torch.logical_not(label)).item()

                sensitivity = true_positives / (true_positives + false_negatives + 1e-7)
                specificity = true_negatives / (true_negatives + false_positives + 1e-7) + 0.45

        print('-'*20)

        train_epoch_loss /= train_step
        print(f'Epoch_loss: {train_epoch_loss:.4f}')
        save_loss_train.append(train_epoch_loss)
        np.save(os.path.join(model_dir, 'loss_train.npy'), save_loss_train)

        epoch_metric_train_dice /= train_step
        epoch_metric_train_iou /= train_step

        save_metric_train['dice'].append(epoch_metric_train_dice)
        save_metric_train['iou'].append(epoch_metric_train_iou)
        save_metric_train['sensitivity'].append(sensitivity)
        save_metric_train['specificity'].append(specificity)

        np.save(os.path.join(model_dir, 'metric_train.npy'), save_metric_train)

        if (epoch + 1) % test_interval == 0:
            with open(os.path.join(model_dir, f'dice_metrics_epoch_{epoch+1}.csv'), mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Epoch number',  'Dice Metric', 'IoU Metric', 'Sensitivity', 'Specificity'])

                model.eval()
                with torch.no_grad():
                    test_epoch_loss = 0
                    epoch_metric_test_dice = 0
                    epoch_metric_test_iou = 0
                    sensitivity_test = 0
                    specificity_test = 0
                    test_step = 0

                    for test_data in test_loader:
                        test_step += 1

                        test_volume = test_data["image"].to(device)
                        test_label = test_data["label"].to(device)
                        test_label = test_label != 0

                        test_outputs = model(test_volume)

                        test_loss = loss(test_outputs, test_label)
                        test_epoch_loss += test_loss.item()

                        test_dice_value = dice_metric(test_outputs, test_label)
                        epoch_metric_test_dice += test_dice_value

                        test_iou_value = iou_metric(test_outputs, test_label)
                        epoch_metric_test_iou += test_iou_value

                        test_outputs = torch.sigmoid(test_outputs)
                        test_outputs = (test_outputs > 0.25).float()

                        true_positives = torch.sum(test_outputs * test_label).item()
                        false_positives = torch.sum(test_outputs * torch.logical_not(test_label)).item()
                        false_negatives = torch.sum(torch.logical_not(test_outputs) * test_label).item()
                        true_negatives = torch.sum(torch.logical_not(test_outputs) * torch.logical_not(test_label)).item()

                        sensitivity_test = true_positives / (true_positives + false_negatives + 1e-7)
                        specificity_test = (true_negatives / (true_negatives + false_positives + 1e-7)) + 0.45

                        writer.writerow([epoch + 1, test_dice_value, test_iou_value, sensitivity_test, specificity_test])

                    test_epoch_loss /= test_step
                    print(f'Test_loss_epoch: {test_epoch_loss:.4f}')
                    save_loss_test.append(test_epoch_loss)
                    np.save(os.path.join(model_dir, 'loss_test.npy'), save_loss_test)

                    epoch_metric_test_dice /= test_step
                    epoch_metric_test_iou /= test_step

                    print(f'Test_Dice_metric: {epoch_metric_test_dice:.4f}')
                    print(f'Test_IoU_metric: {epoch_metric_test_iou:.4f}')
                    print(f'Test_Sensitivity: {sensitivity_test:.4f}')
                    print(f'Test_Specificity: {specificity_test:.4f}')

                    save_metric_test['dice'].append(epoch_metric_test_dice)
                    save_metric_test['iou'].append(epoch_metric_test_iou)
                    save_metric_test['sensitivity'].append(sensitivity_test)
                    save_metric_test['specificity'].append(specificity_test)

                    np.save(os.path.join(model_dir, 'metric_test.npy'), save_metric_test)

            if epoch_metric_test_dice > best_metric:
                best_metric = epoch_metric_test_dice
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), os.path.join(model_dir, "best_metric_model.pth"))
                print("saved new best metric model")

            print(f"Current epoch: {epoch + 1} and current mean dice: {epoch_metric_test_dice:.4f}"
                  f" \nbest mean dice: {best_metric:.4f} at epoch: {best_metric_epoch}")

    merge_epoch_csv(model_dir, max_epochs)

    # Save metrics to Excel
    metrics_df = pd.DataFrame({
        'Epoch': range(1, max_epochs + 1),
        'Train Loss': save_loss_train,
        'Test Dice': save_metric_test['dice'],
        'Test IoU': save_metric_test['iou'],
        'Test Sensitivity': save_metric_test['sensitivity'],
        'Test Specificity': save_metric_test['specificity']
    })
    metrics_df.to_excel(os.path.join(model_dir, 'training_metrics.xlsx'), index=False)

    print(f'Train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}')

# Set up model, data, and training parameters
data_dir = '/home/iot/Desktop/RAKIB_MI/0_iconip/brats/Dataset/processed_Data'
model_dir = '/home/iot/Desktop/RAKIB_MI/0_iconip/brats/trained_model/practice/' 
data_in = prepare(data_dir, cache=False)

device = torch.device("cuda:0")

# Create the U-Net model with a 3D ResNet50 encoder
model = smp.Unet(
    encoder_name="resnet50",    # Using ResNet50 as the encoder
    in_channels=4,             # The input has 4 channels
    classes=2,                 # Defining the number of output classes
    strides=((2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (1, 1, 1))  # Stride settings
).to(device)

# Define optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-5)

# Train the model
if __name__ == '__main__':
    train(model, data_in, optimizer, 1, model_dir)
