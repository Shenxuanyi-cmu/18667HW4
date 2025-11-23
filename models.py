import torch
import torch.nn as nn
import torch.nn.functional as F
import math 

class ConvNet(nn.Module):
    """
    A Convolutional Neural Network (CNN) for image classification, designed to work with single-channel (grayscale) images.
    """
    def __init__(self):
        super(ConvNet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2))
        self.fc1 = nn.Linear(64 * 6 * 6, 600)
        self.fc2 = nn.Linear(600, 120)
        self.fc3 = nn.Linear(120, 10)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)  
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        return out
    
""" LoRA-enabled Model """

class LoRALinear(nn.Module):
    """
    LoRA Linear layer for a LoRA-Enabled model 
    """
    def __init__(self, in_features, out_features, rank):
        super(LoRALinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank  # Rank of the LoRA adapters

        # Original weight (frozen during fine-tuning)
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        # TODO: Freeze self.weight for problem 3A
        self.weight.requires_grad = False
    
        self.bias = nn.Parameter(torch.Tensor(out_features))

        # LoRA adapters
        self.lora_A = nn.Parameter(torch.Tensor(rank, in_features))
        self.lora_B = nn.Parameter(torch.Tensor(out_features, rank))

        self.init_parameters()

    def init_parameters(self):
        # Initialize original weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # Initialize bias
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

        # TODO: Initialize the LoRA parameters for problem 3A
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B)



    def forward(self, x):
        # TODO: Fill out this method for problem 3A
        base_output = torch.nn.functional.linear(x, self.weight, self.bias)

        lora_A_output = torch.nn.functional.linear(x, self.lora_A)

        lora_output = torch.nn.functional.linear(lora_A_output, self.lora_B)
    
        return  base_output + lora_output

    
class LoRAConvNet(nn.Module):
    """
    A Convolutional Neural Network (CNN) for image classification with LoRA Linear layers, designed to work with single-channel (grayscale) images.
    """

    def __init__(self, rank):
        # TODO: Fill out this method for problem 3B 
        super(LoRAConvNet, self).__init__()

        # Keep convolution layers same as ConvNet
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Replace linear layers with LoRA versions
        self.fc1 = LoRALinear(64 * 6 * 6, 600, rank)
        self.fc2 = LoRALinear(600, 120, rank)
        self.fc3 = LoRALinear(120, 10, rank)

    def forward(self, x):
        # TODO: Fill out this method for problem 3B 
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)   # Flatten
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        return out