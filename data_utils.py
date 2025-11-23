import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def build_mnist(n_clients, batch_size):
    """
    Builds the MNIST dataset for federated learning.
    
    Args:
        n_clients (int): The number of clients for federated learning. .
        batch_size (int): The size of the batches to be loaded by the DataLoader.
        
    Returns:
        Tuple[List[DataLoader], DataLoader]: Returns a tuple containing a list of DataLoaders for each client 
                                            (training data) and a single DataLoader for testing data.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    clients = partition_dataset(trainset,  n_clients)
    clientloaders = [DataLoader(client, batch_size=batch_size, shuffle=True) for client in clients]
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    return clientloaders, testloader

def partition_dataset(dataset, n_clients):
    """
    Partitions a dataset into subsets for multiple clients.

    Args:
        dataset (torch.utils.data.Dataset): The original dataset to be partitioned.
        n_clients (int): The number of clients.
    
    Returns:
        List[torch.utils.data.Subset]: A list of `torch.utils.data.Subset` objects, where each subset represents the 
                                       data assigned to a particular client.
    """
    clients = []
    N = len(dataset)
    rand_idx = torch.randperm(N)
    NC = N // n_clients
    for i in range(n_clients):
        idx = rand_idx[NC*i:NC*(i+1)]
        subset = torch.utils.data.Subset(dataset, idx)
        clients.append(subset)

    return clients