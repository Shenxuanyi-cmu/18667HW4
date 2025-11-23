import torch 
from tqdm import tqdm
import copy 
import numpy as np

def train(model, trainloader, opt, max_iters): 
    """
    Trains a given model for a specified number of iterations using data from a DataLoader.
    
    Args:
        model (torch.nn.Module): The neural network model to be trained.
        trainloader (torch.utils.data.DataLoader): A DataLoader that provides batches of training data (inputs and targets).
        opt (torch.optim.Optimizer): The optimizer used to update the model's parameters during training.
        max_iters (int): The maximum number of iterations (batches) to train the model for.
    
    Returns:
        None
    """
    model.train()
    device = next(model.parameters()).device

    for i, (inputs, targets) in enumerate(trainloader): 
        if i == max_iters: 
            break  

        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.set_grad_enabled(True):
            outputs = model(inputs)
            loss = torch.nn.functional.cross_entropy(outputs, targets)
            
        opt.zero_grad()
        loss.backward()    
        opt.step() 

def eval(model, testloader): 
    """
    Evaluates the performance of a model on a test dataset and computes the accuracy.
    
    Args:
        model (torch.nn.Module): The neural network model to be evaluated.
        testloader (torch.utils.data.DataLoader): A DataLoader that provides batches of test data (inputs and targets).
    
    Returns:
        float: The accuracy of the model on the test dataset, calculated as the proportion of correctly classified examples.
    """
    model.eval()
    device = next(model.parameters()).device
    total_err = 0
    total_counts = 0

    for inputs, targets in testloader: 
        inputs = inputs.to(device)              
        targets = targets.to(device) 

        with torch.set_grad_enabled(False):
            outputs = model(inputs)
        
        err = err = (targets != outputs.argmax(1)).sum()
        counts = torch.ones(len(inputs))

        total_err += err 
        total_counts += counts.sum()

    accuracy = (1 - total_err/total_counts).item()
    return accuracy

def diff_models(init_model, final_model):
    """
    Calculate the difference between two PyTorch models and return a new model containing the differences.
    
    Args:
        init_model (torch.nn.Module): The initial model (before training).
        final_model (torch.nn.Module): The final model (after training).
    
    Returns:
        diff_model (torch.nn.Module): A new model containing the difference between init_model - final_model.
    """
    diff_model = copy.deepcopy(init_model)
    
    with torch.no_grad():
        for (name, param_init), (_, param_final) in zip(init_model.named_parameters(), final_model.named_parameters()):
            diff_param = param_init - param_final
            diff_model.state_dict()[name].copy_(diff_param)
    
    return diff_model

def sum_models(model1, model2):
    """
    Creates a new model where each parameter is the sum of the corresponding parameters
    in model1 and model2.
    
    Args:
        model1 (torch.nn.Module): The first PyTorch model.
        model2 (torch.nn.Module): The second PyTorch model.
    
    Returns:
        sum_model (torch.nn.Module): A new model where each parameter is the sum of the corresponding
                                     parameters from model1 and model2.
    """
    sum_model = copy.deepcopy(model1)
    
    with torch.no_grad():
        for (name, param1), (_, param2) in zip(model1.named_parameters(), model2.named_parameters()):
            sum_param = param1 + param2
            sum_model.state_dict()[name].copy_(sum_param)
    
    return sum_model

def update_model(init_model, diff_model): 
    """
    In-place update of the initial model with the diff model, where
    init_model is updated as init_model - diff_model.
    
    Args:
        init_model (torch.nn.Module): The initial model to be updated.
        diff_model (torch.nn.Module): The model containing parameter differences.
    """
    with torch.no_grad():
        for (name, param_init), (_, param_diff) in zip(init_model.named_parameters(), diff_model.named_parameters()):
            param_init.copy_(param_init - param_diff)

def agg_models(server_model, client_models): 
    """
    Aggregates the parameters of multiple client models by averaging them and updating the server model with the averaged parameters.
    
    Args:
        server_model (torch.nn.Module): The server model that will be updated with the averaged parameters from the client models.
        client_models (List[torch.nn.Module]): A list of client models whose parameters will be averaged to update the server model.
    
    Returns:
        None
    """
    for param_avg, param_list in zip(server_model.parameters(), zip(*[model.parameters() for model in client_models])):
        with torch.no_grad():
            param_avg.data.copy_(torch.stack([param.data for param in param_list]).mean(dim=0))

def krum_agg(client_models, f):
    """
    Selects a client model based on the Krum robust aggregation method, which mitigates the influence of adversarial or noisy clients 
    by choosing the model that is closest to most other models in terms of parameter distance.

    Args:
        client_models (List[torch.nn.Module]): A list of client models to be aggregated, where each model has the same architecture and parameter sizes.
        f (int): The maximum number of faulty or malicious clients. The selected model is the one with minimal sum of distances to its 
                m - f - 2 closest neighbors, where m is the total number of clients.

    Returns:
        torch.nn.Module: The selected client model that has minimal distance to the majority of other models according to the Krum aggregation method.
    """
    # TODO: Fill out this method for problem 2A

    m = len(client_models)

    # Flatten parameters of each model into a vector
    flat_params = []
    for model in client_models:
        vec = []
        for p in model.parameters():
            vec.append(p.data.view(-1))
        flat_params.append(torch.cat(vec))
    flat_params = torch.stack(flat_params)   # shape [m, d]

    # Pairwise distances: [m, m]
    dist_matrix = torch.cdist(flat_params, flat_params, p=2)

    scores = []
    for i in range(m):
        # distances to others, excluding self
        dists = dist_matrix[i].clone()
        dists[i] = float('inf')

        # sum of closest (m - f - 2) distances
        nb_count = m - f - 2
        closest = torch.topk(dists, nb_count, largest=False).values
        score = closest.sum()
        scores.append(score)

    # Pick index with minimum score
    best_idx = torch.argmin(torch.tensor(scores))

    return client_models[best_idx]

def gen_random_noise(model, sigma): 
    """
    Generates a new noise model with the same shape as the original model. Every parameter in the noise model is drawn from a Normal distribution with 
    mean 0 and standard deviation sigma 

    Args:
        model (torch.nn.Module): The original model from which a noisy version is created.
        sigma (float): The standard deviation of the Gaussian noise for each parameter. 
    Returns:
        noise_model (torch.nn.Module): A new instance of the original model where each parameter is randomly generated using a Normal distribution
    
    """
    noise_model = copy.deepcopy(model)

    
    for param in noise_model.parameters():
        param.data = torch.normal(
            mean=0.0, 
            std=sigma, 
            size=param.data.shape,
            device=param.data.device
        )

    return noise_model
       

def fl_train(server_model, clients, comm_rounds, lr, momentum, local_iters, testloader, sigma=0.0):
    """
    Trains a model using Federated Learning (FL) by conducting multiple communication rounds between a central server and clients.

    Args:
        server_model (torch.nn.Module): The central model hosted on the server, which will be updated based on client models.
        clients (List[torch.utils.data.DataLoader]): A list of DataLoaders, each providing training data for a client.
        comm_rounds (int): The number of communication rounds between the server and the clients.
        lr (float): The learning rate for local client training.
        momentum (float): The momentum for the SGD optimizer used in local client training.
        local_iters (int): The number of local training iterations for each client
        testloader (torch.utils.data.DataLoader): The DataLoader for evaluating the global model's accuracy after each round.
        sigma (float, optional): Standard deviation for noise model 

    Returns:
        List[float]: A list of accuracy values recorded after each communication round. The first value in the list should be the server model's initial performance 

    """
    # TODO: This contains the basic code for FedAvg. You will need to add global and local DP to this method for problems 1B and 1C. 
    # Make sure you are not using DP in the aggregation for problem 3 as this method will be reused for LoRA-based FL training. 

    USE_GLOBAL_DP = True      # ← For Question 1B
    USE_LOCAL_DP  = False     # ← For Question 1C

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # <<< 新增
    server_model = server_model.to(device)    

    accuracies = []
    init_accuracy = eval(server_model, testloader)
    accuracies.append(init_accuracy)

    for round in tqdm(range(comm_rounds)): 
        client_models = []

        client_ids = list(range(len(clients)))

        # Local client updates 
        for _, client_id in enumerate(client_ids): 
            client_model = copy.deepcopy(server_model)
            client_data = clients[client_id]
            client_optimizer = torch.optim.SGD(client_model.parameters(), lr=lr, momentum=momentum)

            train(client_model, client_data, client_optimizer, local_iters)
            if USE_LOCAL_DP and sigma > 0:
                noise = gen_random_noise(client_model, sigma)
                noise_state = noise.state_dict()
                local_state = client_model.state_dict()

                for k in local_state.keys():
                    local_state[k] = local_state[k] + noise_state[k]

                client_model.load_state_dict(local_state)
            client_models.append(client_model)
        
        # Server aggregation
        agg_models(server_model, client_models)
        if USE_GLOBAL_DP and sigma > 0:
            noise = gen_random_noise(server_model, sigma)
            noise_state = noise.state_dict()
            server_state = server_model.state_dict()

            for k in server_state.keys():
                server_state[k] = server_state[k] + noise_state[k]

            server_model.load_state_dict(server_state)

        accuracy = eval(server_model, testloader)
        accuracies.append(accuracy)
    
    return accuracies

def fl_train_byzantine(server_model, clients, comm_rounds, lr, momentum, local_iters, testloader, num_adversaries): 
    """
    Trains a model using Federated Learning (FL) in the presence of adversaries by conducting multiple communication rounds between a central server and clients.

    Args:
        server_model (torch.nn.Module): The central model hosted on the server, which will be updated based on client models and adversarial models.
        clients (List[torch.utils.data.DataLoader]): A list of DataLoaders, each providing training data for a client.
        comm_rounds (int): The number of communication rounds between the server and the clients.
        lr (float): The learning rate for local client training.
        momentum (float): The momentum for the SGD optimizer used in local client training.
        local_iters (int): The number of local training iterations for each client (not including adversarial models)
        testloader (torch.utils.data.DataLoader): The DataLoader for evaluating the global model's accuracy after each round.
        num_adversaries (float, optional): Number of randomly generated adversarial client models to use 

    Returns:
        List[float]: A list of accuracy values recorded after each communication round. The first value in the list should be the server model's initial performance 
    """
    # TODO: This method currently contains the same code as fl_train. You will need to update it to include adversaries in problem 2A and 
    # Krum aggregation in problem 2B
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    server_model = server_model.to(device)

    accuracies = []
    init_accuracy = eval(server_model, testloader)
    accuracies.append(init_accuracy)

    for round in tqdm(range(comm_rounds)): 
        client_models = []

        client_ids = list(range(len(clients)))

        # Local client updates 
        for _, client_id in enumerate(client_ids): 
            client_model = copy.deepcopy(server_model)
            client_data = clients[client_id]
            client_optimizer = torch.optim.SGD(client_model.parameters(), lr=lr, momentum=momentum)

            train(client_model, client_data, client_optimizer, local_iters)
            client_models.append(client_model)

        for _ in range(num_adversaries):
            adv_model = gen_random_noise(server_model, sigma=0.001)
            client_models.append(adv_model)
        
        # Server aggregation
        winner = krum_agg(client_models, f=10)
        server_model.load_state_dict(winner.state_dict())

        accuracy = eval(server_model, testloader)
        accuracies.append(accuracy)
    
    return accuracies