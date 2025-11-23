import argparse
from argparse import RawTextHelpFormatter
import matplotlib.pyplot as plt
import sys

# from hw4_code.models import ConvNet, LoRAConvNet
from models import ConvNet, LoRAConvNet
from data_utils import build_mnist
from train_utils import fl_train, fl_train_byzantine


def question_1b(args): 
    clients, testloader = build_mnist(args.num_clients, args.batch_size)
    all_accuracies = []
    sigma_values = [0.1, 0.01, 0.001, 0.0001]

    for sigma in sigma_values:
        model = ConvNet()
        accuracies = fl_train(model, clients, args.comm_rounds, args.lr, args.momentum, args.local_iters, testloader, sigma=sigma)
        all_accuracies.append(accuracies)
    
    # Plot the accuracies
    plt.figure(figsize=(10, 6))
    
    # Loop over each accuracy list and corresponding n_clients value
    for i, accuracies in enumerate(all_accuracies):
        plt.plot(accuracies, label=f'std={sigma_values[i]}')
    
    # Add labels and title
    plt.xlabel('Communication Rounds')
    plt.ylabel('Accuracy')
    plt.title('FL w/ Global Differential Privacy')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig('plots/question_1b.png')

def question_1c(args): 
    clients, testloader = build_mnist(args.num_clients, args.batch_size)
    all_accuracies = []
    sigma_values = [0.1, 0.01, 0.001, 0.0001]

    for sigma in sigma_values:
        model = ConvNet()
        accuracies = fl_train(model, clients, args.comm_rounds, args.lr, args.momentum, args.local_iters, testloader, sigma=sigma)
        all_accuracies.append(accuracies)
    
    # Plot the accuracies
    plt.figure(figsize=(10, 6))
    
    # Loop over each accuracy list and corresponding n_clients value
    for i, accuracies in enumerate(all_accuracies):
        plt.plot(accuracies, label=f'std={sigma_values[i]}')
    
    # Add labels and title
    plt.xlabel('Communication Rounds')
    plt.ylabel('Accuracy')
    plt.title('FL w/ Local Differential Privacy')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig('plots/question_1c.png')

def question_2a(args): 
    clients, testloader = build_mnist(args.num_clients, args.batch_size)
    all_accuracies = []
    num_adversaries = [10, 20, 30, 40]

    for adversaries in num_adversaries:
        model = ConvNet()
        accuracies = fl_train_byzantine(model, clients, args.comm_rounds, args.lr, args.momentum, args.local_iters, testloader, num_adversaries=adversaries)
        all_accuracies.append(accuracies)
    
    # Plot the accuracies
    plt.figure(figsize=(10, 6))
    
    # Loop over each accuracy list and corresponding n_clients value
    for i, accuracies in enumerate(all_accuracies):
        plt.plot(accuracies, label=f'{num_adversaries[i]} Adversaries')
    
    # Add labels and title
    plt.xlabel('Communication Rounds')
    plt.ylabel('Accuracy')
    plt.title('FedAvg w/ Adversaries')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig('plots/question_2a.png')

def question_2b(args): 
    clients, testloader = build_mnist(args.num_clients, args.batch_size)
    all_accuracies = []
    num_adversaries = [10, 20, 30, 40]

    for adversaries in num_adversaries:
        model = ConvNet()
        accuracies = fl_train_byzantine(model, clients, args.comm_rounds, args.lr, args.momentum, args.local_iters, testloader, num_adversaries=adversaries)
        all_accuracies.append(accuracies)
    
    # Plot the accuracies
    plt.figure(figsize=(10, 6))
    
    # Loop over each accuracy list and corresponding n_clients value
    for i, accuracies in enumerate(all_accuracies):
        plt.plot(accuracies, label=f'{num_adversaries[i]} Adversaries')
    
    # Add labels and title
    plt.xlabel('Communication Rounds')
    plt.ylabel('Accuracy')
    plt.title('Krum Aggregation w/ Adversaries')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig('plots/question_2b.png')

def question_3b(args): 
    clients, testloader = build_mnist(args.num_clients, args.batch_size)
    all_accuracies = []
    lora_ranks = [1, 4, 64]

    for rank in lora_ranks: 
        model = LoRAConvNet(rank=rank)
        accuracies = fl_train(model, clients, args.comm_rounds, args.lr, args.momentum, args.local_iters, testloader)
        all_accuracies.append(accuracies)

    # Plot the accuracies
    plt.figure(figsize=(10, 6))
    
    # Loop over each accuracy list and corresponding n_clients value
    for i, accuracies in enumerate(all_accuracies):
        plt.plot(accuracies, label=f'rank={lora_ranks[i]}')
    
    # Add labels and title
    plt.xlabel('Communication Rounds')
    plt.ylabel('Accuracy')
    plt.title('FedAvg w/ Different LoRA Ranks')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig('plots/question_3b.png')

def main(args):
    if args.question is None or args.question not in globals().keys(): 
        print("Please run a specific/valid question to test your code")
        sys.exit()
    
    function_name = args.question
    globals()[function_name](args)

if __name__ == '__main__': 
    parser = argparse.ArgumentParser(description='HW 4 FL Implementation', formatter_class=RawTextHelpFormatter)

    # Question Number 
    parser.add_argument('--question', type=str,
        help='Which question to run')

    # System params 
    parser.add_argument('--seed', type=int, default=0,
        help='Torch random seed')
    
    # Dataset params
    parser.add_argument('--num-clients', type=int, default=10,
        help='Number of client devices to use in FL training')
    parser.add_argument('--batch-size', type=int, default=32, 
        help='Batch size for local client training')
    
    # Server training params 
    parser.add_argument('--comm-rounds', type=int, default=30,
        help='Number of communication rounds')
    
    # Client training params 
    parser.add_argument('--lr', type=float, default=1e-3,
        help='Learning rate at client for local updates')
    parser.add_argument('--momentum', type=float, default=0.9,
        help='Momentum')
    parser.add_argument('--local-iters', type=int, default=20,
        help='Number of local iterations to use for training')
    
    args = parser.parse_args()

    main(args)