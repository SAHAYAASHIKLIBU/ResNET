import os
import numpy as np 
import torch
import torch.nn as nn
import argparse
from torchmetrics.classification import accuracy
import torchvision
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision import datasets
from model import ResNet50 as resnet50
from accelerate import Accelerator
from torchmetrics import Accuracy
from utils import mean_std

import warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="Arguments for Image Classification Training")
parser.add_argument("--experiment_name", 
                    help="Name of Experiment being Launched", 
                    required=True, 
                    type=str)
parser.add_argument("--path_to_data", 
                    help="Path to ImageNet root folder which should contain \train and \validation folders", 
                    required=True, 
                    type=str)
parser.add_argument("--working_directory", 
                    help="Working Directory where checkpoints and logs are stored, inside a \
                    folder labeled by the experiment name", 
                    required=True, 
                    type=str)
parser.add_argument("--epochs",
                    help="Number of Epochs to Train",
                    default=90, 
                    type=int)
parser.add_argument("--save_checkpoint_interval", 
                    help="After how many epochs to save model checkpoints",
                    default=10,
                    type=int)
parser.add_argument("--num_classes", 
                    help="How many classes is our network predicting?",
                    default=1000,
                    type=int)
parser.add_argument("--batch_size", 
                    help="Effective batch size. If split_batches is false, batch size is \
                         multiplied by number of GPUs utilized ", 
                    default=512, 
                    type=int)
parser.add_argument("--gradient_accumulation_steps", 
                    help="Number of Gradient Accumulation Steps for Training", 
                    default=1, 
                    type=int)
parser.add_argument("--learning_rate", 
                    help="Starting Learning Rate for StepLR", 
                    default=0.1,
                    type=float)
parser.add_argument("--weight_decay", 
                    help="Weight decay for optimizer", 
                    default=1e-4, 
                    type=float)
parser.add_argument("--momentum",
                    help="Momentum parameter for SGD optimizer",
                    default=0.9, 
                    type=float)
parser.add_argument("--step_lr_decay",
                    help="Decay for Step LR", 
                    default=0.1, 
                    type=float)
parser.add_argument("--lr_step_size",
                    help="Number of epochs for every step", 
                    default=30, 
                    type=int)
parser.add_argument("--lr_warmup_start_factor",
                    help="Learning rate start factor (i.e if learning rate is 0.1 and start factor is 0.01, then lr warm-up from 0.1*0.01 to 0.1)",
                    default=0.1, 
                    type=float)
parser.add_argument("--bias_weight_decay",
                    help="Apply weight decay to bias",
                    default=False, 
                    action=argparse.BooleanOptionalAction)
parser.add_argument("--norm_weight_decay",
                    help="Apply weight decay to normalization weight and bias",
                    default=False, 
                    action=argparse.BooleanOptionalAction)
parser.add_argument("--max_grad_norm", 
                    help="Maximum norm for gradient clipping", 
                    default=1.0, 
                    type=float)
parser.add_argument("--img_size", 
                    help="Width and Height of Images passed to model", 
                    default=224, 
                    type=int)
parser.add_argument("--num_workers", 
                    help="Number of workers for DataLoader", 
                    default=32, 
                    type=int)
parser.add_argument("--resume_from_checkpoint", 
                    help="Checkpoint folder for model to resume training from, inside the experiment folder", 
                    default=None, 
                    type=str)
parser.add_argument("--log_with",
                    help = "Mention where you want to log with",
                    default ="wandb",
                    type = str)
args = parser.parse_args()



path_to_experiment = os.path.join(args.working_directory, args.experiment_name)

accelerator = Accelerator(project_dir = path_to_experiment,
                            gradient_accumulation_steps = args.gradient_accumulation_steps,
                            log_with = args.log_with)
                            

experiment_config = {"epochs" : args.epochs,
                    "effective_batch_size": args.batch_size * accelerator.num_processes,
                    "learning_rate": args.learning_rate}


accelerator.init_trackers(args.experiment_name, experiment_config)

accuracy_fn = Accuracy(task = "multiclass", num_classes = args.num_classes).to(accelerator.device)

model = resnet50()
if args.num_classes != 1000:
    model.fc = nn.Linear(2048, args.num_classes)


train_set = torchvision.datasets.CIFAR10(root = "./data",
                            train = True,
                            download = True,
                            transform= T.ToTensor())


test_set = torchvision.datasets.CIFAR10(root = "./data",
                            train = False,
                            download = True,
                            transform= T.ToTensor())

TRAIN_MEAN, TRAIN_STD =  mean_std(DataLoader(train_set))
TEST_MEAN, TEST_STD = mean_std(DataLoader(test_set))

print(TRAIN_MEAN)
train_transforms = T.Compose(
    [
        T.RandomResizedCrop(size=(args.img_size,args.img_size)), 
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=TRAIN_MEAN, std=TRAIN_STD)
    ]
)

test_transforms = T.Compose(
    [
        T.Resize((256,256)), 
        T.CenterCrop((args.img_size, args.img_size)),
        T.ToTensor(),
        T.Normalize(mean=TEST_MEAN, std=TEST_STD)
    ]
)


train_set = torchvision.datasets.CIFAR10(root = "./data",
                            train = True,
                            download = True,
                            transform= train_transforms)


test_set = torchvision.datasets.CIFAR10(root = "./data",
                            train = False,
                            download = True,
                            transform= test_transforms)


train_loader = DataLoader(train_set, batch_size = args.batch_size, shuffle = True, num_workers = args.num_workers)
test_loader = DataLoader(test_set, batch_size = args.batch_size, shuffle = False, num_workers = args.num_workers)


loss_fn = nn.CrossEntropyLoss()


if (not args.bias_weight_decay) or (not args.norm_weight_decay):
    accelerator.print("Disabling weight decay on bias and norm weights")
    weight_decay_params = []
    no_weight_decay_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "bias" in name and not args.bias_weight_decay:
                no_weight_decay_params.append(param)
            elif "bn" in name and not args.norm_weight_decay:
                no_weight_decay_params.append(param)
            else:
                weight_decay_params.append(param)
    
    optimizer_group = [
                {"params": weight_decay_params, "weight_decay": args.weight_decay},
                {"params": no_weight_decay_params, "weight_decay": 0.0}]
    
    optimizer = optim.SGD(optimizer_group, lr = args.learning_rate, momentum = args.momentum)
    
else:
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum)


scheduler = optim.lr_scheduler.StepLR(optimizer, step_size= args.lr_step_size, gamma = args.step_lr_decay)


model, optimizer, trainloader, testloader, scheduler = accelerator.prepare(
    model, optimizer, train_loader, test_loader, scheduler
)
accelerator.register_for_checkpointing(scheduler)
if args.resume_from_checkpoint is not None:
    accelerator.print(f"Resuming from Checkpoint: {args.resume_from_checkpoint}")
    path_to_checkpoint = os.path.join(path_to_experiment, args.resume_from_checkpoint)
    accelerator.load_state(path_to_checkpoint)
    starting_checkpoint = int(args.resume_from_checkpoint.split("_")[-1])
else:
    starting_checkpoint = 0



all_train_losses, all_test_losses = [], []
all_train_accs, all_test_accs = [], []

for epoch in range(starting_checkpoint, args.epochs+1):
    train_loss, test_loss = [], []
    train_acc, test_acc = [], []

    accumulated_loss = 0
    accumulated_acc = 0

    progress_bar = tqdm(range(len(train_loader) // args.gradient_accumulation_steps),
                                disable = not accelerator.is_main_process)

    model.train()

    for images, labels in train_loader:
        images, labels = images.to(accelerator.device), labels.to(accelerator.device)

        with accelerator.accumulate(model):
            pred = model(images)
            loss = loss_fn(pred, labels)
            accumulated_loss += loss / args.gradient_accumulation_steps
            pred = pred.argmax(axis = 1)
            accuracy = accuracy_fn(pred, labels)
            accumulated_acc += accuracy / args.gradient_accumulation_steps

            accelerator.backward(loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
        
        if accelerator.sync_gradients:
            loss_gathered = accelerator.gather_for_metrics(accumulated_loss)
            acc_gathered = accelerator.gather_for_metrics(accumulated_acc)

            train_loss.append(torch.mean(loss_gathered).item())
            train_acc.append(torch.mean(acc_gathered).item())

            accumulated_loss, accumulated_acc = 0, 0

            progress_bar.update(1)

        

    model.eval()

    for images, labels in tqdm(test_loader, disable = not accelerator.is_local_main_process):
        images, labels = images.to(accelerator.device), labels.to(accelerator.device)

        with torch.no_grad():
            pred = model(images)

        loss = loss_fn(pred, labels)
        pred = pred.argmax(axis = 1)
        acc = accuracy_fn(pred, labels)

        loss_gathered = accelerator.gather_for_metrics(loss)
        accuracy_gathered = accelerator.gather_for_metrics(acc)

        test_loss.append(torch.mean(loss_gathered).item())
        test_acc.append(torch.mean(accuracy_gathered).item())

    epoch_train_loss = np.mean(train_loss)
    epoch_test_loss = np.mean(test_loss)
    epoch_train_acc = np.mean(train_acc)
    epoch_test_acc = np.mean(test_acc)

    all_train_losses.append(epoch_train_loss)
    all_test_losses.append(epoch_test_loss)
    all_train_accs.append(epoch_train_acc)
    all_test_accs.append(epoch_test_acc)
    
    accelerator.print(f"Epoch {epoch}")
    accelerator.print(f"Training Accuracy: ", epoch_train_acc, "Training Loss:", epoch_train_loss)
    accelerator.print(f"Testing Accuracy: ", epoch_test_acc, "Testing Loss:", epoch_test_loss)


        
    accelerator.log({"learning_rate": scheduler.get_last_lr()[0],
                     "training_loss": epoch_train_loss,
                     "testing_loss": epoch_test_loss, 
                     "training_acc": epoch_train_acc, 
                     "testing_acc": epoch_test_acc}, step=epoch)
    
    scheduler.step(epoch)

    if epoch % args.save_checkpoint_interval == 0:
        path_to_checkpoint = os.path.join(path_to_experiment, f"checkpoint_{epoch}")
        accelerator.save_state(output_dir=path_to_checkpoint)

accelerator.end_training()
