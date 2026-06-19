# @Author: Thomas Firmin <tfirmin>
# @Date:   2022-10-03T10:18:51+02:00
# @Email:  thomas.firmin@univ-lille.fr
# @Project: Zellij
# @Last modified by:   tfirmin
# @Last modified time: 2023-05-16T19:08:43+02:00
# @License: CeCILL-C (http://www.cecill.info/index.fr.html)
# @Copyright: Copyright (C) 2022 Thomas Firmin


from lave.optim_conv import ConvMNIST
from lave.objective import Objective
from lave.early_stoping import NonSpikingPercentageStopping
from load_dataset import DataGetter
from search_spaces import old_get_mnist_lava_cnt

from zellij.core import (
    Loss,
    Experiment,
    Maximizer,
    UnitSearchspace,
    Time,
)

from zellij.strategies.continuous import SCBO
from zellij.strategies.tools.turbo_state import AsyncCTurboState

import torch
import os

from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=int, default=3)
parser.add_argument("--beta", type=float, default=0.05)
parser.add_argument("--data", type=int, default=None)
parser.add_argument("--time", type=int, default=3600)
parser.add_argument("--dataset", type=str, default="MNIST")
parser.add_argument("--mpi", type=str, default=False)
parser.add_argument("--gpu", dest="gpu", action="store_true")
parser.add_argument("--record_time", dest="record_time", action="store_true")
parser.add_argument("--gpu_per_node", type=int, default=1)

parser.set_defaults(gpu=True, record_time=True)

args = parser.parse_args()
alpha = args.alpha
beta = args.beta
data_size = args.data
dataset_name = args.dataset
time = args.time
mpi = args.mpi
gpu = args.gpu
record_time = args.record_time
save_file = f"scbo_mnist_{alpha}_{beta}"
gpu_per_node = args.gpu_per_node

datagetter = DataGetter(dataset_name, frames=25, datasize=data_size)

model = Objective(
    network=ConvMNIST,
    datagetter=datagetter,
    alpha_test=alpha,
    beta_test=beta,
    gpu=gpu,
    early_stopping=NonSpikingPercentageStopping("outpt", alpha, beta, old=True),
    weight_norm=True,
    max_epochs=20,
    optimizer="ADAM",
)

loss = Loss(
    objective=[Maximizer("test")],
    constraint=["constraint_0"],
    record_time=record_time,
    mpi=mpi,
    kwargs_mode=True,
    threshold=1,
)(model)

# Decision variables
values = old_get_mnist_lava_cnt()
sp = UnitSearchspace(values)

batch_size = 30
tstate = AsyncCTurboState(sp.size, batch_size, torch.ones(1) * torch.inf)

# Jean Zay
# if gpu:
#     loss.model.device = f"cuda"  # 2 GPUs per node
# path = f"/gpfswork/rech/vmz/ujq94yi/torch_extension_mnist_{loss.rank}"
#########

# Grid5000
if gpu:
    loss.model.device = f"cuda:{loss.rank%gpu_per_node}"  # 2 GPUs per node
path = f"/home/thfirmin/ext_mnist/torch_extension_mnist_{loss.rank}"
#########
if not os.path.exists(path):
    os.makedirs(path)

os.environ["TORCH_EXTENSIONS_DIR"] = path

stop = Time(time)

covar_module = ScaleKernel(
    MaternKernel(
        nu=2.5, ard_num_dims=sp.size, lengthscale_constraint=Interval(0.005, 4.0)
    )
)
noise_constraint = Interval(1e-8, 1e-3)

if loss.rank != 0:
    bo = SCBO(
        sp,
        tstate,
        batch_size=batch_size,
        initial_size=250,
        gpu=False,
        covar_module=covar_module,
        noise_constraint=noise_constraint,
        cholesky_size=200,
        beam=10000,
    )
else:
    bo = SCBO(
        sp,
        tstate,
        batch_size=batch_size,
        initial_size=250,
        # gpu="cuda",  # JeanZay
        gpu="cuda:0",  # Grid5000
        covar_module=covar_module,
        noise_constraint=noise_constraint,
        cholesky_size=200,
        beam=10000,
    )


exp = Experiment(bo, loss, stop, save=save_file)
exp.run()
