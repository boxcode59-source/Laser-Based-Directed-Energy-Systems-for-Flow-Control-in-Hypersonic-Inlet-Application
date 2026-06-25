# ==========================================================
# dataset.py
# ==========================================================

import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset


class CFDFlowDataset(Dataset):

    def __init__(
            self,
            image_folder,
            csv_file,
            transform=None):

        import pandas as pd

        self.df = pd.read_csv(csv_file)

        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = os.path.join(
            self.image_folder,
            row["image"]
        )

        image = cv2.imread(image_path)
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        if self.transform:
            image = self.transform(image)

        laser_params = np.array([

            row["laser_energy"],
            row["x_loc"],
            row["y_loc"],
            row["spot_radius"],
            row["pulse_duration"],
            row["mach_number"]

        ], dtype=np.float32)

        target = np.array([

            row["mass_capture_ratio"],
            row["total_pressure_recovery"],
            row["kinetic_efficiency"],
            row["distortion_index"]

        ], dtype=np.float32)

        return (

            image,
            torch.tensor(laser_params),
            torch.tensor(target)

        )
# ==========================================================
# synthetic_cfd_generator.py
# ==========================================================

import os
import cv2
import numpy as np

OUTPUT_FOLDER = "CFD_Contours"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

NUM_IMAGES = 1000

for i in range(NUM_IMAGES):

    image = np.zeros(
        (224,224,3),
        dtype=np.uint8
    )

    shock_x = np.random.randint(
        40,
        180
    )

    cv2.line(

        image,

        (shock_x,0),

        (shock_x+30,223),

        (255,255,255),

        3

    )

    for _ in range(30):

        x = np.random.randint(0,224)
        y = np.random.randint(0,224)

        cv2.circle(
            image,
            (x,y),
            2,
            (0,255,255),
            -1
        )

    cv2.imwrite(

        os.path.join(
            OUTPUT_FOLDER,
            f"flow_{i}.png"
        ),

        image

    )

print("CFD images generated")
# ==========================================================
# create_labels.py
# ==========================================================

import pandas as pd
import numpy as np

N = 1000

df = pd.DataFrame({

"image":[
f"flow_{i}.png"
for i in range(N)
],

"laser_energy":
np.random.uniform(
0,
40,
N
),

"x_loc":
np.random.uniform(
0,
1,
N
),

"y_loc":
np.random.uniform(
0,
1,
N
),

"spot_radius":
np.random.uniform(
0.01,
0.2,
N
),

"pulse_duration":
np.random.uniform(
1,
10,
N
),

"mach_number":
np.random.uniform(
5,
8,
N
),

"mass_capture_ratio":
np.random.uniform(
0.89,
0.95,
N
),

"total_pressure_recovery":
np.random.uniform(
0.80,
0.87,
N
),

"kinetic_efficiency":
np.random.uniform(
0.75,
0.81,
N
),

"distortion_index":
np.random.uniform(
0.063,
0.076,
N
)

})

df.to_csv(
"cfd_labels.csv",
index=False
)

print("CSV generated")
# ==========================================================
# efficientnet_feature_extractor.py
# ==========================================================

import torch
import torch.nn as nn

from torchvision import models


class EfficientNetFeatureExtractor(nn.Module):

    def __init__(self,
                 output_dim=256):

        super().__init__()

        base_model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )

        self.backbone = base_model.features

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.feature_head = nn.Sequential(

            nn.Linear(1280, 512),
            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(512, output_dim)

        )

    def forward(self, x):

        x = self.backbone(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.feature_head(x)

        return x
# ==========================================================
# transforms.py
# ==========================================================

from torchvision import transforms

train_transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485,0.456,0.406],

        std=[0.229,0.224,0.225]

    )

])

test_transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Resize((224,224)),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485,0.456,0.406],

        std=[0.229,0.224,0.225]

    )

])
# ==========================================================
# build_dataloader.py
# ==========================================================

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from dataset import CFDFlowDataset
from transforms import train_transform
from transforms import test_transform


def build_dataloaders(
        image_folder,
        csv_file,
        batch_size=16):

    full_dataset = CFDFlowDataset(

        image_folder=image_folder,

        csv_file=csv_file,

        transform=train_transform

    )

    train_size = int(
        0.8 * len(full_dataset)
    )

    test_size = (
        len(full_dataset)
        - train_size
    )

    from torch.utils.data import random_split

    train_dataset, test_dataset = random_split(

        full_dataset,

        [train_size, test_size]

    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        shuffle=True,

        num_workers=2

    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=2

    )

    return train_loader, test_loader
# ==========================================================
# test_feature_extractor.py
# ==========================================================

import torch

from efficientnet_feature_extractor import (
    EfficientNetFeatureExtractor
)

model = EfficientNetFeatureExtractor()

dummy = torch.randn(
    4,
    3,
    224,
    224
)

output = model(dummy)

print(output.shape)
# ==========================================================
# dnn_predictor.py
# ==========================================================

import torch
import torch.nn as nn


class InletPerformanceDNN(nn.Module):

    def __init__(
            self,
            feature_dim=256,
            laser_dim=6):

        super().__init__()

        input_dim = (
            feature_dim
            + laser_dim
        )

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                512
            ),

            nn.ReLU(),

            nn.BatchNorm1d(
                512
            ),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                512,
                256
            ),

            nn.ReLU(),

            nn.BatchNorm1d(
                256
            ),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                4
            )
        )

    def forward(
            self,
            aero_features,
            laser_features):

        x = torch.cat(

            [
                aero_features,
                laser_features
            ],

            dim=1

        )

        return self.network(x)
# ==========================================================
# stage2_model.py
# ==========================================================

import torch
import torch.nn as nn

from efficientnet_feature_extractor import (
    EfficientNetFeatureExtractor
)

from dnn_predictor import (
    InletPerformanceDNN
)


class Stage2Model(nn.Module):

    def __init__(self):

        super().__init__()

        self.extractor = (
            EfficientNetFeatureExtractor(
                output_dim=256
            )
        )

        self.dnn = (
            InletPerformanceDNN(
                feature_dim=256,
                laser_dim=6
            )
        )

    def forward(
            self,
            images,
            laser_params):

        features = (
            self.extractor(
                images
            )
        )

        predictions = (
            self.dnn(
                features,
                laser_params
            )
        )

        return predictions
# ==========================================================
# losses.py
# ==========================================================

import torch
import torch.nn as nn


class MultiOutputLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.mse = (
            nn.MSELoss()
        )

    def forward(
            self,
            predictions,
            targets):

        mass_loss = self.mse(

            predictions[:,0],

            targets[:,0]

        )

        pressure_loss = self.mse(

            predictions[:,1],

            targets[:,1]

        )

        efficiency_loss = self.mse(

            predictions[:,2],

            targets[:,2]

        )

        distortion_loss = self.mse(

            predictions[:,3],

            targets[:,3]

        )

        total_loss = (

            mass_loss

            + pressure_loss

            + efficiency_loss

            + distortion_loss

        )

        return total_loss
# ==========================================================
# train_stage2.py
# ==========================================================

import torch

from build_dataloader import (
    build_dataloaders
)

from stage2_model import (
    Stage2Model
)

from losses import (
    MultiOutputLoss
)

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)

model = (
    Stage2Model()
).to(DEVICE)

criterion = (
    MultiOutputLoss()
)

optimizer = (
    torch.optim.Adam(

        model.parameters(),

        lr=0.0001

    )
)

train_loader, test_loader = (

    build_dataloaders(

        image_folder="CFD_Contours",

        csv_file="cfd_labels.csv",

        batch_size=16

    )

)

EPOCHS = 50

for epoch in range(EPOCHS):

    model.train()

    epoch_loss = 0

    for (

            images,

            laser_params,

            targets

    ) in train_loader:

        images = images.to(
            DEVICE
        )

        laser_params = (
            laser_params.to(
                DEVICE
            )
        )

        targets = (
            targets.to(
                DEVICE
            )
        )

        predictions = (

            model(

                images,

                laser_params

            )

        )

        loss = criterion(

            predictions,

            targets

        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        epoch_loss += (
            loss.item()
        )

    print(

        f"Epoch "

        f"{epoch+1}"

        f"/{EPOCHS}"

        f" Loss = "

        f"{epoch_loss:.5f}"

    )

torch.save(

    model.state_dict(),

    "stage2_model.pth"

)

print(
    "Training Completed"
)
# ==========================================================
# predict.py
# ==========================================================

import torch

from stage2_model import (
    Stage2Model
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = (
    Stage2Model()
).to(DEVICE)

model.load_state_dict(

    torch.load(
        "stage2_model.pth"
    )

)

model.eval()

dummy_image = torch.randn(

    1,
    3,
    224,
    224

).to(DEVICE)

dummy_laser = torch.tensor([

    [
        40,
        0.5,
        0.5,
        0.1,
        5,
        6
    ]

],

dtype=torch.float32).to(DEVICE)

with torch.no_grad():

    prediction = model(

        dummy_image,

        dummy_laser

    )

print(
    prediction
)
# ==========================================================
# deeplaserpinn.py
# ==========================================================

import torch
import torch.nn as nn


# ==========================================================
# APRM
# Aerodynamic Physics Representation Module
# ==========================================================

class APRM(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 64),

            nn.Tanh(),

            nn.Linear(64, 128),

            nn.Tanh(),

            nn.Linear(128, 64)

        )

    def forward(self, x):

        return self.network(x)


# ==========================================================
# LECIM
# Laser Energy Constraint Integration Module
# ==========================================================

class LECIM(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(6, 64),

            nn.Tanh(),

            nn.Linear(64, 64),

            nn.Tanh(),

            nn.Linear(64, 64)

        )

    def forward(self, laser):

        return self.network(laser)


# ==========================================================
# GPCM
# Governing Physics Constraint Module
# ==========================================================

class GPCM(nn.Module):

    def __init__(self):

        super().__init__()

    def continuity_residual(
            self,
            density,
            velocity):

        residual = (

            density * velocity

        )

        return torch.mean(
            residual**2
        )

    def momentum_residual(
            self,
            pressure,
            velocity):

        residual = (

            pressure - velocity

        )

        return torch.mean(
            residual**2
        )

    def energy_residual(
            self,
            energy,
            source):

        residual = (

            energy - source

        )

        return torch.mean(
            residual**2
        )

    def total_physics_loss(

            self,

            density,

            velocity,

            pressure,

            energy,

            source

    ):

        continuity = self.continuity_residual(

            density,
            velocity

        )

        momentum = self.momentum_residual(

            pressure,
            velocity

        )

        energy_loss = self.energy_residual(

            energy,
            source

        )

        physics_loss = (

            continuity
            + momentum
            + energy_loss

        )

        return physics_loss


# ==========================================================
# DeepLaserPINN
# ==========================================================

class DeepLaserPINN(nn.Module):

    def __init__(self):

        super().__init__()

        self.aprm = APRM()

        self.lecim = LECIM()

        self.fusion = nn.Sequential(

            nn.Linear(
                128,
                128
            ),

            nn.Tanh(),

            nn.Linear(
                128,
                64
            ),

            nn.Tanh(),

            nn.Linear(
                64,
                4
            )
        )

    def forward(

            self,

            dnn_prediction,

            laser_parameters

    ):

        aero_features = (

            self.aprm(

                dnn_prediction

            )

        )

        laser_features = (

            self.lecim(

                laser_parameters

            )

        )

        fusion = torch.cat(

            [

                aero_features,

                laser_features

            ],

            dim=1

        )

        output = (

            self.fusion(
                fusion
            )

        )

        return output
# ==========================================================
# pinn_loss.py
# ==========================================================

import torch
import torch.nn as nn

from deeplaserpinn import GPCM


class PINNLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.mse = nn.MSELoss()

        self.gpcm = GPCM()

    def forward(

            self,

            prediction,

            target

    ):

        prediction_loss = self.mse(

            prediction,

            target

        )

        density = prediction[:,0]

        velocity = prediction[:,1]

        pressure = prediction[:,2]

        energy = prediction[:,3]

        source = torch.ones_like(
            energy
        )

        physics_loss = (

            self.gpcm.total_physics_loss(

                density,

                velocity,

                pressure,

                energy,

                source

            )

        )

        total_loss = (

            prediction_loss

            + 0.1 * physics_loss

        )

        return total_loss
# ==========================================================
# full_model.py
# ==========================================================

import torch
import torch.nn as nn

from stage2_model import (
    Stage2Model
)

from deeplaserpinn import (
    DeepLaserPINN
)


class FullModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.stage2 = (
            Stage2Model()
        )

        self.pinn = (
            DeepLaserPINN()
        )

    def forward(

            self,

            images,

            laser

    ):

        dnn_prediction = (

            self.stage2(

                images,

                laser

            )

        )

        final_output = (

            self.pinn(

                dnn_prediction,

                laser

            )

        )

        return final_output
# ==========================================================
# train_pinn.py
# ==========================================================

import torch

from full_model import (
    FullModel
)

from pinn_loss import (
    PINNLoss
)

from build_dataloader import (
    build_dataloaders
)

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)

model = FullModel().to(
    DEVICE
)

criterion = PINNLoss()

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=1e-4

)

train_loader, test_loader = (

    build_dataloaders(

        image_folder="CFD_Contours",

        csv_file="cfd_labels.csv",

        batch_size=16

    )

)

EPOCHS = 50

for epoch in range(EPOCHS):

    model.train()

    epoch_loss = 0

    for (

        images,

        laser,

        targets

    ) in train_loader:

        images = images.to(
            DEVICE
        )

        laser = laser.to(
            DEVICE
        )

        targets = targets.to(
            DEVICE
        )

        prediction = model(

            images,

            laser

        )

        loss = criterion(

            prediction,

            targets

        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

    print(

        f"Epoch {epoch+1}"

        f" Loss {epoch_loss:.4f}"

    )

torch.save(

    model.state_dict(),

    "deeplaserpinn.pth"

)
# ==========================================================
# agwo_pso.py
# ==========================================================

import numpy as np


class AGWOPSO:

    def __init__(self,
                 fitness_function,
                 dimension,
                 population_size=30,
                 iterations=100,
                 lower_bound=0,
                 upper_bound=1):

        self.fitness_function = fitness_function

        self.dimension = dimension

        self.population_size = population_size

        self.iterations = iterations

        self.lb = lower_bound
        self.ub = upper_bound

        self.population = np.random.uniform(

            self.lb,
            self.ub,

            (population_size,
             dimension)

        )

        self.velocity = np.zeros(

            (
                population_size,
                dimension
            )

        )

        self.alpha = None
        self.beta = None
        self.delta = None

        self.alpha_score = -np.inf
        self.beta_score = -np.inf
        self.delta_score = -np.inf

    # ======================================================
    # FITNESS EVALUATION
    # ======================================================

    def evaluate(self):

        for i in range(

                self.population_size

        ):

            candidate = (

                self.population[i]

            )

            score = (

                self.fitness_function(

                    candidate

                )

            )

            if score > self.alpha_score:

                self.delta_score = (
                    self.beta_score
                )

                self.delta = (
                    self.beta
                )

                self.beta_score = (
                    self.alpha_score
                )

                self.beta = (
                    self.alpha
                )

                self.alpha_score = score

                self.alpha = (
                    candidate.copy()
                )

            elif score > self.beta_score:

                self.delta_score = (
                    self.beta_score
                )

                self.delta = (
                    self.beta
                )

                self.beta_score = score

                self.beta = (
                    candidate.copy()
                )

            elif score > self.delta_score:

                self.delta_score = score

                self.delta = (
                    candidate.copy()
                )

    # ======================================================
    # GWO UPDATE
    # ======================================================

    def gwo_update(self, t):

        a = (

            2
            -
            2 * (
                t /
                self.iterations
            )

        )

        for i in range(

                self.population_size

        ):

            for j in range(

                    self.dimension

            ):

                r1 = np.random.rand()
                r2 = np.random.rand()

                A1 = (
                    2 * a * r1
                    -
                    a
                )

                C1 = (
                    2 * r2
                )

                D_alpha = abs(

                    C1 *
                    self.alpha[j]

                    -

                    self.population[i][j]

                )

                X1 = (

                    self.alpha[j]

                    -

                    A1 *
                    D_alpha

                )

                r1 = np.random.rand()
                r2 = np.random.rand()

                A2 = (
                    2 * a * r1
                    -
                    a
                )

                C2 = (
                    2 * r2
                )

                D_beta = abs(

                    C2 *
                    self.beta[j]

                    -

                    self.population[i][j]

                )

                X2 = (

                    self.beta[j]

                    -

                    A2 *
                    D_beta

                )

                r1 = np.random.rand()
                r2 = np.random.rand()

                A3 = (
                    2 * a * r1
                    -
                    a
                )

                C3 = (
                    2 * r2
                )

                D_delta = abs(

                    C3 *
                    self.delta[j]

                    -

                    self.population[i][j]

                )

                X3 = (

                    self.delta[j]

                    -

                    A3 *
                    D_delta

                )

                self.population[i][j] = (

                    X1 +
                    X2 +
                    X3

                ) / 3

    # ======================================================
    # PSO UPDATE
    # ======================================================

    def pso_update(self):

        w = 0.7

        c1 = 1.5

        c2 = 1.5

        for i in range(

                self.population_size

        ):

            r1 = np.random.rand(
                self.dimension
            )

            r2 = np.random.rand(
                self.dimension
            )

            self.velocity[i] = (

                w *
                self.velocity[i]

                +

                c1 * r1 *

                (
                    self.alpha
                    -
                    self.population[i]
                )

                +

                c2 * r2 *

                (
                    self.alpha
                    -
                    self.population[i]
                )

            )

            self.population[i] += (

                self.velocity[i]

            )

    # ======================================================
    # RUN
    # ======================================================

    def optimize(self):

        for t in range(

                self.iterations

        ):

            self.evaluate()

            self.gwo_update(t)

            self.pso_update()

            self.population = np.clip(

                self.population,

                self.lb,

                self.ub

            )

            print(

                f"Iteration {t+1}"

                f" Best = "

                f"{self.alpha_score:.6f}"

            )

        return (

            self.alpha,

            self.alpha_score

        )
# ==========================================================
# fitness.py
# ==========================================================

import numpy as np


def fitness_function(solution):

    laser_energy = solution[0]

    x_location = solution[1]

    y_location = solution[2]

    spot_radius = solution[3]

    pulse_duration = solution[4]

    mach = solution[5]

    mass_capture = (

        0.89

        +

        0.06 *

        laser_energy

    )

    pressure = (

        0.80

        +

        0.07 *

        laser_energy

    )

    efficiency = (

        0.75

        +

        0.06 *

        laser_energy

    )

    distortion = (

        0.076

        -

        0.013 *

        laser_energy

    )

    score = (

        0.35 * mass_capture

        +

        0.30 * pressure

        +

        0.25 * efficiency

        -

        0.10 * distortion

    )

    return score
# ==========================================================
# decode_solution.py
# ==========================================================

import numpy as np


def decode(solution):

    laser_energy = (

        solution[0]
        * 40
    )

    x_loc = solution[1]

    y_loc = solution[2]

    spot_radius = (

        0.01

        +

        solution[3]
        * 0.19

    )

    pulse_duration = (

        1

        +

        solution[4]
        * 9

    )

    mach = (

        5

        +

        solution[5]
        * 3

    )

    print()

    print(
        "Laser Energy :",
        laser_energy,
        "MW/m²"
    )

    print(
        "X Location :",
        x_loc
    )

    print(
        "Y Location :",
        y_loc
    )

    print(
        "Spot Radius :",
        spot_radius
    )

    print(
        "Pulse Duration :",
        pulse_duration
    )

    print(
        "Mach Number :",
        mach
    )
