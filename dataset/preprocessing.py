import numpy as np
import torch
import pickle
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch.utils.data._utils.collate import default_collate

# import mapping as cxtmap
import dataset.mapping as cxtmap
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

SCALE = 1
RANGE = 5 * SCALE
USE_INPUT = True


def make_continuous_copy(alpha):
    alpha = (alpha + np.pi) % (2.0 * np.pi) - np.pi
    continuous_x = np.zeros_like(alpha)
    continuous_x[0] = alpha[0]
    for i in range(1, len(alpha)):
        if (
            not (np.sign(alpha[i]) == np.sign(alpha[i - 1]))
            and np.abs(alpha[i]) > np.pi / 2
        ):
            continuous_x[i] = (
                continuous_x[i - 1]
                + (alpha[i] - alpha[i - 1])
                - np.sign((alpha[i] - alpha[i - 1])) * 2 * np.pi
            )
        else:
            continuous_x[i] = continuous_x[i - 1] + (alpha[i] - alpha[i - 1])
    return continuous_x


def derivative_of(x, dt=1, radian=False):
    if radian:
        x = make_continuous_copy(x)
    not_nan_mask = ~np.isnan(x)
    masked_x = x[not_nan_mask]
    if masked_x.shape[-1] < 2:
        return np.zeros_like(x)
    dx = np.full_like(x, np.nan)
    dx[not_nan_mask] = np.ediff1d(masked_x, to_begin=(masked_x[1] - masked_x[0])) / dt
    return dx


def derivatives_of(x, dt=1, radian=False):
    timestep, dim = x.shape
    dxs = np.stack([derivative_of(x[:, d], dt, radian) for d in range(dim)], axis=-1)
    return dxs


def transform(cur_sequence, trans_idx, scale=SCALE):
    if trans_idx == 1:
        idx = np.random.randint(0, 3)
        cur_sequence[:, idx] *= 0.1
    if trans_idx == 2:
        cur_sequence[:, 1] = cur_sequence[:, 1][::-1]
        if np.random.rand() > 0.5:
            trans_idx = 4
    if trans_idx == 3:
        cur_sequence[:, 1] *= -1
        if np.random.rand() > 0.5:
            trans_idx = 4
    if trans_idx == 4:
        x_seq = cur_sequence[:, 0]
        x_seq = (
            ((x_seq - x_seq.min()) / (x_seq.max() - x_seq.min()))
            * np.random.uniform(0.1, 0.7)
            + np.random.uniform(0.1, 0.3)
        ) * scale
        cur_sequence[:, 0] = x_seq
        if np.random.rand() > 0.5:
            trans_idx = 6
    if trans_idx == 5:
        y_seq = cur_sequence[:, 1]
        y_seq = (y_seq / np.abs(y_seq).max()) * np.random.uniform(0.0, 0.4) * scale
        cur_sequence[:, 1] = y_seq
        if np.random.rand() > 0.5:
            trans_idx = 6
    if trans_idx == 6:
        z_seq = cur_sequence[:, 2]
        z_seq = (
            ((z_seq - z_seq.min()) / (z_seq.max() - z_seq.min()))
            * np.random.uniform(0.3, 0.7)
            + np.random.uniform(-0.2, 0.04)
        ) * scale
        cur_sequence[:, 2] = z_seq
    if np.random.rand() > 0.5:
        cur_sequence += (
            np.random.rand(cur_sequence.shape[0], cur_sequence.shape[1]) - 0.5
        ) * 0.2
    return cur_sequence


def trim_points(points, min_x, max_x, min_y, max_y):
    mask = (
        (points[:, 0] >= min_x)
        & (points[:, 0] <= max_x)
        & (points[:, 1] >= min_y)
        & (points[:, 1] <= max_y)
    )
    return points[mask]


def process_sequence(args):
    (
        sequence,
        uinput,
        walls,
        goals,
        obstacles,
        stride,
        dt,
        min_length,
        tr_num,
        grid_size,
        _,
        aug,
    ) = args
    Data = []
    # Context = []

    cur_sequence = sequence * SCALE
    cur_uinput = uinput * SCALE
    cur_walls = torch.tensor(walls, dtype=torch.float32) * SCALE
    cur_goals = torch.tensor(goals, dtype=torch.float32) * SCALE
    cur_obstacles = torch.tensor(obstacles, dtype=torch.float32) * SCALE

    idx_list = np.array(range(0, cur_sequence.shape[0], stride))
    term_ori = cur_sequence[idx_list, :3]
    term_input = cur_uinput[idx_list]
    if term_ori.shape[0] < min_length:
        term_ori = cur_sequence
        term_input = cur_uinput

    t_ori = torch.tensor(term_ori, dtype=torch.float32)

    # term_context = cxtmap.project(
    #     cur_walls,
    #     cur_goals,
    #     cur_obstacles,
    #     t_ori,
    #     size=grid_size,
    # )

    for tr in range(0, tr_num):
        term = transform(term_ori, tr)
        vel_term = derivatives_of(term, dt=dt)
        acc_term = derivatives_of(vel_term, dt=dt)

        if USE_INPUT:
            term = np.concatenate((term, vel_term, acc_term, term_input), axis=-1)
        else:
            term = np.concatenate((term, vel_term, acc_term), axis=-1)
        if term.shape[0] < min_length:
            continue
        Data.append(term)
        # Context.append(term_context)

    return Data, (cur_walls, cur_goals, cur_obstacles)


def load_data_cartesian2(
    path, target_frequency, min_length, grid_size, test_size=0.3, aug=False
):
    Data, Context = [], []

    with open(path, "rb") as f:
        data = pickle.load(f)
    ee_log = data["trajectories"][:]
    uinput = data["uinput"][:]
    walls = data["walls"][:]
    goals = data["goals"][:]
    obstacles = data["obstacles"][:]
    frequency = 10
    # frequency = data["frequency"]
    dt = 1.0 / target_frequency
    stride = int(frequency // target_frequency)

    tr_num = 1 if not aug else 7

    num_workers = 1
    # num_workers = cpu_count() // 2

    args = [
        (
            np.array(ee_log[l])[:, :2],
            uinput[l][:, :2],
            np.array(walls[l])[:, :2],
            np.array([[g[0], g[1]] for g in goals[l]]),
            np.array(obstacles[l])[:, :2] if obstacles[l] else np.array([(-999, -999)]), # Dummy value if no obstacles
            stride,
            dt,
            min_length,
            tr_num,
            grid_size,
            SCALE,
            aug,
        )
        for l in range(len(ee_log))
    ]

    # with Pool(num_workers) as pool:
    #     results = pool.map(process_sequence, args)

    results = [process_sequence(arg) for arg in tqdm(args, desc="Processing sequences")]

    for result in results:
        Data.extend(result[0])  # Add all valid Data sequences
        if result[0]:  # Only add Context if there are valid Data entries
            Context.extend([result[1]] * len(result[0]))

    trainData, testData, trainContext, testContext = train_test_split(
        Data, Context, test_size=test_size, random_state=42
    )

    return trainData, testData, target_frequency, trainContext, testContext


def process2(args):
    sequence, uinput, walls, goals, obstacles, stride, dt, min_length, grid_size = args
    Data = []
    Context = []

    cur_sequence = sequence * SCALE
    cur_uinput = uinput * SCALE
    cur_walls = torch.tensor(walls, dtype=torch.float32) * SCALE
    cur_goals = torch.tensor(goals, dtype=torch.float32) * SCALE
    cur_obstacles = torch.tensor(obstacles, dtype=torch.float32) * SCALE

    idx_list = np.array(range(0, cur_sequence.shape[0], stride))
    term_ori = cur_sequence[idx_list, :3]
    t_ori = torch.tensor(term_ori, dtype=torch.float32)
    term_input = cur_uinput[idx_list]
    if term_ori.shape[0] < min_length:
        term_ori = cur_sequence
        term_input = cur_uinput

    term_context = cxtmap.project(
        cur_walls,
        cur_goals,
        cur_obstacles,
        t_ori,
        size=grid_size,
    )

    vel_term = derivatives_of(term_ori, dt=dt)
    acc_term = derivatives_of(vel_term, dt=dt)
    if USE_INPUT:
        term = np.concatenate((term_ori, vel_term, acc_term, term_input), axis=-1)
    else:
        term = np.concatenate((term_ori, vel_term, acc_term), axis=-1)

    if term.shape[0] >= min_length:
        Data.append(term)
        Context.append(term_context)

    return Data, Context, walls, goals, obstacles


def load_data_cartesian(path, target_frequency, min_length, grid_size, test_size=0.99):
    Data = []
    Context = []
    Walls = []
    Goals = []
    Obstacles = []

    with open(path, "rb") as f:
        data = pickle.load(f)
    ee_log = data["trajectories"][:]
    uinput = data["uinput"][:]
    walls = data["walls"][:]
    goals = data["goals"][:]
    obstacles = data["obstacles"][:]
    frequency = data["frequency"]
    dt = 1.0 / target_frequency
    stride = int(frequency // target_frequency)

    # Split the data into training and testing sets
    train_set, test_set = train_test_split(
        list(zip(ee_log, uinput, walls, goals, obstacles)),
        test_size=test_size,
        random_state=42,
    )

    # Unzip the test set
    ee_log_test, uinput_test, walls_test, goals_test, obstacles_test = zip(*test_set)

    # Create arguments for parallel processing of test data
    test_args = [
        (
            ee_log_test[l][:, :2],
            uinput_test[l][:, :2],
            np.array(walls_test[l])[:, :2],
            np.array(goals_test[l])[:, :2],
            np.array(obstacles_test[l])[:, :2],
            stride,
            dt,
            min_length,
            grid_size,
        )
        for l in range(len(ee_log_test))
    ]

    # Process test data in parallel
    # with Pool(num_workers) as pool:
    #     results = pool.map(process2, test_args)
    results = [process2(arg) for arg in test_args]

    for result in results:
        Data.extend(result[0])
        Context.extend(result[1])
        Walls.append(result[2])
        Goals.append(result[3])
        Obstacles.append(result[4])

    # Training data is not processed further in this function
    trainData = [x[0] for x in train_set]
    trainContext = [x[1:] for x in train_set]

    return trainData, Data, target_frequency, Context, Walls, Goals, Obstacles


class TrajDataset(Dataset):
    def __init__(
        self,
        Data,
        max_history_length,
        min_future_timesteps,
        contData,
        eval=False,
        grid_size=16,
        resolution=0.125,
    ):
        self.data = Data
        self.context = contData
        self.max_ht = max_history_length
        self.min_ft = min_future_timesteps
        self.eval = eval
        self.grid_size = grid_size
        self.resolution = resolution

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        seq = self.data[index]

        if self.eval:
            t = torch.tensor(8, dtype=torch.int64)
        else:
            t = torch.tensor(
                np.random.choice(np.arange(3, len(seq) - self.min_ft), replace=False),
                dtype=torch.int64,
            )

        timestep_range_x = torch.tensor([t - self.max_ht, t], dtype=torch.int64)
        timestep_range_y = torch.tensor([t, t + self.min_ft], dtype=torch.int64)
        first_history_index = (self.max_ht - t).clip(0)
        length = timestep_range_x[1] - timestep_range_x[0]

        data_array = seq[max(timestep_range_x[0], 0) : timestep_range_x[1]]
        x = torch.full((length, data_array.shape[1]), float("nan"), dtype=torch.float32)
        x[first_history_index:length] = torch.tensor(
            data_array.copy(), dtype=torch.float32
        )

        y = torch.tensor(
            seq[max(timestep_range_y[0], 0) : timestep_range_y[1]], dtype=torch.float32
        )

        cxt = self.context[index]
        walls = cxt[0]
        goals = cxt[1]
        obstacles = cxt[2]
        cxt_map = cxtmap.project(
            walls,
            goals,
            obstacles,
            torch.reshape(x[-1, 0:2], (1, -1)),
            size=int(self.grid_size / self.resolution),
            scale=self.resolution,
        )

        if USE_INPUT:
            std = torch.tensor([3, 3, 2, 2, 1, 1, 2, 2], dtype=torch.float32)
        else:
            std = torch.tensor([3, 3, 2, 2, 1, 1], dtype=torch.float32)

        rel_state = torch.zeros_like(x[0])
        rel_state[0:3] = x[-1, 0:3]

        x_st = torch.where(
            torch.isnan(x),
            torch.tensor(float("nan"), dtype=torch.float32),
            (x - rel_state) / std,
        )
        y_st = torch.where(
            torch.isnan(y), torch.tensor(float("nan"), dtype=torch.float32), y / std
        )

        return (first_history_index, x, y, x_st, y_st, cxt_map)


if __name__ == "__main__":
    trainData, testData, target_frequency, trainContext, testContext = (
        load_data_cartesian2(
            "./data_maze_unconstrained_uinput.json", 10, 20, 20, aug=True
        )
    )
    traindataset = TrajDataset(
        trainData,
        max_history_length=8,
        min_future_timesteps=12,
        contData=trainContext,
        eval=False,
    )
    train_dataloader = DataLoader(
        traindataset,
        collate_fn=default_collate,
        pin_memory=True,
        batch_size=12,
        shuffle=True,
        num_workers=0,
    )
    for data in train_dataloader:
        print(data)
