import numpy as np
import torch
from torch.utils.data import Dataset

from data_utils import col, load_episode, load_table
from normalize import load_stats, normalize


def episode_arrays(e, stats):
    """Normalize one episode and join state + keypoints into observations.

    T is the number of frames in the episode (e.g. 161 for episode 0).

    Args:
        e (dict): one episode from load_episode, with "state" (T, 2),
            "keypoints" (T, 16), and "action" (T, 2) in pixels
        stats (dict): from load_stats; {column name: {"min": array, "max": array}}

    Returns:
        tuple[np.ndarray, np.ndarray]: obs = state + keypoints (T, 18) and
            actions (T, 2), both in [-1, 1]
    """
    # normalize       -> float64 numpy arrays, pixels to [-1, 1], shape unchanged:
    #                    state      (T, 2)     pusher x, y
    #                    keypoints  (T, 16)    8 corners of the T block, x, y
    #                    actions    (T, 2)     cursor x, y, the target the pusher moves toward
    state = normalize(e["state"], stats["observation.state"])
    keypoints = normalize(e["keypoints"], stats["observation.environment_state"])
    actions = normalize(e["action"], stats["action"])

    # concatenate     -> obs  (T, 18)    [pusher x, y | 8 corners x, y], joined along axis 1
    obs = np.concatenate([state, keypoints], axis=1)
    return obs, actions


def pad_episode(obs, actions, n_obs=2, n_actions=16):
    """Pad the ends of one episode so every frame can start a full window.

    The window at frame t uses obs t-1..t and actions t..t+15. At t = 0 there
    is no obs -1, so the first obs is repeated in front. Near the end there
    are fewer than 16 actions left, so the last action is repeated after.

    Args:
        obs (np.ndarray): (T, 18) from episode_arrays
        actions (np.ndarray): (T, 2) from episode_arrays
        n_obs (int): observations per window
        n_actions (int): actions per window

    Returns:
        tuple[np.ndarray, np.ndarray]: obs_padded (T + n_obs - 1, 18) and
            actions_padded (T + n_actions - 1, 2)
    """
    # pad = window length - 1, since the window at the edge has only 1 real element
    # obs[:1] and actions[-1:] slice instead of index, so the row axis stays: (1, 18) not (18,)

    # repeat          -> first  (1, 18)     obs 0, stands in for the missing obs -1
    #                    last   (15, 2)     last action 15 times: hold still after the demo ends
    first = np.repeat(obs[:1], n_obs - 1, axis=0)
    last = np.repeat(actions[-1:], n_actions - 1, axis=0)

    # concatenate     -> obs_padded      (T + 1, 18)    [obs 0 | obs 0, obs 1, ..., obs T-1]
    #                    actions_padded  (T + 15, 2)    [a 0, a 1, ..., a T-1 | a T-1 x 15]
    obs_padded = np.concatenate([first, obs], axis=0)

    actions_padded = np.concatenate([actions, last], axis=0)

    return obs_padded, actions_padded


def make_windows(obs_padded, actions_padded, T, n_obs=2, n_actions=16):
    """Cut one (observations, actions) training pair for every frame of an episode.

    Window t holds obs t-1..t and actions t..t+15. Because of the padding,
    these are just the slices [t:t+n_obs] and [t:t+n_actions].

    Args:
        obs_padded (np.ndarray): (T + n_obs - 1, 18) from pad_episode
        actions_padded (np.ndarray): (T + n_actions - 1, 2) from pad_episode
        T (int): number of real frames, len(obs) before padding
        n_obs (int): observations per window
        n_actions (int): actions per window

    Returns:
        tuple[np.ndarray, np.ndarray]: obs_windows (T, n_obs, 18) and
            action_windows (T, n_actions, 2)
    """
    obs_windows = []
    action_windows = []
    for t in range(T):
        # obs_padded is shifted by 1 (index t holds frame t-1), so the slices line up:
        # slice           -> obs_padded[t : t+2]        (2, 18)    frames t-1, t
        #                    actions_padded[t : t+16]   (16, 2)    actions t..t+15
        obs_windows.append(obs_padded[t:t + n_obs])
        action_windows.append(actions_padded[t:t + n_actions])

    # stack           -> new first axis, one window per frame:
    #                    obs_windows     (T, 2, 18)
    #                    action_windows  (T, 16, 2)
    return np.stack(obs_windows), np.stack(action_windows)


class PushTWindows(Dataset):
    """Every training window from all 206 Push-T keypoint episodes.

    Each episode is normalized, padded, and cut into one window per frame,
    then all episodes are joined: 25,650 windows in total.

    Each item is a pair (obs, actions):
        obs (torch.Tensor): (n_obs, 18), frames t-1..t
        actions (torch.Tensor): (n_actions, 2), actions t..t+15

    Args:
        n_obs (int): observations per window
        n_actions (int): actions per window
    """

    def __init__(self, n_obs=2, n_actions=16):
        table = load_table()
        stats = load_stats()
        episodes = np.unique(col(table, "episode_index"))
    
        all_obs, all_actions = [], []

        # shapes below use the defaults n_obs=2, n_actions=16; T = frames in one episode
        for ep in episodes:
            # load_episode    -> dict of numpy arrays, in pixels:
            #                    state (T, 2), keypoints (T, 16), action (T, 2), success (T,)
            # episode_arrays  -> float64 numpy arrays, normalized to [-1, 1]:
            #                    obs      (T, 18)    [pusher x, y | 8 corners x, y]
            #                    actions  (T, 2)     cursor x, y
            obs, actions = episode_arrays(load_episode(table, ep), stats)

            # pad_episode     -> obs_padded      (T + 1, 18)    first frame repeated in front
            #                    actions_padded  (T + 15, 2)    last action repeated 15 times behind
            obs_padded, actions_padded = pad_episode(obs, actions, n_obs, n_actions)

            # make_windows    -> one window per frame t:
            #                    obs_windows     (T, 2, 18)     frames t-1, t
            #                    action_windows  (T, 16, 2)     actions t..t+15
            obs_windows, action_windows = make_windows(obs_padded, actions_padded, len(obs), n_obs, n_actions)

            all_obs.append(obs_windows)
            all_actions.append(action_windows)

        # all 206 episodes stacked along the first axis: N = 25,650 windows, one per frame
        #   self.obs      torch.float32  (N, 2, 18)
        #   self.actions  torch.float32  (N, 16, 2)
        self.obs = torch.tensor(np.concatenate(all_obs), dtype=torch.float32)
        self.actions = torch.tensor(np.concatenate(all_actions), dtype=torch.float32)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, i):
        return self.obs[i], self.actions[i]


if __name__ == "__main__":
    stats = load_stats()
    e = load_episode(load_table(), 0)
    obs, actions = episode_arrays(e, stats)
    print(f"episode 0: obs {obs.shape}, actions {actions.shape}")
    print(f"obs range: {obs.min():.2f} to {obs.max():.2f}")

    obs_padded, actions_padded = pad_episode(obs, actions)
    print(f"padded: obs {obs_padded.shape}, actions {actions_padded.shape}")

    obs_windows, action_windows = make_windows(obs_padded, actions_padded, len(obs))
    print(f"windows: obs {obs_windows.shape}, actions {action_windows.shape}")

    ds = PushTWindows()
    o, a = ds[0]
    print(f"dataset: {len(ds)} windows, obs {tuple(o.shape)}, actions {tuple(a.shape)}")

