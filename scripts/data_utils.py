import glob

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = "data/pusht_keypoints"


def load_table(root=ROOT):
    """Read every parquet file into one Arrow table, in frame order.

    Args:
        root (str): dataset folder, with the parquet files under data/chunk-*/

    Returns:
        pa.Table: 25,650 rows, one per frame, all 206 episodes back to back
    """
    # glob            -> list of parquet paths, sorted by name (1 file for Push-T)
    paths = sorted(glob.glob(f"{root}/data/chunk-*/*.parquet"))

    # read_table      -> one pa.Table per file
    # concat_tables   -> one pa.Table with the rows of every file
    # sort_by         -> rows in "index" order, the global frame number 0..25,649
    return pa.concat_tables([pq.read_table(p) for p in paths]).sort_by("index")


def col(table, name):
    """Read one column of the table as a numpy array.

    N is the number of rows in the table (25,650 frames for the full dataset).

    Args:
        table (pa.Table): from load_table
        name (str): column name, e.g. "episode_index" or "observation.state"

    Returns:
        np.ndarray: (N,) for one value per row, like "episode_index",
            or (N, d) for a list per row, like "observation.state" (N, 2)
    """
    # combine_chunks  -> pa.Array, the column in one piece (Arrow can split a column into chunks)
    c = table.column(name).combine_chunks()
    t = c.type

    # list per row, e.g. "observation.state" [[x, y], [x, y], ...]:
    #   flatten       -> pa.Array    (N*d,)    [x, y, x, y, ...]
    #   to_numpy      -> np.ndarray  (N*d,)    float32 for the state, keypoint and action columns
    #   reshape       -> np.ndarray  (N, d)    back to one row per frame
    if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
        return c.flatten().to_numpy(zero_copy_only=False).reshape(len(c), -1)

    # one value per row, e.g. "episode_index" int64, "next.success" bool:
    #   to_numpy      -> np.ndarray  (N,)
    return c.to_numpy(zero_copy_only=False)


def load_episode(table, episode):
    """Return all frames of one episode, in time order, as a dict of numpy arrays.

    T is the number of frames in the episode (e.g. 161 for episode 0).

    Args:
        table (pa.Table): from load_table
        episode (int): episode index, 0 to 205

    Returns:
        dict: in pixels, not normalized
            "state" (T, 2): pusher (x, y), from observation.state
            "keypoints" (T, 16): 8 (x, y) corners of the T block,
                from observation.environment_state
            "action" (T, 2): cursor (x, y), the target the pusher moves toward
            "success" (T,) bool: True once the block covers the goal (95%+)
    """
    # mask            -> np.ndarray bool  (N,)    True on this episode's rows
    mask = col(table, "episode_index") == episode
    if not mask.any():
        raise ValueError(f"no episode {episode}")

    # col(...)[mask]  -> only this episode's rows, (N, d) -> (T, d), still in time order
    #                    since load_table sorted by "index"
    # astype          -> float32 in the parquet file, float64 here
    return {
        "state": col(table, "observation.state")[mask].astype(np.float64),                  # (T, 2)
        "keypoints": col(table, "observation.environment_state")[mask].astype(np.float64),  # (T, 16)
        "action": col(table, "action")[mask].astype(np.float64),                            # (T, 2)
        "success": col(table, "next.success")[mask],                                        # (T,)
    }
