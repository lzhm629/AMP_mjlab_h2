"""Convert AMP npz motion files back to csv_to_npz.py input CSV format."""

from pathlib import Path
import sys
from typing import Literal

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

import mjlab
import numpy as np
import tyro
from mjlab.entity.entity import Entity


CSV_JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)


def _default_joint_names(robot: Literal["g1", "h2"]) -> tuple[str, ...]:
  if robot == "g1":
    from src.assets.robots.unitree_g1.g1_constants import get_g1_robot_cfg

    return tuple(Entity(get_g1_robot_cfg()).joint_names)
  if robot == "h2":
    from src.assets.robots.unitree_h2.h2_constants import get_h2_robot_cfg

    return tuple(Entity(get_h2_robot_cfg()).joint_names)
  raise ValueError(f"Unsupported robot: {robot}")


def _read_joint_names(data: np.lib.npyio.NpzFile, source_robot: Literal["g1", "h2"]):
  if "joint_names" in data:
    return tuple(str(name) for name in data["joint_names"].tolist())
  return _default_joint_names(source_robot)


def convert_file(
  input_file: Path,
  output_file: Path,
  source_robot: Literal["g1", "h2"],
) -> None:
  data = np.load(input_file)
  joint_names = _read_joint_names(data, source_robot)
  missing = [name for name in CSV_JOINT_NAMES if name not in joint_names]
  if missing:
    raise ValueError(f"{input_file} is missing joints required by CSV format: {missing}")

  joint_indexes = [joint_names.index(name) for name in CSV_JOINT_NAMES]
  root_pos = data["body_pos_w"][:, 0, :]
  root_quat_xyzw = data["body_quat_w"][:, 0, :][:, [1, 2, 3, 0]]
  joint_pos = data["joint_pos"][:, joint_indexes]
  csv = np.concatenate([root_pos, root_quat_xyzw, joint_pos], axis=1)

  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savetxt(output_file, csv, delimiter=",")
  print(f"Saved {output_file}")


def main(
  input_file: str | None = None,
  input_dir: str | None = None,
  output_file: str | None = None,
  output_dir: str = "./motion_data_csv/from_npz",
  source_robot: Literal["g1", "h2"] = "g1",
) -> None:
  """Convert one npz file or a directory of npz files to CSV.

  Args:
    input_file: Path to a single npz file.
    input_dir: Directory containing npz files.
    output_file: Output CSV file path when converting one file.
    output_dir: Output directory when converting a directory.
    source_robot: Robot model used to generate the source npz.
  """
  if input_file is None and input_dir is None:
    raise ValueError("Either --input-file or --input-dir must be specified.")

  if input_file is not None:
    src = Path(input_file)
    dst = Path(output_file) if output_file is not None else Path(output_dir) / src.with_suffix(".csv").name
    convert_file(src, dst, source_robot)
    return

  src_dir = Path(input_dir or "")
  npz_files = sorted(src_dir.glob("*.npz"))
  if not npz_files:
    raise FileNotFoundError(f"No npz files found in {src_dir}")
  for src in npz_files:
    convert_file(src, Path(output_dir) / src.with_suffix(".csv").name, source_robot)


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
