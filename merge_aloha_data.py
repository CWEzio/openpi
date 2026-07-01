from pathlib import Path
import shutil
import re


BASE_DIR = Path("/media/data2/chenwang/aloha_data")

SRC_A = BASE_DIR / "push_socks"
SRC_B = BASE_DIR / "push_sock_moving_goal"
DST = BASE_DIR / "merge_push_sock"

N_EXPECTED_A = 60
N_EXPECTED_B = 60


def episode_index(path: Path) -> int:
    """Extract episode index from filenames like episode_42.hdf5."""
    match = re.fullmatch(r"episode_(\d+)\.hdf5", path.name)
    if match is None:
        raise ValueError(f"Unexpected episode filename: {path.name}")
    return int(match.group(1))


def get_episodes(src_dir: Path) -> list[Path]:
    if not src_dir.exists():
        raise FileNotFoundError(f"Source folder does not exist: {src_dir}")

    episodes = sorted(src_dir.glob("episode_*.hdf5"), key=episode_index)
    return episodes


def check_contiguous(episodes: list[Path], expected_count: int, src_dir: Path) -> None:
    indices = [episode_index(p) for p in episodes]
    expected = list(range(expected_count))

    if indices != expected:
        raise ValueError(
            f"{src_dir} does not contain exactly episodes 0..{expected_count - 1}.\n"
            f"Found indices: {indices}"
        )


def copy_episodes(src_episodes: list[Path], dst_dir: Path, offset: int) -> None:
    for src_path in src_episodes:
        old_idx = episode_index(src_path)
        new_idx = old_idx + offset
        dst_path = dst_dir / f"episode_{new_idx}.hdf5"

        print(f"Copying {src_path} -> {dst_path}")
        shutil.copy2(src_path, dst_path)


def main() -> None:
    episodes_a = get_episodes(SRC_A)
    episodes_b = get_episodes(SRC_B)

    check_contiguous(episodes_a, N_EXPECTED_A, SRC_A)
    check_contiguous(episodes_b, N_EXPECTED_B, SRC_B)

    if DST.exists():
        existing = list(DST.glob("episode_*.hdf5"))
        if existing:
            raise FileExistsError(
                f"Destination already contains episode files: {DST}\n"
                f"Remove it first or choose a different destination."
            )
    else:
        DST.mkdir(parents=True)

    copy_episodes(episodes_a, DST, offset=0)
    copy_episodes(episodes_b, DST, offset=N_EXPECTED_A)

    final_episodes = get_episodes(DST)
    expected_total = N_EXPECTED_A + N_EXPECTED_B
    check_contiguous(final_episodes, expected_total, DST)

    print()
    print(f"Done. Created merged ALOHA dataset:")
    print(f"  {DST}")
    print(f"Total episodes: {len(final_episodes)}")


if __name__ == "__main__":
    main()