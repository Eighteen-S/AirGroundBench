from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def portable_image_path(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(PACKAGE_ROOT):
        return resolved.relative_to(PACKAGE_ROOT).as_posix()
    return resolved.as_posix()


def frame_image_paths(episode_path: Path, frame_id: int, data_root: Path) -> dict[str, str]:
    images = {}
    for view in ("uav", "ugv"):
        folder = episode_path / view
        release_images = [
            folder / f"{frame_id:06d}{suffix}"
            for suffix in (".png", ".jpg", ".jpeg")
            if (folder / f"{frame_id:06d}{suffix}").is_file()
        ]
        if len(release_images) > 1:
            raise ValueError(f"Multiple {view} images for frame {frame_id} in {folder}")
        image = release_images[0] if release_images else folder / "rgb" / f"{frame_id:03d}.png"
        if not image.is_file():
            raise FileNotFoundError(f"Missing {view} image for frame {frame_id}: {image}")
        images[view] = image.resolve().relative_to(data_root.resolve().parent).as_posix()
    return images
