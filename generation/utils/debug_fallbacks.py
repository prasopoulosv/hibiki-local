import os
import shutil


def resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_root, path)


def copy_fallback(source_path: str, destination_path: str) -> str:
    source_path = resolve_path(source_path)

    if not os.path.isfile(source_path):
        raise FileNotFoundError(
            f"Debug fallback file does not exist: {source_path}"
        )

    os.makedirs(os.path.dirname(destination_path), exist_ok=True)
    shutil.copy2(source_path, destination_path)

    print(f"[DEBUG] Copied fallback {source_path} -> {destination_path}")
    return destination_path
