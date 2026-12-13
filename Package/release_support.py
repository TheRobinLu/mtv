import importlib.metadata
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath


def collect_licenses(destination):
    destination = Path(destination)
    for distribution in importlib.metadata.distributions():
        for item in distribution.files or ():
            parts = PurePosixPath(str(item).replace("\\", "/")).parts
            metadata_index = next((i for i, part in enumerate(parts) if part.endswith(".dist-info")), None)
            if metadata_index is None or not parts[-1].upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE")):
                continue
            source = item.locate()
            if source.is_file():
                target = destination / distribution.metadata["Name"] / Path(*parts[metadata_index + 1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)


def make_zip(directory, archive):
    root = Path(directory)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=4, allowZip64=True) as output:
        for path in root.rglob("*"):
            if path.is_file():
                output.write(path, path.relative_to(root.parent))
    with zipfile.ZipFile(archive) as output:
        invalid = output.testzip()
        if invalid:
            raise ValueError(f"Corrupt ZIP entry: {invalid}")


if __name__ == "__main__":
    operation = sys.argv[1]
    if operation == "model":
        shutil.copytree(sys.argv[2], sys.argv[3])
    elif operation == "licenses":
        collect_licenses(sys.argv[2])
    elif operation == "zip":
        make_zip(sys.argv[2], sys.argv[3])
    else:
        raise ValueError(f"Unknown operation: {operation}")
