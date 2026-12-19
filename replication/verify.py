"""Check the submitted files and all five study packages without running their code."""
from hashlib import sha256
from pathlib import Path
import json
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAGUNA_V05 = "640c1f9a6038ca2938adb64849cedac724ab9380112a4d1343372d88bf2af1a4"


def study():
    return json.loads((HERE / "data/study.json").read_text(encoding="utf-8"))


def package(config):
    """Check both the ZIP digest and the bytes of its unpacked files."""
    name = config["archive"]
    paths = list((ROOT / "versions").glob("*/" + name))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one copy of {name}")
    archive = paths[0]
    if sha256(archive.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}")
    with zipfile.ZipFile(archive) as z:
        names = [entry.filename for entry in z.infolist() if not entry.is_dir()]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate entries in {name}")
        for folder in [archive.parent, ROOT] if config["sha256"] == LAGUNA_V05 else [archive.parent]:
            files = {"submission.yaml"} | {
                p.relative_to(folder).as_posix()
                for sub in ("custom_agent", "inference")
                for p in (folder / sub).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            }
            if files != set(names):
                raise ValueError(f"Unexpected files under {folder} for {name}")
            for item in names:
                if (folder / item).read_bytes() != z.read(item):
                    raise ValueError(f"File mismatch in {folder}: {item}")
    return archive, len(names)


def main():
    data = study()
    configs = data["configurations"]
    if configs["L5"]["sha256"] != LAGUNA_V05 or configs["L5C"]["sha256"] != LAGUNA_V05:
        raise ValueError("Both Laguna v05 conditions must use the submitted package")
    seen = set()
    for key, cfg in configs.items():
        archive, count = package(cfg)
        seen.add(archive)
        print(f"{key:3}  {archive.name:32}  {count:2} matching files  {cfg['condition']}")
    if len(seen) != 5:
        raise ValueError("Expected five distinct ZIPs across six configurations")
    print("Verified five packages, including the Laguna v05 files at the repository root.")


if __name__ == "__main__":
    main()
