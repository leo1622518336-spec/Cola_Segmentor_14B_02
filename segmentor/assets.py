"""Obtain the pinned external models and verify them against the experiment."""

from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse, unquote
from urllib.request import Request, urlopen

from .files import CONFIG, LEGACY, ROOT, add_legacy, check_files, read, sha


PROFILES = ("qwen", "mt5", "discut", "parent")
HUB = "huggingface.co"
LOCKS = {"qwen": "qwen3_14b", "mt5": "mt5_latin", "discut": "discut"}


def assets_for(profiles):
    catalog = read(CONFIG / "runtime-assets.json")
    return {name: meta for name, meta in catalog.items() if meta["profile"] in profiles}


def verify(profiles, *, checksums=True):
    check_files(assets_for(profiles), checksums=checksums)
    for profile, name in LOCKS.items():
        if profile in profiles:
            lock = ROOT / f"assets/phase_12_decision/{name}/source.json"
            if not lock.is_file() or lock.read_bytes() != (CONFIG / f"sources/{name}.json").read_bytes():
                raise ValueError(f"Run the assets command to write {lock.relative_to(ROOT)}")


def find_in_workbench(workbench, name):
    if workbench is None:
        return None
    if name.startswith("assets/"):
        original = workbench / "8_exterior tools" / name.removeprefix("assets/")
    else:
        original = workbench / "4_training data" / name.removeprefix("data/local/")
    return original if original.is_file() else None


def fetch(url, destination):
    parsed = urlparse(url)
    if parsed.hostname == HUB:
        from huggingface_hub import hf_hub_download

        owner, model, _, revision, filename = parsed.path.lstrip("/").split("/", 4)
        source = Path(hf_hub_download(f"{owner}/{model}", unquote(filename), revision=revision,
                                      local_dir=destination.parent))
        if source != destination:
            source.replace(destination)
    else:
        request = Request(url, headers={"User-Agent": "CyprianicCola/1.0 (research model resources)"})
        with urlopen(request, timeout=90) as input_, destination.open("wb") as output:
            shutil.copyfileobj(input_, output, length=1 << 20)


def prepare(profiles, workbench=None):
    for name, details in assets_for(profiles).items():
        path = ROOT / name
        if path.is_file() and path.stat().st_size == details["bytes"] and sha(path) == details["sha256"]:
            continue
        local = find_in_workbench(workbench, name)
        if local is None and not (details.get("url") or details.get("recipe")):
            raise FileNotFoundError(f"Supply the archived file {name}. See data/README.md.")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name} ({details['bytes']:,} bytes)", flush=True)
        with tempfile.TemporaryDirectory(prefix=".download-", dir=path.parent) as staging:
            temporary = Path(staging) / path.name
            if local is not None:
                shutil.copyfile(local, temporary)
            elif details.get("recipe") == "wallis":
                restore_wallis(temporary, details["sha256"])
            else:
                fetch(details["url"], temporary)
            if temporary.stat().st_size != details["bytes"] or sha(temporary) != details["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
            temporary.replace(path)
    for profile, name in LOCKS.items():
        if profile in profiles:
            folder = ROOT / f"assets/phase_12_decision/{name}"
            shutil.copyfile(CONFIG / f"sources/{name}.json", folder / "source.json")


def restore_wallis(destination, expected_hash):
    from unittest.mock import patch

    manifest = CONFIG / "sources/wallis.json"
    source = read(manifest)["anf05.xml"]
    folder = destination.parent / "sources"
    folder.mkdir()
    xml = folder / "anf05.xml"
    fetch(source["url"], xml)
    if sha(xml) != source["sha256"]:
        raise ValueError("The CCEL download differs from the Wallis source used for the experiment")
    shutil.copyfile(manifest, folder / "manifest.json")
    add_legacy(LEGACY / "phase_12_context/translation")
    import english_text

    with patch.object(english_text, "SOURCE", folder), patch.object(english_text, "DATA", destination.parent):
        english_text.prepare()
    if sha(destination) != expected_hash:
        # The frozen snapshot may have been written with Windows line endings.
        original = destination.read_bytes()
        lines = original.replace(b"\r\n", b"\n")
        destination.write_bytes(lines if original != lines else lines.replace(b"\n", b"\r\n"))
