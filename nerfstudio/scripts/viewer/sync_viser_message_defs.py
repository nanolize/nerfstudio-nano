import json
import pathlib
from datetime import datetime
import tyro
from viser.infra import generate_typescript_interfaces
from nerfstudio.viewer_legacy.viser import NerfstudioMessage


def main() -> None:
    generated = generate_typescript_interfaces(NerfstudioMessage)
    destination = pathlib.Path(__file__).absolute().parents[2] / "viewer/app/src/modules/WebSocket/ViserMessages.tsx"
    assert destination.exists()
    if destination.read_text(encoding="utf_8") == generated:
        print("No update to messages.")
        return
    destination.write_text(generated, encoding="utf_8")
    manifest = pathlib.Path("nerfstudio/viewer/app/package.json")
    data = json.loads(manifest.read_text(encoding="utf_8"))
    data["version"] = datetime.now().strftime("%y-%m-%d-0")
    manifest.write_text(json.dumps(data, indent=2), encoding="utf_8")
    print(f"Wrote updates to {destination}")
    print(f"Current viewer version is now {data['version']}")


def entrypoint() -> None:
    tyro.cli(main, description="Generate viser message definitions for TypeScript, by parsing Python dataclasses.")


if __name__ == "__main__":
    entrypoint()
