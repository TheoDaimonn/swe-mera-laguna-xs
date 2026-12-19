"""Isolated Laguna v05 control for Harbor. The submitted files stay unchanged."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from custom_agent import react_bash_agent as original


def load_control():
    path = Path(original.__file__).resolve()
    archive = path.parents[1] / "v05_laguna-xs-2.1.zip"
    expected = "640c1f9a6038ca2938adb64849cedac724ab9380112a4d1343372d88bf2af1a4"
    if not archive.is_file() or sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("The control requires the archived Laguna v05 directory")
    spec = spec_from_file_location("custom_agent._study_control", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    line, = [s for s in module.SYSTEM_PROMPT.splitlines(keepends=True) if s.startswith("- skill:")]
    module.SYSTEM_PROMPT = module.SYSTEM_PROMPT.replace(line, "")
    module.TOOLS = [t for t in module.TOOLS if t["function"]["name"] != "skill"]
    module.TOOL_NAMES = [t["function"]["name"] for t in module.TOOLS]
    module._TOOL_SCHEMAS = {k: v for k, v in module._TOOL_SCHEMAS.items() if k != "skill"}
    module.SKILLS = {}
    module.VARIANT = dict(module.VARIANT, fresh_review=False)
    module.feature = lambda name: bool(module.VARIANT.get(name))
    return module


class NoSkillsNoReviewer(load_control().ReactBashAgent):
    """Retain the notebook, self-checklist, edit hooks and clock settings."""
