"""Minimal Hugging Face Hub API client (stdlib only)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import __version__

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


@dataclass
class RepoInfo:
    repo_id: str
    sha: str
    license: Optional[str]
    gated: bool


class HubError(Exception):
    pass


class RepoNotFound(HubError):
    pass


def default_token() -> Optional[str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = hf_home / "token"
    if token_file.is_file():
        return token_file.read_text().strip() or None
    return None


def _license(data: dict) -> Optional[str]:
    value = (data.get("cardData") or {}).get("license")
    if not value:
        value = [t.split(":", 1)[1] for t in data.get("tags", []) if t.startswith("license:")]
    if isinstance(value, list):
        return ", ".join(value) or None
    return value or None


class Hub:
    def __init__(self, token: Optional[str] = None, endpoint: str = ENDPOINT):
        self.token = token
        self.endpoint = endpoint
        self._cache: Dict[Tuple[str, str, str], RepoInfo] = {}

    def resolve(self, repo_id: str, repo_type: str = "model", revision: str = "main") -> RepoInfo:
        key = (repo_type, repo_id, revision)
        if key not in self._cache:
            self._cache[key] = self._fetch(repo_id, repo_type, revision)
        return self._cache[key]

    def _fetch(self, repo_id: str, repo_type: str, revision: str) -> RepoInfo:
        url = "{}/api/{}s/{}/revision/{}".format(
            self.endpoint,
            repo_type,
            repo_id,
            urllib.parse.quote(revision, safe=""),
        )
        request = urllib.request.Request(url, headers={"User-Agent": f"hfpin/{__version__}"})
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            # The Hub answers 401 for missing repos when unauthenticated.
            if error.code in (401, 404):
                raise RepoNotFound(f"{repo_type} '{repo_id}' at revision '{revision}' not found on the Hub") from None
            raise HubError(f"Hub request failed for {repo_id}: HTTP {error.code}") from None
        except urllib.error.URLError as error:
            raise HubError(f"Cannot reach {self.endpoint}: {error.reason}") from None
        return RepoInfo(
            repo_id=data.get("id", repo_id),
            sha=data["sha"],
            license=_license(data),
            gated=bool(data.get("gated")),
        )
