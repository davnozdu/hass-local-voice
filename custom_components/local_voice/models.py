"""Download and verify the speech models on first setup."""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import shutil
from pathlib import Path

import aiohttp

from .const import RELEASE_URL, ModelFile

LOGGER = logging.getLogger(__name__)
CHUNK = 1 << 20


class ModelError(Exception):
    """A model could not be downloaded or verified."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def model_ready(directory: Path, model: ModelFile) -> bool:
    """True if the unpacked model is present and intact (blocking)."""
    path = directory / model.name
    if not path.is_file():
        return False
    return not model.sha256 or _sha256(path) == model.sha256


def _unpack(gz_path: Path, model: ModelFile, target: Path) -> None:
    """Verify the download, unpack it next to the target, verify, then move into place."""
    if model.gz_sha256 and _sha256(gz_path) != model.gz_sha256:
        raise ModelError(f"{model.name}: checksum of the download does not match")
    tmp = target.with_name(target.name + ".part")
    try:
        with gzip.open(gz_path, "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if model.sha256 and _sha256(tmp) != model.sha256:
        tmp.unlink(missing_ok=True)
        raise ModelError(f"{model.name}: checksum of the unpacked model does not match")
    os.replace(tmp, target)


async def ensure_models(
    hass, session: aiohttp.ClientSession, directory: Path, models: tuple[ModelFile, ...]
) -> None:
    """Download any missing or damaged model into directory."""
    await hass.async_add_executor_job(lambda: directory.mkdir(parents=True, exist_ok=True))
    for model in models:
        if await hass.async_add_executor_job(model_ready, directory, model):
            continue
        url = f"{RELEASE_URL}{model.name}.gz"
        gz_path = directory / f"{model.name}.gz.part"
        LOGGER.info("Downloading %s", url)
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=900)) as resp:
                if resp.status != 200:
                    raise ModelError(f"{model.name}: download failed (HTTP {resp.status})")
                fh = await hass.async_add_executor_job(gz_path.open, "wb")
                try:
                    async for block in resp.content.iter_chunked(CHUNK):
                        await hass.async_add_executor_job(fh.write, block)
                finally:
                    await hass.async_add_executor_job(fh.close)
            await hass.async_add_executor_job(_unpack, gz_path, model, directory / model.name)
        except (aiohttp.ClientError, TimeoutError) as err:
            raise ModelError(f"{model.name}: download failed ({err})") from err
        finally:
            await hass.async_add_executor_job(lambda: gz_path.unlink(missing_ok=True))
        LOGGER.info("Model %s ready", model.name)
