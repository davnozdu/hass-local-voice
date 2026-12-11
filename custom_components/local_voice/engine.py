"""Speech engines: the bundled lvasr (recognition) and xrealtts (synthesis) executables.

This module does not import Home Assistant so it can be tested on its own.
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import tempfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)

BIN_DIR = Path(__file__).parent / "bin"
ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
ASR_START_TIMEOUT = 60
# Hang guards only; real phrases finish in a second or two.
ASR_TIMEOUT = 20
TTS_TIMEOUT = 20


class EngineError(Exception):
    """A speech engine failed."""


def binary_path(name: str, machine: str | None = None) -> Path:
    """Return the bundled executable for this CPU and make sure it can run."""
    arch = ARCHES.get((machine or platform.machine()).lower())
    if arch is None:
        raise EngineError(f"Unsupported CPU architecture: {machine or platform.machine()}")
    path = BIN_DIR / arch / name
    if not path.is_file():
        raise EngineError(f"Missing engine executable: {path}")
    if not os.access(path, os.X_OK):
        # HACS and zip extraction can drop the executable bit.
        path.chmod(0o755)
    return path


class AsrServer:
    """A long-running lvasr process holding the recognition model in memory."""

    def __init__(self, binary: Path, model: Path, vad: Path, threads: int) -> None:
        self._args = [str(binary), f"--model={model}", f"--vad={vad}", f"--threads={threads}"]
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._stderr_task: asyncio.Task | None = None
        self.languages: list[str] = []

    async def start(self) -> None:
        """Start the process and wait until the model is loaded."""
        async with self._lock:
            await self._start()

    async def _start(self) -> None:
        self._proc = await asyncio.create_subprocess_exec(
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._stderr_task = asyncio.create_task(self._log_stderr(self._proc))
        try:
            async with asyncio.timeout(ASR_START_TIMEOUT):
                line = (await self._proc.stdout.readline()).decode("utf-8", "replace").strip()
        except TimeoutError as err:
            await self._kill()
            raise EngineError("Speech recognition model did not load in time") from err
        except BaseException:
            # Cancelled while loading: do not leave an orphan process behind.
            await self._kill()
            raise
        if not line.startswith("READY"):
            await self._kill()
            raise EngineError(f"Speech recognition did not start: {line or 'no output'}")
        self.languages = [lang for lang in line[5:].strip().split(",") if lang]

    @staticmethod
    async def _log_stderr(proc: asyncio.subprocess.Process) -> None:
        while line := await proc.stderr.readline():
            LOGGER.debug("%s", line.decode("utf-8", "replace").rstrip())

    async def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.returncode is None:
            proc.kill()
        try:
            await proc.wait()
        except ProcessLookupError:
            pass
        if self._stderr_task:
            self._stderr_task.cancel()
            self._stderr_task = None

    async def stop(self) -> None:
        """Stop the process."""
        async with self._lock:
            proc = self._proc
            if proc is not None and proc.returncode is None and proc.stdin:
                proc.stdin.close()
                try:
                    async with asyncio.timeout(5):
                        await proc.wait()
                except TimeoutError:
                    pass
            await self._kill()

    async def recognize(self, pcm: bytes, languages: str, beam: int) -> str:
        """Recognize s16le mono 16 kHz audio. languages: "ru" or "ru,en,uk"."""
        if len(pcm) % 2:
            pcm = pcm[:-1]
        async with self._lock:
            # One restart if the process died (for example after running out of memory).
            for attempt in (1, 2):
                if self._proc is None or self._proc.returncode is not None:
                    await self._kill()
                    await self._start()
                try:
                    return await self._request(pcm, languages, beam)
                except (BrokenPipeError, ConnectionResetError, EngineError) as err:
                    await self._kill()
                    if attempt == 2:
                        raise EngineError(f"Speech recognition failed: {err}") from err
                    LOGGER.warning("Restarting speech recognition after error: %s", err)
                except asyncio.CancelledError:
                    # An unread answer would be taken for the next request's: drop the process.
                    await self._kill()
                    raise
        raise EngineError("Speech recognition failed")

    async def _request(self, pcm: bytes, languages: str, beam: int) -> str:
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(f"ASR {languages} {beam} {len(pcm)}\n".encode() + pcm)
        await proc.stdin.drain()
        try:
            async with asyncio.timeout(ASR_TIMEOUT):
                raw = await proc.stdout.readline()
        except TimeoutError as err:
            raise EngineError("timed out") from err
        if not raw:
            raise EngineError("process exited")
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("OK"):
            return line[3:].strip()
        raise EngineError(line[4:] if line.startswith("ERR ") else line)


async def synthesize(
    binary: Path, model: Path, text: str, voice: str, speed: float, threads: int
) -> bytes:
    """Return a 48 kHz mono 16-bit WAV for the text."""
    text = " ".join(text.split())
    if not text:
        raise EngineError("Nothing to say")
    fd, out = tempfile.mkstemp(prefix="local_voice_", suffix=".wav")
    os.close(fd)
    try:
        proc = await asyncio.create_subprocess_exec(
            str(binary),
            f"--model={model}",
            f"--voice={voice}",
            f"--speed={speed:g}",
            f"--threads={threads}",
            "--freq=0",
            f"--out={out}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(TTS_TIMEOUT):
                _, err = await proc.communicate(text.encode("utf-8"))
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise EngineError("Speech synthesis timed out") from exc
        except BaseException:
            # Cancelled: never leave the synthesizer running.
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        if proc.returncode != 0:
            tail = err.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
            raise EngineError(f"Speech synthesis failed: {tail[0]}")
        data = await asyncio.get_running_loop().run_in_executor(None, Path(out).read_bytes)
        if len(data) <= 44:
            raise EngineError("Speech synthesis returned no audio")
        return data
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass
