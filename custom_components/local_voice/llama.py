"""The intent model runs as a bundled llama-server child process.

Same pattern as the bundled speech engines: no add-on, no published port, no cloud.
The binary sits in `bin/<arch>/llama-server`, the GGUF is downloaded into
`config/local_voice/` on first start, the server listens on 127.0.0.1 inside the
Home Assistant container only.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from pathlib import Path

import aiohttp

LOGGER = logging.getLogger(__name__)

START_TIMEOUT = 90
HEALTH_POLL = 0.5


class LlamaError(Exception):
    """The local model server failed."""


def free_port() -> int:
    """A free loopback port, so several restarts never collide."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaServer:
    """Long-running llama-server holding the intent model in memory."""

    def __init__(
        self,
        binary: Path,
        model: Path,
        threads: int = 4,
        context: int = 2048,
        parallel: int = 1,
    ) -> None:
        self._binary = binary
        self._model = model
        self._threads = threads
        self._context = context
        self._parallel = parallel
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._stderr_task: asyncio.Task | None = None
        self.port: int | None = None
        self._restart_task: asyncio.Task | None = None

    @property
    def url(self) -> str:
        if self.port is None:
            raise LlamaError("model server is not running")
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> str:
        """Start the process and wait until it answers /health."""
        async with self._lock:
            await self._start()
            return self.url

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None and self.port is not None

    def ensure_soon(self) -> None:
        """Restart a dead server in the background; the current phrase must not wait for it."""
        if self._restart_task is None or self._restart_task.done():
            self._restart_task = asyncio.create_task(self._restart())

    async def _restart(self) -> None:
        try:
            await self.ensure()
        except LlamaError as err:
            LOGGER.warning("model server restart failed: %s", err)

    async def ensure(self) -> str:
        """Start the server if it died, return its address."""
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                await self._kill()
                await self._start()
            return self.url

    async def _start(self) -> None:
        self.port = free_port()
        args = [
            str(self._binary),
            "--model", str(self._model),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self._context),
            "--threads", str(self._threads),
            "--parallel", str(self._parallel),
            "--jinja",
            "--no-webui",
            "--log-colors", "off",
        ]
        LOGGER.info("Starting intent model on %s", self.port)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except OSError as err:
            raise LlamaError(f"cannot start model server: {err}") from err
        self._stderr_task = asyncio.create_task(self._log_stderr(self._proc))
        try:
            await self._wait_healthy()
        except (TimeoutError, LlamaError) as err:
            await self._kill()
            raise LlamaError(str(err)) from err
        except BaseException:
            await self._kill()
            raise

    async def _wait_healthy(self) -> None:
        deadline = asyncio.get_running_loop().time() + START_TIMEOUT
        url = f"{self.url}/health"
        async with aiohttp.ClientSession() as session:
            while asyncio.get_running_loop().time() < deadline:
                if self._proc is not None and self._proc.returncode is not None:
                    raise LlamaError("model process exited during start")
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        if resp.status == 200:
                            return
                except (aiohttp.ClientError, TimeoutError):
                    pass
                await asyncio.sleep(HEALTH_POLL)
        raise TimeoutError("model did not become ready in time")

    @staticmethod
    async def _log_stderr(proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        while line := await proc.stderr.readline():
            LOGGER.debug("%s", line.decode("utf-8", "replace").rstrip())

    async def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await proc.wait()
            except ProcessLookupError:
                pass
        if self._stderr_task:
            self._stderr_task.cancel()
            self._stderr_task = None

    async def stop(self) -> None:
        """Stop the model server."""
        if self._restart_task is not None:
            self._restart_task.cancel()
            self._restart_task = None
        async with self._lock:
            await self._kill()
