"Resident cf-mpnn: one process, one CUDA context, one weight upload."

import math
import os
import select
import subprocess
import tempfile
import time
from functools import cached_property
from pathlib import Path


class MpnnNativeSession:
    """A `cf-mpnn --serve` process, spoken to one line at a time."""

    ARCHITECTURES = ("protein_mpnn", "soluble_mpnn", "ligand_mpnn", "na_mpnn")
    NA_CHECKPOINT = "s_19137.pt"
    BLOB_OVERRIDES = {NA_CHECKPOINT: "nampnn_design.bin"}
    STARTUP_BLOB = "proteinmpnn_v_48_020.bin"

    @classmethod
    def blob_name(cls, checkpoint):
        name = Path(checkpoint).name
        return cls.BLOB_OVERRIDES.get(name, Path(name).stem + ".bin")

    @classmethod
    def _checkpoint(cls, architecture, checkpoint):
        if checkpoint:
            return checkpoint
        return cls.NA_CHECKPOINT if architecture == "na_mpnn" else None

    def __init__(self, binary, weights, *, environment=None, timeout=600):
        self.binary = str(Path(binary).resolve())

        startup_path, weights_dir = native_startup_blob(weights)
        self.weights_dir = weights_dir
        self.weights = str(startup_path.resolve())
        self.environment = dict(os.environ if environment is None else environment)
        self.timeout = timeout
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")
        self.process = None
        self.closed = False
        self.pending = bytearray()
        self.log = None

    def _readline(self, deadline):
        while b"\n" not in self.pending:
            remaining = deadline - time.monotonic()
            if (
                remaining <= 0
                or not select.select([self.process.stdout], [], [], remaining)[0]
            ):
                raise TimeoutError("Native MPNN response timed out")
            chunk = os.read(self.process.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError("Native MPNN exited without a complete response")
            self.pending.extend(chunk)
            if len(self.pending) > 1024 * 1024:
                raise RuntimeError("Oversized native MPNN response")
        line, _, rest = self.pending.partition(b"\n")
        self.pending = bytearray(rest)
        return line.decode().strip()

    def _log_tail(self):
        if self.log is None:
            return ""
        self.log.seek(0, os.SEEK_END)
        self.log.seek(max(0, self.log.tell() - 4000))
        return self.log.read().decode(errors="replace")

    def start(self):
        if self.closed:
            raise RuntimeError("cf-mpnn session is closed")
        if self.process is not None:
            if self.process.poll() is not None:
                raise RuntimeError("cf-mpnn session exited")
            return self
        started = time.perf_counter()
        self.log = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [
                    self.binary,
                    "--serve",
                    "--weights",
                    self.weights,
                    "--periodic",
                    str(self.weights_dir / "periodic_table.bin"),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                env=self.environment,
                bufsize=0,
            )
            hello = self._readline(time.monotonic() + self.timeout)
            if hello != "ready":
                raise RuntimeError(f"Unexpected startup response: {hello!r}")
        except BaseException as error:
            detail = self._log_tail()
            self.close()
            raise RuntimeError(
                f"Native MPNN startup failed: {error}\n{detail}"
            ) from error
        self.startup_seconds = time.perf_counter() - started
        return self

    def supports(self, architecture, checkpoint=None):
        """True only where cf-mpnn has this architecture AND this checkpoint's blob."""
        checkpoint = self._checkpoint(architecture, checkpoint)
        if architecture not in self.ARCHITECTURES or checkpoint is None:
            return False
        if (
            architecture == "ligand_mpnn"
            and not (self.weights_dir / "periodic_table.bin").is_file()
        ):
            return False
        blob = self.weights_dir / self.blob_name(checkpoint)
        return blob.is_file() and blob.stat().st_size > 0

    @cached_property
    def supports_scored_sampling(self):
        result = subprocess.run(
            [self.binary, "--capabilities"],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.returncode == 0 and "sample-confidence" in result.stdout.split()

    def design(
        self,
        pdb,
        *,
        chains="A",
        samples=8,
        seed=7,
        temperature=0.1,
        omit="",
        architecture="protein_mpnn",
        checkpoint=None,
        bias="",
        fixed=(),
        scored=False,
    ):
        self.start()
        blob = self.weights_dir / self.blob_name(
            self._checkpoint(architecture, checkpoint)
        )
        positions = ",".join(str(int(i)) for i in sorted(fixed)) or "-"
        score_flag = " 1" if scored else ""
        request = (
            f"{Path(pdb).resolve()} {chains} {samples} {seed} {temperature} "
            f"{omit or '-'} {blob} {bias or '-'} {positions}{score_flag}\n"
        ).encode()
        try:
            self.process.stdin.write(request)
            deadline = time.monotonic() + self.timeout
            out = []
            while True:
                line = self._readline(deadline)
                if not line:
                    break
                if line.startswith("error:"):
                    raise RuntimeError(line)
                out.append(line)
            if len(out) != samples:
                raise RuntimeError(
                    f"cf-mpnn returned {len(out)} of {samples} sequences"
                )
            if scored:
                return [
                    (sequence, float(score))
                    for sequence, score in (line.split("\t") for line in out)
                ]
            return out
        except BaseException as error:
            detail = self._log_tail()
            self.close()
            if hasattr(error, "add_note") and detail:
                error.add_note(detail)
            raise

    def close(self):
        self.closed = True
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                if stream is not None:
                    stream.close()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


def native_startup_blob(weights, *, startup_blob=None):
    """Resolve ``(startup_path, weights_dir)`` consistently for preflight and startup."""
    path = Path(weights)
    is_file_like = path.is_file() or (bool(path.suffix) and not path.is_dir())
    weights_dir = path.parent if is_file_like else path
    default_blob = (
        MpnnNativeSession.STARTUP_BLOB if startup_blob is None else startup_blob
    )
    startup_path = path if is_file_like else weights_dir / default_blob
    return startup_path, weights_dir


def resolve_native_weights(weights, architecture, checkpoint=None):
    """Return ``(startup_path, supported)`` using ``MpnnNativeSession`` lookup rules."""
    startup_path, weights_dir = native_startup_blob(weights)
    startup_ok = startup_path.is_file() and startup_path.stat().st_size > 0
    ckpt = MpnnNativeSession._checkpoint(architecture, checkpoint)
    if (
        not startup_ok
        or architecture not in MpnnNativeSession.ARCHITECTURES
        or ckpt is None
    ):
        return startup_path, False
    if architecture == "ligand_mpnn":
        periodic = weights_dir / "periodic_table.bin"
        if not (periodic.is_file() and periodic.stat().st_size > 0):
            return startup_path, False
    blob = weights_dir / MpnnNativeSession.blob_name(ckpt)
    return startup_path, blob.is_file() and blob.stat().st_size > 0
