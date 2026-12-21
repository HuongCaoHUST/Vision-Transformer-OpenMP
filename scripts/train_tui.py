#!/usr/bin/env python3
"""TUI launcher + monitor for the CIFAR-10 trainer (using npyscreen).

Run: python3 scripts/train_tui.py
The main window is split in half, each half being its own embedded form:
- Top half    (ConfigPanel): training parameters.
- Bottom half (TrainPanel): Train / Stop / Quit buttons + progress bar +
  per-epoch Precision/Recall/Accuracy table (plus learning rate and epoch
  time when the terminal is wide enough) updated in real time.

Requires: pip install npyscreen
"""

import curses
import os
import platform
import re
import shutil
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import npyscreen  # noqa: E402
    from npyscreen import wgwidget  # noqa: E402
    from npyscreen import fmPopup  # noqa: E402
except ImportError:
    sys.stderr.write("Missing npyscreen. Install it with: pip install npyscreen\n")
    sys.exit(1)

from train import build_command, ROOT  # noqa: E402

# Epoch summary line order for both CPU and GPU trainers:
#   train loss -> train accuracy -> train precision -> train recall
#   -> test loss -> test accuracy -> test precision -> test recall
EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)"
    r".*?train loss:\s*([0-9.,eE+-]+)"
    r".*?train accuracy:\s*([0-9.,]+)%"
    r".*?train precision:\s*([0-9.,]+)%"
    r".*?train recall:\s*([0-9.,]+)%"
    r".*?test loss:\s*([0-9.,eE+-]+)"
    r".*?test accuracy:\s*([0-9.,]+)%"
    r".*?test precision:\s*([0-9.,]+)%"
    r".*?test recall:\s*([0-9.,]+)%"
)

# Per-epoch learning rate and wall-clock time printed after the 10 metrics.
# Both trainers print "- lr: <val>" and "- time: <secs> s"; the CPU trainer
# omits lr on old builds, so the columns fall back to "-" when missing.
LR_RE = re.compile(r"-\s*lr:\s*([0-9.,eE+-]+)")
TIME_RE = re.compile(r"-\s*time:\s*([0-9.,eE+-]+)\s*s")

# Compact table (kept for terminals too narrow for the lr/time columns).
HEADER_COMPACT = "{:>5} | {:>9} {:>5} {:>5} | {:>8} {:>5} {:>5} | {:>8} | {:>7}"
HEADER_COMPACT = HEADER_COMPACT.format(
    "Epoch", "train acc", "prec", "rec", "test acc", "prec", "rec",
    "testloss", "trloss"
)
# Full table: adds per-epoch learning rate and time.
HEADER_FULL = ("{:>5} | {:>8} | {:>8} | {:>9} {:>5} {:>5} | "
               "{:>8} {:>5} {:>5} | {:>8} | {:>7}")
HEADER_FULL = HEADER_FULL.format(
    "Epoch", "lr", "time(s)", "train acc", "prec", "rec",
    "test acc", "prec", "rec", "testloss", "trloss"
)

# Progress bar printed by indicators on stderr:
#   "Epoch 3/20 [=====>     ] 48% [00m:00s<00m:01s] ..."
#   "Epoch 3/20 eval train [===> ] 48% ..."
PROG_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+(?:(eval train|eval test)\s+)?"
    r"\[[^\]]*\]\s*(\d+(?:[.,]\d+)?)%"
)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _to_int(text, default):
    try:
        return int(str(text).strip())
    except (ValueError, TypeError):
        return default


def _to_float(text, default):
    try:
        return float(str(text).strip())
    except (ValueError, TypeError):
        return default


def _truncate(text, width):
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[:width - 3] + "..."


def _run_quiet(cmd, timeout=2):
    try:
        return subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, text=True, timeout=timeout)
    except Exception:
        return ""


def _detect_cpu():
    model = platform.processor() or "Unknown"
    logical = os.cpu_count() or 0
    cores = set()
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            blocks = fh.read().strip().split("\n\n")
        for block in blocks:
            fields = {}
            for line in block.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    fields[key.strip()] = value.strip()
            if "model name" in fields:
                model = fields["model name"]
            if "physical id" in fields and "core id" in fields:
                cores.add((fields["physical id"], fields["core id"]))
    except OSError:
        pass
    physical = len(cores) if cores else logical
    return model, physical, logical


def _memory_info():
    values = {}
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.strip().split()
                if parts:
                    values[key] = int(parts[0])
    except (OSError, ValueError):
        return 0, 0
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable")
    if available is None:
        available = (values.get("MemFree", 0) + values.get("Buffers", 0)
                     + values.get("Cached", 0))
    return total, max(0, total - available)


def _gpu_names():
    gpus = []
    lspci = shutil.which("lspci")
    if lspci:
        out = _run_quiet([lspci])
        for line in out.splitlines():
            lower = line.lower()
            if any(key in lower for key in (
                    "vga compatible controller", "3d controller",
                    "display controller")):
                desc = line.split(": ", 1)[-1].strip()
                desc = re.sub(r"\s*\(rev [^)]*\)\s*$", "", desc)
                if desc and desc not in gpus:
                    gpus.append(desc)
    if not gpus and shutil.which("nvidia-smi"):
        out = _run_quiet(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], 3)
        for line in out.splitlines():
            name = line.strip()
            if name and name not in gpus:
                gpus.append(name)
    return gpus


def _has_opencl():
    try:
        if os.listdir("/etc/OpenCL/vendors"):
            return True
    except OSError:
        pass
    for path in (
            "/usr/lib/x86_64-linux-gnu/libOpenCL.so.1",
            "/usr/lib/x86_64-linux-gnu/libOpenCL.so",
            "/usr/lib/aarch64-linux-gnu/libOpenCL.so.1"):
        if os.path.exists(path):
            return True
    return shutil.which("clinfo") is not None


def collect_device_info():
    cpu_model, physical, logical = _detect_cpu()
    total_kb, used_kb = _memory_info()
    gpus = _gpu_names()
    try:
        load1 = os.getloadavg()[0]
    except (AttributeError, OSError):
        load1 = 0.0

    info = [("CPU", cpu_model)]
    info.append(("Cores", f"{physical}P/{logical}L  load {load1:.1f}"))
    if total_kb > 0:
        total_gb = total_kb / (1024.0 * 1024.0)
        used_gb = used_kb / (1024.0 * 1024.0)
        info.append(("RAM", f"{used_gb:.1f}/{total_gb:.1f}G "
                            f"{100.0 * used_kb / total_kb:.0f}%"))
    else:
        info.append(("RAM", "n/a"))

    if gpus:
        for name in gpus[:2]:
            info.append(("GPU", name))
        if len(gpus) > 2:
            info.append(("GPU", f"+{len(gpus) - 2} more"))
    else:
        info.append(("GPU", "none detected"))

    has_cuda = (shutil.which("nvidia-smi") is not None
                or os.path.exists("/dev/nvidia0"))
    info.append(("OpenCL", f"yes  CUDA {'yes' if has_cuda else 'no'}"))
    info.append(("OS", f"{platform.system()} {platform.release()}"))
    return info


def _parse_number(text):
    return float(text.replace(",", "."))


def parse_epoch(line):
    m = EPOCH_RE.search(line)
    if not m:
        return None
    row = {
        "epoch": int(m.group(1)),
        "epochs": int(m.group(2)),
        "train_loss": _parse_number(m.group(3)),
        "train_acc": _parse_number(m.group(4)),
        "train_prec": _parse_number(m.group(5)),
        "train_rec": _parse_number(m.group(6)),
        "test_loss": _parse_number(m.group(7)),
        "test_acc": _parse_number(m.group(8)),
        "test_prec": _parse_number(m.group(9)),
        "test_rec": _parse_number(m.group(10)),
    }
    lr_m = LR_RE.search(line)
    time_m = TIME_RE.search(line)
    row["lr"] = _parse_number(lr_m.group(1)) if lr_m else None
    row["time_s"] = _parse_number(time_m.group(1)) if time_m else None
    return row


def parse_progress(line):
    """Parse one progress-bar line from trainer stderr -> dict or None."""
    line = ANSI_RE.sub("", line)
    m = PROG_RE.search(line)
    if not m:
        return None
    return {
        "epoch": int(m.group(1)),
        "epochs": int(m.group(2)),
        "phase": m.group(3) or "train",
        "pct": float(m.group(4).replace(",", ".")),
    }


def fmt_row(r, full=True):
    if full:
        lr = "-" if r.get("lr") is None else format(r["lr"], ".5f")
        secs = "-" if r.get("time_s") is None else format(r["time_s"], ".2f")
        return ("{:>5} | {:>8} | {:>8} | {:>9.2f} {:>5.2f} {:>5.2f} | "
                "{:>8.2f} {:>5.2f} {:>5.2f} | {:>8.4f} | {:>7.4f}").format(
            f"{r['epoch']}/{r['epochs']}", lr, secs,
            r["train_acc"], r["train_prec"], r["train_rec"],
            r["test_acc"], r["test_prec"], r["test_rec"],
            r["test_loss"], r["train_loss"])
    return ("{:>5} | {:>9.2f} {:>5.2f} {:>5.2f} | "
            "{:>8.2f} {:>5.2f} {:>5.2f} | {:>8.4f} | {:>7.4f}").format(
        f"{r['epoch']}/{r['epochs']}",
        r["train_acc"], r["train_prec"], r["train_rec"],
        r["test_acc"], r["test_prec"], r["test_rec"],
        r["test_loss"], r["train_loss"])


class HorizontalSelectOne(wgwidget.Widget):
    """Horizontal row of radio/checkbox options on a single line.

    Use Left/Right (or h/l, Space) to change the selection; Up/Down or
    Enter/Tab to move to the next field.
    """

    def __init__(self, screen, values=None, value=0, label_width=11, **kwargs):
        if isinstance(value, (list, tuple)):
            value = value[0] if value else 0
        self.values = list(values or [])
        self.value = int(value or 0)
        self.label_width = label_width
        super().__init__(screen, value=self.value, **kwargs)
        self.handlers.update({
            curses.KEY_LEFT: self.h_prev,
            ord("h"): self.h_prev,
            curses.KEY_RIGHT: self.h_next,
            ord("l"): self.h_next,
            ord(" "): self.h_next,
        })

    def calculate_area_needed(self):
        return 1, 0

    def h_prev(self, _ch):
        if self.values:
            self.value = (self.value - 1) % len(self.values)
            self.display()

    def h_next(self, _ch):
        if self.values:
            self.value = (self.value + 1) % len(self.values)
            self.display()

    def update(self, clear=True):
        if clear:
            self.clear()
        if self.hidden:
            self.clear()
            return False

        label = (self.name or "").ljust(self.label_width)
        options = []
        for index, option in enumerate(self.values):
            mark = "(X)" if index == self.value else "( )"
            options.append(f"{mark} {option}")
        text = (label + "  " + "  ".join(options))[:self.width]

        if self.do_colors():
            color = "STANDOUT" if self.editing else None
            attr = (self.parent.theme_manager.findPair(self, color)
                    if color else self.parent.theme_manager.findPair(self))
        else:
            attr = curses.A_STANDOUT if self.editing else curses.A_NORMAL
        self.parent.curses_pad.addstr(self.rely, self.relx, text, attr)


class DeviceChoicePopup(fmPopup.ActionPopup):
    """Modal popup to pick the OpenCL device vendor (INTEL / NVIDIA)."""

    OK_BUTTON_TEXT = "NVIDIA"
    CANCEL_BUTTON_TEXT = "INTEL"
    # The default offsets leave the two (longer) labels overlapping.  Shift the
    # left button (INTEL) further left so both render fully side by side.
    OK_BUTTON_BR_OFFSET = (2, 6)
    CANCEL_BUTTON_BR_OFFSET = (2, 16)

    def on_ok(self):
        self.value = "nvidia"

    def on_cancel(self):
        self.value = "intel"


def choose_opencl_device():
    """Show the INTEL/NVIDIA popup and return the chosen vendor (or None)."""
    popup = DeviceChoicePopup(name="Select device", color="STANDOUT")
    popup.preserve_selected_widget = True
    popup.value = None
    popup.add(
        npyscreen.FixedText,
        value="Choose the OpenCL device to train on:",
        color="LABEL",
        editable=False)
    popup.editw = 0
    popup.edit()
    return popup.value


class ConfigPanel:
    """Embedded parameter configuration form in the top half of the main window."""

    def __init__(self, form, top, inner_x, inner_w):
        self.form = form
        self.top = top
        self.inner_x = inner_x
        self.inner_w = inner_w
        self.backend = None
        self.model = None
        self.decay = None
        self.epochs = None
        self.samples = None
        self.batch = None
        self.lr = None
        self.lr_min = None
        self.threads = None
        self.weights = None
        self.augment = None

    def create(self):
        form = self.form
        inner_x = self.inner_x
        inner_w = self.inner_w
        base = self.top + 1
        narrow = inner_w < 68
        gap = 2

        if narrow:
            col_w = (inner_w - gap) // 2
            col_x = [inner_x, inner_x + col_w + gap]
        else:
            col_w = (inner_w - 2 * gap) // 3
            col_x = [
                inner_x,
                inner_x + col_w + gap,
                inner_x + 2 * (col_w + gap),
            ]

        def field(row, col, name, value, width=None):
            relx = col_x[col]
            available = form.widget_useable_space(row, relx)[1]
            return form.add(
                npyscreen.TitleText, name=name, value=value,
                rely=row, relx=relx,
                max_width=min(width or col_w, available, inner_w),
                begin_entry_at=10, use_two_lines=False)

        self.backend = form.add(
            HorizontalSelectOne, name="Backend",
            values=["OpenCL", "CPU", "CUDA"],
            value=0, label_width=9,
            rely=base, relx=inner_x,
            max_width=min(inner_w, form.widget_useable_space(base, inner_x)[1]),
            max_height=1)

        self.model = form.add(
            HorizontalSelectOne, name="Model",
            values=["Tiny 64/2", "Small 128/4", "Base 192/6"],
            value=0, label_width=9,
            rely=base + 1, relx=inner_x,
            max_width=min(inner_w,
                          form.widget_useable_space(base + 1, inner_x)[1]),
            max_height=1)

        self.decay = form.add(
            HorizontalSelectOne, name="LR decay",
            values=["none", "linear", "cosine"],
            value=0, label_width=9,
            rely=base + 2, relx=inner_x,
            max_width=min(inner_w,
                          form.widget_useable_space(base + 2, inner_x)[1]),
            max_height=1)

        if narrow:
            self.epochs = field(base + 3, 0, "Epochs", "60")
            self.samples = field(base + 3, 1, "Samples", "0")
            self.batch = field(base + 4, 0, "Batch", "32")
            self.lr = field(base + 4, 1, "LR", "0.032")
            self.lr_min = field(base + 5, 0, "LR min", "0")
            self.threads = field(base + 5, 1, "Threads", "8")
            weights_row = base + 6
            hint_row = base + 7
        else:
            self.epochs = field(base + 3, 0, "Epochs", "60")
            self.samples = field(base + 3, 1, "Samples", "0")
            self.batch = field(base + 3, 2, "Batch", "32")
            self.lr = field(base + 4, 0, "LR", "0.032")
            self.lr_min = field(base + 4, 1, "LR min", "0")
            self.threads = field(base + 4, 2, "Threads", "8")
            weights_row = base + 5
            hint_row = base + 7

        if narrow:
            self.weights = field(weights_row, 0, "Weights", "", width=col_w)
            self.augment = form.add(
                npyscreen.Checkbox, name="Augment", value=True,
                rely=weights_row, relx=col_x[1],
                max_width=min(col_w,
                              form.widget_useable_space(weights_row, col_x[1])[1]))
        else:
            self.weights = field(weights_row, 0, "Weights", "", width=inner_w)
            self.augment = form.add(
                npyscreen.Checkbox, name="Augment", value=True,
                rely=weights_row + 1, relx=inner_x,
                max_width=min(inner_w,
                              form.widget_useable_space(weights_row + 1, inner_x)[1]))

        hint = ("Samples=0: all | LR*: GPU/CUDA | Augment: crop+flip" if narrow else
                "Samples=0: all | LR/LR decay/LR min/Batch: GPU/CUDA | Augment: random crop + flip")
        form.add(
            npyscreen.FixedText,
            value="  " + hint,
            color="LABEL", editable=False,
            rely=hint_row, relx=inner_x,
            max_width=min(inner_w,
                          form.widget_useable_space(hint_row, inner_x)[1]))

    def params(self):
        return {
            "backend": ["gpu", "cpu", "cuda"][self.backend.value],
            "epochs": _to_int(self.epochs.value, 60),
            "samples": _to_int(self.samples.value, 0),
            "batch": _to_int(self.batch.value, 32),
            "weights": (self.weights.value or "").strip() or None,
            "lr": _to_float(self.lr.value, 0.032),
            "decay": ["linear", "cosine"][self.decay.value - 1]
            if self.decay.value in (1, 2) else None,
            "lr_min": _to_float(self.lr_min.value, 0.0),
            "threads": _to_int(self.threads.value, 8),
            "augment": bool(self.augment.value),
            "model": ["tiny", "small", "base"][self.model.value],
        }


class TrainPanel:
    """Embedded train/monitor form in the bottom half of the main window."""

    def __init__(self, form, config, top, bottom, inner_x, inner_w):
        self.form = form
        self.config = config
        self.top = top
        self.bottom = bottom
        self.inner_x = inner_x
        self.inner_w = inner_w

        self.progress_slider = None
        self.status = None
        self.table_header = None
        self.table = None
        self.train_button = None
        self.stop_button = None
        self.quit_button = None

        self.lock = threading.Lock()
        self.proc = None
        self.rows = []
        self.progress = {}
        self.done = False
        self.exit_code = 0
        self.error = None
        self.stderr_tail = ""
        self._rows_shown = -1
        self._progress_shown = None
        self._final_shown = False

    def create(self):
        form = self.form
        inner_x = self.inner_x
        inner_w = self.inner_w
        top = self.top
        avail = lambda row, relx: form.widget_useable_space(row, relx)[1]

        button_row = top + 1
        self.train_button = form.add(
            npyscreen.MiniButtonPress, name="Train",
            when_pressed_function=self.start_training,
            rely=button_row, relx=inner_x)
        self.stop_button = form.add(
            npyscreen.MiniButtonPress, name="Stop",
            when_pressed_function=self.stop_training,
            rely=button_row, relx=inner_x + 13)
        self.quit_button = form.add(
            npyscreen.MiniButtonPress, name="Quit",
            when_pressed_function=form.quit_app,
            rely=button_row, relx=inner_x + 24)

        status_x = inner_x + 35
        self.status = form.add(
            npyscreen.FixedText, value="Ready — press Train",
            editable=False, rely=button_row, relx=status_x,
            max_width=max(10, min(inner_w - 35,
                                  avail(button_row, status_x))))

        slider_row = top + 2
        self.progress_slider = form.add(
            npyscreen.SliderPercent, out_of=100, value=0,
            editable=False, color="STANDOUT",
            rely=slider_row, relx=inner_x,
            max_height=1, max_width=min(inner_w, avail(slider_row, inner_x)))

        header_row = top + 3
        self.full = inner_w >= len(HEADER_FULL)
        self.table_header = form.add(
            npyscreen.FixedText,
            value=HEADER_FULL if self.full else HEADER_COMPACT,
            color="STANDOUT", editable=False,
            rely=header_row, relx=inner_x,
            max_width=min(inner_w, avail(header_row, inner_x)))

        table_top = top + 4
        avail_rows, avail_cols = form.widget_useable_space(table_top, inner_x)
        table_height = max(2, min(avail_rows, self.bottom - table_top))
        self.table = form.add(
            npyscreen.MultiLine, values=["(not started)"],
            editable=True, rely=table_top, relx=inner_x,
            max_height=table_height,
            max_width=min(inner_w, avail_cols))

    def _set_status(self, text):
        self.status.value = text

    def _is_running(self):
        proc = self.proc
        return proc is not None and proc.poll() is None

    # -------------------- Train / Stop buttons --------------------
    def start_training(self):
        if self._is_running():
            self._set_status("Training — press Stop first")
            self.form.display()
            return

        p = self.config.params()
        cmd, env, _note = build_command(
            p["backend"], p["epochs"], p["samples"], p["batch"],
            p["weights"], p["lr"], p["decay"], p["lr_min"], p["threads"])

        # OpenCL device selection: ask via a modal INTEL/NVIDIA popup.
        if p["backend"] == "gpu":
            vendor = choose_opencl_device()
            if vendor:
                env["OPENCL_DEVICE_VENDOR"] = vendor

        # Data augmentation toggle (applies to all backends).
        env["DATA_AUGMENT"] = "1" if p["augment"] else "0"
        # Model architecture selection.
        env["MODEL"] = p["model"]

        with self.lock:
            self.rows = []
            self.progress = {}
            self.done = False
            self.exit_code = 0
            self.error = None
            self.stderr_tail = ""
        self.proc = None
        self._rows_shown = -1
        self._progress_shown = None
        self._final_shown = False

        self.progress_slider.value = 0
        self.table.values = ["(starting...)"]
        self.table.start_display_at = 0
        self.table.cursor_line = 0
        self._set_status("Starting...")
        self.form.display()

        thread = threading.Thread(
            target=self._run_process, args=(cmd, env), daemon=True)
        thread.start()

    def _run_process(self, cmd, env):
        env = dict(env)
        env["PROGRESS_BAR"] = "1"
        env["BATCH_LOG"] = "0"
        env["RESOURCE_REPORT"] = "0"
        env["LC_NUMERIC"] = "C"
        if "LC_ALL" in env:
            env["LC_ALL"] = "C"
        try:
            try:
                self.proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, bufsize=1, errors="replace", cwd=ROOT, env=env)
            except OSError as exc:
                with self.lock:
                    self.error = str(exc)
                return

            out_thread = threading.Thread(
                target=self._read_stdout, daemon=True)
            err_thread = threading.Thread(
                target=self._read_stderr, daemon=True)
            out_thread.start()
            err_thread.start()
            out_thread.join()
            err_thread.join()
            self.proc.wait()
            with self.lock:
                self.exit_code = self.proc.returncode
        except Exception as exc:
            with self.lock:
                if self.error is None:
                    self.error = str(exc)
        finally:
            with self.lock:
                self.done = True

    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                row = parse_epoch(line)
                if row is not None:
                    with self.lock:
                        self.rows.append(row)
        except Exception as exc:
            with self.lock:
                if self.error is None:
                    self.error = str(exc)

    def _read_stderr(self):
        # indicators repaints with '\r'; universal newlines split each repaint
        # into one line, which we parse to update the status.
        try:
            for line in self.proc.stderr:
                prog = parse_progress(line)
                if prog is not None:
                    with self.lock:
                        self.progress = prog
                    continue
                text = ANSI_RE.sub("", line).strip()
                if text:
                    with self.lock:
                        self.stderr_tail = text
        except Exception as exc:
            with self.lock:
                if self.error is None:
                    self.error = str(exc)

    def _terminate(self):
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            return True
        return False

    def stop_training(self):
        if self._terminate():
            self._set_status("Stopping...")
        else:
            self._set_status("No training process is running")
        self.form.display()

    # -------------------- Monitor updates --------------------
    def while_waiting(self, display=True):
        changed = False
        with self.lock:
            rows = list(self.rows)
            prog = dict(self.progress)
            done = self.done
            code = self.exit_code
            err = self.error

        if prog:
            pct = int(prog["pct"] + 0.5)
            key = (prog["epoch"], prog["phase"], pct)
            if key != self._progress_shown:
                self._progress_shown = key
                self.progress_slider.value = pct
                phase = {
                    "train": "train",
                    "eval train": "eval train",
                    "eval test": "eval test",
                }.get(prog["phase"], prog["phase"])
                self._set_status(
                    f"Epoch {prog['epoch']}/{prog['epochs']} — {phase} {pct}%")
                changed = True

        if rows and len(rows) != self._rows_shown:
            self._rows_shown = len(rows)
            values = [fmt_row(r, self.full) for r in rows]
            self.table.values = values
            # Keep cursor/window inside the currently visible rows. npyscreen's
            # MultiLine indexes _my_widgets[cursor_line - start_display_at]
            # even when not editing, so an out-of-window cursor_line (more
            # epochs than visible rows) raises IndexError.
            visible = max(1, self.table.height)
            start = max(0, len(values) - visible)
            self.table.start_display_at = start
            self.table.cursor_line = start
            changed = True

        if err is not None:
            self._set_status(f"ERROR: {err}")
            changed = True
        elif done and not self._final_shown:
            self._final_shown = True
            with self.lock:
                tail = self.stderr_tail
            if code != 0:
                message = f"ERROR (exit {code})"
                if tail:
                    message += f": {tail}"
                self._set_status(message)
            else:
                self._set_status(f"Done (exit {code}) — press Train to rerun")
            changed = True

        if changed and display:
            self.form.display()
        return changed


class DevicePanel:
    """Embedded device information form on the right of the top row."""

    def __init__(self, form, top, bottom, inner_x, inner_w):
        self.form = form
        self.top = top
        self.bottom = bottom
        self.inner_x = inner_x
        self.inner_w = inner_w

    def create(self):
        form = self.form
        items = collect_device_info()
        rows = max(1, self.bottom - self.top - 1)
        label_w = 7
        value_x = self.inner_x + label_w
        value_w = max(1, self.inner_w - label_w)
        for index in range(rows):
            row = self.top + 1 + index
            label, value = (items[index] if index < len(items) else ("", ""))
            label_avail = form.widget_useable_space(row, self.inner_x)[1]
            value_avail = form.widget_useable_space(row, value_x)[1]
            form.add(
                npyscreen.FixedText, value=label.ljust(label_w)[:label_w],
                color="LABEL", editable=False,
                rely=row, relx=self.inner_x,
                max_width=min(label_w, label_avail))
            form.add(
                npyscreen.FixedText, value=_truncate(value, value_w),
                color="DEFAULT", editable=False,
                rely=row, relx=value_x,
                max_width=min(value_w, value_avail))


class TrainerForm(npyscreen.FormBaseNew):
    """Main window with ConfigPanel + DevicePanel (top) and TrainPanel (bottom)."""

    FIX_MINIMUM_SIZE_WHEN_CREATED = False

    def create(self):
        self.keypress_timeout = 2  # 0.2s for smooth monitor updates
        self.name = "Accelerating Vision Transformer Training"
        self.color = "MAINFRAME"  # main frame + title color
        self._pending_resize = False

        self._apply_layout()
        self.config_panel = ConfigPanel(
            self, self.config_top, self.config_inner_x, self.config_inner_w)
        self.config_panel.create()
        self.device_panel = DevicePanel(
            self, self.config_top, self.config_bottom,
            self.device_inner_x, self.device_inner_w)
        self.device_panel.create()
        self.train_panel = TrainPanel(
            self, self.config_panel, self.train_top, self.train_bottom,
            self.inner_x, self.inner_w)
        self.train_panel.create()

        self.add_handlers({"^C": self.quit_app, "^Q": self.quit_app})

    def _apply_layout(self):
        rows = max(self.lines, 24)
        cols = max(self.columns, 80)

        box_left = 1
        box_right = cols - 2
        self.box_left = box_left
        self.box_right = box_right
        self.inner_x = box_left + 2
        self.inner_w = box_right - box_left - 3

        # Top row: CONFIG takes 2/3, DEVICE INFO takes 1/3.
        total_w = box_right - box_left + 1
        gap = 1
        config_w = (total_w - gap) * 2 // 3
        self.config_left = box_left
        self.config_right = box_left + config_w - 1
        self.device_left = self.config_right + gap + 1
        self.device_right = box_right

        self.config_inner_x = self.config_left + 2
        self.config_inner_w = self.config_right - self.config_left - 3
        self.device_inner_x = self.device_left + 2
        self.device_inner_w = self.device_right - self.device_left - 3

        self.config_top = 1
        self.config_bottom = self.config_top + 9
        self.train_top = self.config_bottom + 1
        self.train_bottom = rows - 2

    # -------------------- Terminal resize handling --------------------
    def _capture_ui_state(self):
        cp = self.config_panel
        tp = self.train_panel
        return {
            "backend": cp.backend.value,
            "model": cp.model.value,
            "decay": cp.decay.value,
            "epochs": cp.epochs.value,
            "samples": cp.samples.value,
            "batch": cp.batch.value,
            "lr": cp.lr.value,
            "lr_min": cp.lr_min.value,
            "threads": cp.threads.value,
            "weights": cp.weights.value,
            "augment": cp.augment.value,
            "status": tp.status.value,
            "slider": tp.progress_slider.value,
            "table_values": list(tp.table.values),
        }

    def _restore_ui_state(self, state):
        cp = self.config_panel
        cp.backend.value = state["backend"]
        cp.model.value = state["model"]
        cp.decay.value = state["decay"]
        cp.epochs.value = state["epochs"]
        cp.samples.value = state["samples"]
        cp.batch.value = state["batch"]
        cp.lr.value = state["lr"]
        cp.lr_min.value = state["lr_min"]
        cp.threads.value = state["threads"]
        cp.weights.value = state["weights"]
        cp.augment.value = state["augment"]

        tp = self.train_panel
        tp.status.value = state["status"]
        tp.progress_slider.value = state["slider"]
        if tp.rows:
            # Re-render rows so a width change can switch between the full
            # (lr/time) and compact table layouts.
            tp.table.values = [fmt_row(r, tp.full) for r in tp.rows]
        else:
            tp.table.values = list(state["table_values"])
        visible = max(1, tp.table.height)
        start = max(0, len(tp.table.values) - visible)
        tp.table.start_display_at = start
        tp.table.cursor_line = start

    def _stop_current_widget_edit(self):
        if 0 <= self.editw < len(self._widgets__):
            widget = self._widgets__[self.editw]
            entry = getattr(widget, "entry_widget", None)
            if entry is not None:
                entry.editing = False
                entry.how_exited = None
            widget.editing = False
            widget.how_exited = None

    def _resize(self, *args):
        if not self.ALLOW_RESIZE:
            return False
        self._pending_resize = True
        self._stop_current_widget_edit()

    def _during_edit_loop(self):
        if self._pending_resize:
            self._pending_resize = False
            self._perform_resize()

    def _perform_resize(self):
        state = self._capture_ui_state()
        self._create_screen()
        self._clear_all_widgets()
        self._apply_layout()

        cp = self.config_panel
        cp.top = self.config_top
        cp.inner_x = self.config_inner_x
        cp.inner_w = self.config_inner_w
        cp.create()

        dp = self.device_panel
        dp.top = self.config_top
        dp.bottom = self.config_bottom
        dp.inner_x = self.device_inner_x
        dp.inner_w = self.device_inner_w
        dp.create()

        tp = self.train_panel
        tp.top = self.train_top
        tp.bottom = self.train_bottom
        tp.inner_x = self.inner_x
        tp.inner_w = self.inner_w
        tp.create()

        self._restore_ui_state(state)
        self.display()

    def _draw_box(self, top, left, bottom, right, title):
        pad = self.curses_pad
        inner_attr = self.theme_manager.findPair(self, "FORMDEFAULT")
        pad.attrset(inner_attr)
        pad.addch(top, left, curses.ACS_ULCORNER)
        pad.addch(top, right, curses.ACS_URCORNER)
        pad.addch(bottom, left, curses.ACS_LLCORNER)
        pad.addch(bottom, right, curses.ACS_LRCORNER)
        pad.hline(top, left + 1, curses.ACS_HLINE, right - left - 1)
        pad.hline(bottom, left + 1, curses.ACS_HLINE, right - left - 1)
        pad.vline(top + 1, left, curses.ACS_VLINE, bottom - top - 1)
        pad.vline(top + 1, right, curses.ACS_VLINE, bottom - top - 1)
        if title:
            pad.addstr(top, left + 2, f" {title} ")
        pad.attrset(self.theme_manager.findPair(self))

    def draw_title_and_help(self):
        try:
            if self.name:
                text = f" {self.name} "
                start = max(1, (self.columns - len(text)) // 2)
                self.curses_pad.addstr(0, start, text)
        except curses.error:
            pass

    def draw_form(self):
        super().draw_form()
        self._draw_box(
            self.config_top, self.config_left,
            self.config_bottom, self.config_right,
            "CONFIG — ←→ change | Tab/↑↓ move")
        self._draw_box(
            self.config_top, self.device_left,
            self.config_bottom, self.device_right,
            "DEVICE INFO")
        self._draw_box(
            self.train_top, self.box_left,
            self.train_bottom, self.box_right,
            "TRAIN / MONITOR")

    def while_waiting(self):
        self.train_panel.while_waiting()

    def quit_app(self, *_args):
        self.train_panel._terminate()
        self.editing = False
        try:
            self.parentApp.setNextForm(None)
        except Exception:
            pass


class TrainerTheme(npyscreen.Themes.ColorfulTheme):
    default_colors = dict(npyscreen.Themes.ColorfulTheme.default_colors)
    default_colors["MAINFRAME"] = "MAGENTA_BLACK"


class TrainApp(npyscreen.NPSAppManaged):
    def onStart(self):
        npyscreen.setTheme(TrainerTheme)
        self.addForm("MAIN", TrainerForm)


def main():
    app = TrainApp()
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
