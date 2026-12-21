#!/usr/bin/env python3
"""TUI launcher + monitor for the CIFAR-10 trainer (using npyscreen).

Run: python3 scripts/train_tui.py
The main window is split in half, each half being its own embedded form:
- Top half    (ConfigPanel): training parameters.
- Bottom half (TrainPanel): Train / Stop / Quit buttons + progress bar +
  per-epoch Precision/Recall/Accuracy table updated in real time.

Requires: pip install npyscreen
"""

import curses
import os
import re
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import npyscreen  # noqa: E402
    from npyscreen import wgwidget  # noqa: E402
except ImportError:
    sys.stderr.write("Missing npyscreen. Install it with: pip install npyscreen\n")
    sys.exit(1)

from train import build_command, ROOT  # noqa: E402

# Epoch summary line order for both CPU and GPU trainers:
#   train loss -> train accuracy -> train precision -> train recall
#   -> test loss -> test accuracy -> test precision -> test recall
EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)"
    r".*?train loss:\s*([0-9.eE+-]+)"
    r".*?train accuracy:\s*([0-9.]+)%"
    r".*?train precision:\s*([0-9.]+)%"
    r".*?train recall:\s*([0-9.]+)%"
    r".*?test loss:\s*([0-9.eE+-]+)"
    r".*?test accuracy:\s*([0-9.]+)%"
    r".*?test precision:\s*([0-9.]+)%"
    r".*?test recall:\s*([0-9.]+)%"
)

HEADER = ("{:>5} | {:>9} {:>5} {:>5} | {:>8} {:>5} {:>5} | {:>8} | {:>7}")
HEADER = HEADER.format(
    "Epoch", "train acc", "prec", "rec", "test acc", "prec", "rec",
    "testloss", "trloss"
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


def parse_epoch(line):
    m = EPOCH_RE.search(line)
    if not m:
        return None
    return {
        "epoch": int(m.group(1)),
        "epochs": int(m.group(2)),
        "train_loss": float(m.group(3)),
        "train_acc": float(m.group(4)),
        "train_prec": float(m.group(5)),
        "train_rec": float(m.group(6)),
        "test_loss": float(m.group(7)),
        "test_acc": float(m.group(8)),
        "test_prec": float(m.group(9)),
        "test_rec": float(m.group(10)),
    }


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


def fmt_row(r):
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


class ConfigPanel:
    """Embedded parameter configuration form in the top half of the main window."""

    def __init__(self, form, top, inner_x, inner_w):
        self.form = form
        self.top = top
        self.inner_x = inner_x
        self.inner_w = inner_w
        self.backend = None
        self.decay = None
        self.epochs = None
        self.samples = None
        self.batch = None
        self.lr = None
        self.lr_min = None
        self.threads = None
        self.weights = None

    def create(self):
        form = self.form
        inner_x = self.inner_x
        inner_w = self.inner_w
        gap = 2
        col_w = (inner_w - 2 * gap) // 3
        col_x = [
            inner_x,
            inner_x + col_w + gap,
            inner_x + 2 * (col_w + gap),
        ]
        base = self.top + 1

        def field(row, col, name, value, width=None):
            relx = col_x[col]
            available = form.widget_useable_space(row, relx)[1]
            return form.add(
                npyscreen.TitleText, name=name, value=value,
                rely=row, relx=relx,
                max_width=min(width or col_w, available),
                begin_entry_at=10, use_two_lines=False)

        self.backend = form.add(
            HorizontalSelectOne, name="Backend",
            values=["GPU OpenCL", "CPU OpenMP", "GPU CUDA"],
            value=0, label_width=11,
            rely=base, relx=inner_x,
            max_width=min(inner_w, form.widget_useable_space(base, inner_x)[1]),
            max_height=1)

        self.decay = form.add(
            HorizontalSelectOne, name="LR decay",
            values=["none", "linear", "cosine"],
            value=0, label_width=11,
            rely=base + 1, relx=inner_x,
            max_width=min(inner_w,
                          form.widget_useable_space(base + 1, inner_x)[1]),
            max_height=1)

        self.epochs = field(base + 2, 0, "Epochs", "60")
        self.samples = field(base + 2, 1, "Samples", "0")
        self.batch = field(base + 2, 2, "Batch", "32")

        self.lr = field(base + 3, 0, "LR", "0.032")
        self.lr_min = field(base + 3, 1, "LR min", "0")
        self.threads = field(base + 3, 2, "Threads", "8")

        self.weights = field(base + 4, 0, "Weights", "", width=inner_w)

        hint_row = base + 5
        form.add(
            npyscreen.FixedText,
            value="  Samples=0: all | LR/LR decay/LR min/Batch: GPU/CUDA",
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
        }


class TrainPanel:
    """Embedded train/monitor form in the bottom half of the main window."""

    def __init__(self, form, config, top, inner_x, inner_w):
        self.form = form
        self.config = config
        self.top = top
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
        status_row = button_row
        self.status = form.add(
            npyscreen.FixedText, value="Ready — press Train",
            editable=False, rely=status_row, relx=status_x,
            max_width=max(10, min(inner_w - 35, avail(status_row, status_x))))

        slider_row = top + 2
        self.progress_slider = form.add(
            npyscreen.SliderPercent, out_of=100, value=0,
            editable=False, color="STANDOUT",
            rely=slider_row, relx=inner_x,
            max_height=1, max_width=min(inner_w, avail(slider_row, inner_x)))

        header_row = top + 3
        self.table_header = form.add(
            npyscreen.FixedText, value=HEADER,
            color="STANDOUT", editable=False,
            rely=header_row, relx=inner_x,
            max_width=min(inner_w, avail(header_row, inner_x)))

        table_top = top + 4
        avail_rows, avail_cols = form.widget_useable_space(table_top, inner_x)
        self.table = form.add(
            npyscreen.MultiLine, values=["(not started)"],
            editable=True, rely=table_top, relx=inner_x,
            max_height=max(2, avail_rows),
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

        with self.lock:
            self.rows = []
            self.progress = {}
            self.done = False
            self.exit_code = 0
            self.error = None
        self.proc = None
        self._rows_shown = -1
        self._progress_shown = None
        self._final_shown = False

        self.progress_slider.value = 0
        self.table.values = ["(starting...)"]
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
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, errors="replace", cwd=ROOT, env=env)
        except OSError as exc:
            with self.lock:
                self.error = str(exc)
                self.done = True
            return

        out_thread = threading.Thread(target=self._read_stdout, daemon=True)
        err_thread = threading.Thread(target=self._read_stderr, daemon=True)
        out_thread.start()
        err_thread.start()
        out_thread.join()
        err_thread.join()
        self.proc.wait()
        with self.lock:
            self.exit_code = self.proc.returncode
            self.done = True

    def _read_stdout(self):
        for line in self.proc.stdout:
            row = parse_epoch(line)
            if row is not None:
                with self.lock:
                    self.rows.append(row)

    def _read_stderr(self):
        # indicators repaints with '\r'; universal newlines split each repaint
        # into one line, which we parse to update the status.
        for line in self.proc.stderr:
            prog = parse_progress(line)
            if prog is not None:
                with self.lock:
                    self.progress = prog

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
    def while_waiting(self):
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
                self.form.display()

        if rows and len(rows) != self._rows_shown:
            self._rows_shown = len(rows)
            self.table.values = [fmt_row(r) for r in rows]
            try:
                self.table.cursor_line = len(self.table.values) - 1
            except Exception:
                pass
            self.form.display()

        if err is not None:
            self._set_status(f"ERROR: {err}")
            self.form.display()
        elif done and not self._final_shown:
            self._final_shown = True
            self._set_status(f"Done (exit {code}) — press Train to rerun")
            self.form.display()


class TrainerForm(npyscreen.FormBaseNew):
    """Main window containing two embedded forms: ConfigPanel + TrainPanel."""

    def create(self):
        self.keypress_timeout = 2  # 0.2s for smooth monitor updates
        self.name = "Accelerating Vision Transformer Training"
        self.color = "MAINFRAME"  # main frame + title color

        rows = max(self.lines, 24)
        cols = max(self.columns, 80)

        inner_x = 3
        inner_w = cols - 6

        self.config_top = 1
        self.config_bottom = self.config_top + 7
        self.train_top = self.config_bottom + 1
        self.train_bottom = rows - 2
        self.box_left = 1
        self.box_right = cols - 2

        self.config_panel = ConfigPanel(
            self, self.config_top, inner_x, inner_w)
        self.config_panel.create()

        self.train_panel = TrainPanel(
            self, self.config_panel, self.train_top, inner_x, inner_w)
        self.train_panel.create()

        self.add_handlers({"^C": self.quit_app, "^Q": self.quit_app})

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
            self.config_top, self.box_left,
            self.config_bottom, self.box_right,
            "CONFIG — ←→: change option | Tab/↑↓: move field")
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
