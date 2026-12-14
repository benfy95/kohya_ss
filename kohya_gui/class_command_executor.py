import os
import subprocess
import sys

import gradio as gr
import psutil

from .command_runner import CommandRunner, RunEnd
from .custom_logging import setup_logging

# Set up logging
log = setup_logging()

# "Training failed" window, run as its own process (see failure_popup.py).
_FAILURE_POPUP_SCRIPT = os.path.join(os.path.dirname(__file__), "failure_popup.py")


def _spawn_failure_popup(message: str, title: str = "Training failed"):
    """Open the failure window in a separate process; returns its Popen."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console on Windows
    proc = subprocess.Popen(
        [sys.executable, _FAILURE_POPUP_SCRIPT, title],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    try:
        proc.stdin.write(message.encode("utf-8", errors="replace"))
        proc.stdin.close()
    except OSError:
        pass
    return proc


class CommandExecutor(CommandRunner):
    """
    A class to execute and manage commands, with the buttons of a tab.
    """

    def __init__(self, headless: bool = False):
        """
        Initialize the CommandExecutor.
        """
        super().__init__()
        self.headless = headless
        # Optional callable run after a successful or user-stopped run.
        self._on_finish = None
        # Process whose end was already reported by wait_for_training_to_end.
        self._reported_process = None
        # Open "Training failed" windows (separate processes).
        self._failure_popups: list = []

        with gr.Row():
            self.button_run = gr.Button("Start training", variant="primary")

            self.button_stop_training = gr.Button(
                "Stop training",
                visible=self.process is not None or headless,
                variant="stop",
            )

    def execute_command(self, run_cmd: str, on_finish=None, **kwargs):
        """
        Execute a command if no other command is currently running.

        Parameters:
        - run_cmd (str): The command to execute.
        - on_finish (callable, optional): called with no arguments once the
          command ends successfully or is stopped by the user (e.g. to
          post-process the files it saved). Not called on failure.
        - **kwargs: Additional keyword arguments to pass to subprocess.Popen.
        """
        if self.is_running():
            log.info("The command is already running. Please wait for it to finish.")
            return
        # A previous failure's window is no longer relevant.
        self.close_failure_popups()
        self._on_finish = on_finish
        self.start(run_cmd, **kwargs)

    def kill_command(self):
        """
        Kill the currently running command and its child processes.
        """
        self.kill()
        return self._buttons_idle()

    def _buttons_idle(self):
        return gr.Button(visible=True), gr.Button(visible=False or self.headless)

    def _buttons_running(self):
        return gr.Button(visible=False or self.headless), gr.Button(visible=True)

    def _show_failure_popup(self, message: str) -> None:
        """Desktop pop-up for a failed training, without blocking the caller.

        The pop-up used to be shown inside this event handler, so the Start /
        Stop buttons only came back once it was closed — and it often opened
        behind the browser. It now runs as its own process, which
        close_failure_popups() ends when a new training is started.
        """
        if self.headless:
            return
        try:
            self._failure_popups.append(_spawn_failure_popup(message))
        except Exception as e:  # no display, Tk missing, ...
            log.debug(f"Could not show the failure pop-up: {e}")

    def close_failure_popups(self) -> None:
        """Close any 'Training failed' windows still open."""
        popups, self._failure_popups = self._failure_popups, []
        for popup in popups:
            if popup.poll() is None:
                try:
                    # The venv's python.exe may run the real interpreter as a
                    # child process, which owns the window: end both.
                    for child in psutil.Process(popup.pid).children(recursive=True):
                        child.kill()
                except (psutil.Error, OSError, TypeError, ValueError):
                    pass
                try:
                    popup.terminate()
                except OSError:
                    pass

    def wait_for_training_to_end(self):
        process = self.process
        end: RunEnd = self.wait_for_end()
        if process is None or process is self._reported_process:
            # Nothing to report (or an earlier handler already did): just
            # reflect whatever is running now.
            return (
                self._buttons_running() if self.is_running() else self._buttons_idle()
            )
        self._reported_process = process

        if end.level == "error":
            log.error(end.message)
            gr.Warning(
                end.message.split("\n", 1)[0]
                + " See the console for the last log lines.",
                duration=None,
            )
            self._show_failure_popup(end.message)
        else:
            log.info(end.message)

        on_finish, self._on_finish = self._on_finish, None
        if on_finish is not None and (end.returncode == 0 or end.stopped_by_user):
            try:
                on_finish()
            except Exception as e:  # post-processing must not break the UI
                log.error(f"Post-training step failed: {e}")

        # A new training may have been started meanwhile: keep its Stop button.
        return self._buttons_running() if self.is_running() else self._buttons_idle()
