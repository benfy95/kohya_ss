"""GH #3435: surface exit code + short log tail when training subprocess ends.

Covers pure helpers and CommandExecutor.wait_for_training_to_end behavior
with mocked process handles (no real training).
"""

import collections
import io
import os
import sys
import tempfile
import subprocess
import time
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

from kohya_gui import class_command_executor as ce


class TestTailLines(unittest.TestCase):
    def test_returns_last_n_lines(self):
        text = "\n".join(f"line{i}" for i in range(10))
        self.assertEqual(ce.tail_lines(text, max_lines=3), "line7\nline8\nline9")

    def test_short_text_unchanged(self):
        self.assertEqual(ce.tail_lines("a\nb", max_lines=10), "a\nb")

    def test_empty(self):
        self.assertEqual(ce.tail_lines("", max_lines=5), "")

    def test_none_safe(self):
        self.assertEqual(ce.tail_lines(None, max_lines=5), "")


class TestDrainStreamToBuffer(unittest.TestCase):
    def test_drains_and_bounds_buffer(self):
        stream = io.BytesIO(b"a\nb\nc\nd\n")
        buf = collections.deque(maxlen=2)
        dest = io.StringIO(newline="")
        ce.drain_stream_to_buffer(stream, buf, dest=dest)
        self.assertEqual(list(buf), ["c", "d"])
        self.assertEqual(dest.getvalue(), "a\nb\nc\nd\n")

    def test_binary_stream_keeps_cr_and_colour_for_console(self):
        """Progress-bar \\r and colour codes pass through to the console
        untouched; the failure-tail buffer gets clean, split lines."""
        import collections
        import io

        raw = "\x1b[34mINFO\x1b[0m 学習開始\n 10%|#\r 20%|##\r100%|###\ndone".encode()
        stream = io.BufferedReader(io.BytesIO(raw))
        buf = collections.deque(maxlen=10)
        dest = io.StringIO()
        ce.drain_stream_to_buffer(stream, buf, dest=dest, chunk_size=7)
        self.assertEqual(dest.getvalue(), raw.decode())
        self.assertEqual(list(buf), ["INFO 学習開始", "100%|###", "done"])


class TestConsoleEnvForChild(unittest.TestCase):
    def test_tty_console_forces_colour_and_width(self):
        import io

        class FakeTTY(io.StringIO):
            def isatty(self):
                return True

        env = ce.console_env_for_child({"COLUMNS": "200"}, console=FakeTTY())
        self.assertEqual(env["FORCE_COLOR"], "1")
        self.assertEqual(env["COLUMNS"], "200")  # user value kept

    def test_non_tty_console_unchanged(self):
        import io

        env = {"A": "1"}
        self.assertIs(ce.console_env_for_child(env, console=io.StringIO()), env)


class TestDrainCarriageReturns(unittest.TestCase):
    def test_carriage_returns_reach_dest_and_buffer_keeps_last_frame(self):
        # GH #3607: tqdm redraws one line with \r; it must not become many lines.
        stream = io.BytesIO(b"\rsteps 0/3\rsteps 1/3\rsteps 2/3\ndone\r\n")
        buf = collections.deque(maxlen=10)
        dest = io.StringIO(newline="")
        ce.drain_stream_to_buffer(stream, buf, dest=dest)
        self.assertEqual(dest.getvalue(), "\rsteps 0/3\rsteps 1/3\rsteps 2/3\ndone\r\n")
        self.assertEqual(list(buf), ["steps 2/3", "done"])

    def test_many_progress_frames_without_newline_stay_fast(self):
        # One long-lived bar: thousands of \r frames, no \n, in small chunks.
        frames = b"".join(b"\rstep %d/50000" % i for i in range(50000))

        class SmallChunks(io.BytesIO):
            def read1(self, size=-1):
                return super().read1(16)

        stream = SmallChunks(frames + b"\n")
        buf = collections.deque(maxlen=10)
        start = time.monotonic()
        ce.drain_stream_to_buffer(stream, buf, dest=io.StringIO(newline=""))
        self.assertLess(time.monotonic() - start, 1.0)
        self.assertEqual(list(buf), ["step 49999/50000"])

    def test_crlf_split_across_chunks_keeps_the_frame(self):
        class Chunks(io.BytesIO):
            parts = [b"\rframe 1\rframe 2\r", b"\nnext\n"]

            def read1(self, size=-1):
                return self.parts.pop(0) if self.parts else b""

        buf = collections.deque(maxlen=10)
        ce.drain_stream_to_buffer(Chunks(), buf)
        self.assertEqual(list(buf), ["frame 2", "next"])

    def test_unterminated_last_line_is_kept(self):
        stream = io.BytesIO(b"a\nPartial")
        buf = collections.deque(maxlen=10)
        ce.drain_stream_to_buffer(stream, buf)
        self.assertEqual(list(buf), ["a", "Partial"])

    def test_multibyte_char_split_across_reads_is_decoded(self):
        class OneByteAtATime(io.BytesIO):
            def read1(self, size=-1):
                return super().read1(1)

        stream = OneByteAtATime("\u2588 bar\n".encode("utf-8"))
        buf = collections.deque(maxlen=10)
        dest = io.StringIO(newline="")
        ce.drain_stream_to_buffer(stream, buf, dest=dest)
        self.assertEqual(dest.getvalue(), "\u2588 bar\n")
        self.assertEqual(list(buf), ["\u2588 bar"])

    def test_unencodable_console_does_not_stop_draining(self):
        # A legacy Windows console (cp1252) cannot print the tqdm block chars.
        stream = io.BytesIO("\u2588\nnext\n".encode("utf-8"))
        buf = collections.deque(maxlen=10)
        dest = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="")
        ce.drain_stream_to_buffer(stream, buf, dest=dest)
        self.assertEqual(list(buf), ["\u2588", "next"])


class TestExecuteCommandTee(unittest.TestCase):
    def test_child_progress_updates_stay_on_one_line(self):
        # GH #3607: a real child printing tqdm-style \r updates.
        code = (
            "import sys\n"
            "for i in range(3):\n"
            "    sys.stdout.write(f'\\rsteps {i}/3'); sys.stdout.flush()\n"
            "sys.stdout.write('\\n')\n"
        )
        with gr.Blocks():
            executor = ce.CommandExecutor(headless=True)
        out = io.StringIO(newline="")
        with patch.object(sys, "stdout", out), patch.object(ce, "log"):
            executor.execute_command([sys.executable, "-c", code])
            executor.process.wait(timeout=30)
            executor._join_tee(timeout=10)
        # A Windows child writes its final newline as \r\n; the \r frames stay as sent.
        echoed = out.getvalue().replace("\r\n", "\n")
        self.assertEqual(echoed, "\rsteps 0/3\rsteps 1/3\rsteps 2/3\n")
        self.assertEqual(list(executor._output_lines), ["steps 2/3"])


class TestReadLogTail(unittest.TestCase):
    def test_reads_last_lines_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "setup.log")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(f"L{i}" for i in range(20)) + "\n")
            tail = ce.read_log_tail(path, max_lines=3)
            self.assertEqual(tail, "L17\nL18\nL19")

    def test_missing_file_returns_empty(self):
        self.assertEqual(ce.read_log_tail("/no/such/setup.log"), "")


class TestSummarizeTrainingEnd(unittest.TestCase):
    def test_success_exit_zero(self):
        level, msg = ce.summarize_training_end(0, user_stopped=False, log_tail="")
        self.assertEqual(level, "info")
        self.assertIn("success", msg.lower())
        self.assertNotIn("failed", msg.lower())

    def test_failure_includes_exit_code(self):
        level, msg = ce.summarize_training_end(1, user_stopped=False, log_tail="")
        self.assertEqual(level, "error")
        self.assertIn("1", msg)
        self.assertIn("fail", msg.lower())

    def test_failure_includes_log_tail(self):
        level, msg = ce.summarize_training_end(
            2, user_stopped=False, log_tail="RuntimeError: boom"
        )
        self.assertEqual(level, "error")
        self.assertIn("2", msg)
        self.assertIn("RuntimeError: boom", msg)

    def test_user_stop_is_cancelled_not_failed(self):
        # Kill often yields non-zero; must not look like a training failure.
        level, msg = ce.summarize_training_end(
            1, user_stopped=True, log_tail="whatever"
        )
        self.assertEqual(level, "info")
        self.assertRegex(msg.lower(), r"stop|cancel")
        self.assertNotIn("failed", msg.lower())

    def test_none_returncode_generic_end(self):
        level, msg = ce.summarize_training_end(None, user_stopped=False, log_tail="")
        self.assertEqual(level, "info")
        self.assertIn("ended", msg.lower())


class TestWaitForTrainingToEnd(unittest.TestCase):
    def _make_executor(self, headless=True):
        with gr.Blocks():
            return ce.CommandExecutor(headless=headless)

    def test_nonzero_exit_logs_failure_with_code_and_idle_buttons(self):
        executor = self._make_executor(headless=True)
        proc = MagicMock()
        proc.poll.return_value = 7  # already finished
        proc.returncode = 7
        executor.process = proc

        with (
            patch.object(ce, "log") as mock_log,
            patch.object(ce, "_spawn_failure_popup") as mock_msg,
            patch.object(ce, "read_log_tail", return_value="Traceback: OOM"),
            patch.object(ce.time, "sleep"),
        ):
            start_btn, stop_btn = executor.wait_for_training_to_end()

        error_msgs = [c.args[0] for c in mock_log.error.call_args_list if c.args]
        self.assertTrue(error_msgs, msg="expected log.error for failed training")
        self.assertTrue(
            any("7" in m and "fail" in m.lower() for m in error_msgs),
            msg=error_msgs,
        )
        self.assertTrue(
            any("OOM" in m or "Traceback" in m for m in error_msgs),
            msg=error_msgs,
        )
        # Headless: no desktop pop-up (the log above carries the message).
        mock_msg.assert_not_called()

        # Idle: Start visible, Stop hidden (headless keeps Stop visible per existing)
        self.assertTrue(
            start_btn["visible"] if isinstance(start_btn, dict) else start_btn.visible
        )
        # headless=True → stop remains visible (False or True → True)
        stop_visible = (
            stop_btn["visible"] if isinstance(stop_btn, dict) else stop_btn.visible
        )
        self.assertTrue(stop_visible)

    def test_zero_exit_does_not_report_failure(self):
        executor = self._make_executor(headless=True)
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.returncode = 0
        executor.process = proc

        with (
            patch.object(ce, "log") as mock_log,
            patch.object(ce, "_spawn_failure_popup") as mock_msg,
            patch.object(ce.time, "sleep"),
        ):
            executor.wait_for_training_to_end()

        mock_log.error.assert_not_called()
        mock_msg.assert_not_called()
        info_msgs = [c.args[0] for c in mock_log.info.call_args_list if c.args]
        self.assertTrue(
            any("success" in m.lower() or "ended" in m.lower() for m in info_msgs)
        )

    def test_user_stop_not_reported_as_failure(self):
        executor = self._make_executor(headless=True)
        proc = MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        executor.process = proc
        executor._stopped_by_user = True

        with (
            patch.object(ce, "log") as mock_log,
            patch.object(ce, "_spawn_failure_popup") as mock_msg,
            patch.object(ce.time, "sleep"),
        ):
            executor.wait_for_training_to_end()

        mock_log.error.assert_not_called()
        info_msgs = [c.args[0] for c in mock_log.info.call_args_list if c.args]
        self.assertTrue(
            any("stop" in m.lower() or "cancel" in m.lower() for m in info_msgs),
            msg=info_msgs,
        )

    def test_kill_command_sets_user_stopped_flag(self):
        executor = self._make_executor(headless=True)
        proc = MagicMock()
        proc.poll.return_value = None  # still running
        proc.pid = 12345
        executor.process = proc

        parent = MagicMock()
        parent.children.return_value = []
        with patch.object(ce.psutil, "Process", return_value=parent):
            executor.kill_command()

        self.assertTrue(executor._stopped_by_user)

    def test_headed_idle_buttons_after_end(self):
        executor = self._make_executor(headless=False)
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.returncode = 0
        executor.process = proc

        with patch.object(ce, "log"), patch.object(ce.time, "sleep"):
            start_btn, stop_btn = executor.wait_for_training_to_end()

        self.assertTrue(start_btn.visible)
        self.assertFalse(stop_btn.visible)

    def test_failure_popup_does_not_block_button_reset(self):
        """Regression: the 'Training failed' pop-up used to run inside this
        handler, so Start/Stop stayed wrong until it was closed (it often
        opened behind the browser), and a new Start then raced with it."""
        executor = self._make_executor(headless=False)
        proc = MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        executor.process = proc

        popup = MagicMock()
        popup.poll.return_value = None  # the user has not closed it yet

        with (
            patch.object(ce, "log"),
            patch.object(ce.gr, "Warning") as mock_warning,
            patch.object(ce, "_spawn_failure_popup", return_value=popup) as spawn,
            patch.object(ce, "read_log_tail", return_value=""),
            patch.object(ce.time, "sleep"),
        ):
            start_btn, stop_btn = executor.wait_for_training_to_end()

        spawn.assert_called_once()
        self.assertIn("exit code 1", spawn.call_args.args[0])
        self.assertEqual(executor._failure_popups, [popup])
        # Returned while the pop-up is still open.
        self.assertTrue(start_btn.visible)
        self.assertFalse(stop_btn.visible)
        mock_warning.assert_called_once()
        self.assertIn("1", mock_warning.call_args.args[0])

    def test_start_closes_open_failure_popups(self):
        """Pressing Start closes 'Training failed' windows the user left open."""
        executor = self._make_executor(headless=False)
        # Stand-in for an open pop-up window process.
        popup = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        closed = MagicMock()
        closed.poll.return_value = 0  # already closed by the user
        executor._failure_popups = [popup, closed]
        try:
            with patch.object(ce, "log"):
                executor.execute_command(
                    [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL
                )
            popup.wait(10)
            self.assertIsNotNone(popup.returncode)
            closed.terminate.assert_not_called()
            self.assertEqual(executor._failure_popups, [])
        finally:
            if popup.poll() is None:
                popup.kill()
            executor.process.wait(10)

    def test_failure_popup_script_is_valid(self):
        path = ce._FAILURE_POPUP_SCRIPT
        self.assertTrue(os.path.isfile(path), path)
        with open(path, encoding="utf-8") as f:
            compile(f.read(), path, "exec")

    def test_stale_handler_keeps_stop_for_new_training(self):
        """A handler for a finished run must not show Start while a newer
        training (started meanwhile) is running."""
        executor = self._make_executor(headless=False)
        old = MagicMock()
        old.poll.return_value = 1
        old.returncode = 1
        new = MagicMock()
        new.poll.return_value = None  # running

        executor.process = old

        def start_new_training(*args, **kwargs):
            executor.process = new  # user clicked Start again meanwhile
            return ""

        with (
            patch.object(ce, "log"),
            patch.object(ce.gr, "Warning"),
            patch.object(ce, "_spawn_failure_popup"),
            patch.object(executor, "_collect_log_tail", side_effect=start_new_training),
            patch.object(ce.time, "sleep"),
        ):
            start_btn, stop_btn = executor.wait_for_training_to_end()

        self.assertFalse(start_btn.visible)
        self.assertTrue(stop_btn.visible)

    def test_end_reported_once_for_stacked_handlers(self):
        executor = self._make_executor(headless=False)
        proc = MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        executor.process = proc

        with (
            patch.object(ce, "log") as mock_log,
            patch.object(ce.gr, "Warning"),
            patch.object(ce, "_spawn_failure_popup"),
            patch.object(ce, "read_log_tail", return_value=""),
            patch.object(ce.time, "sleep"),
        ):
            executor.wait_for_training_to_end()
            start_btn, stop_btn = executor.wait_for_training_to_end()

        self.assertEqual(mock_log.error.call_count, 1)
        self.assertTrue(start_btn.visible)
        self.assertFalse(stop_btn.visible)

    def test_collect_log_tail_prefers_process_buffer(self):
        executor = self._make_executor(headless=True)
        executor._output_lines.append("CUDA out of memory")
        with patch.object(ce, "read_log_tail") as mock_read:
            tail = executor._collect_log_tail()
        self.assertEqual(tail, "CUDA out of memory")
        mock_read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
