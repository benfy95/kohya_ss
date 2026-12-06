"""Stand-alone "Training failed" window, run as its own process.

class_command_executor starts this script with the message on stdin, so the
window never blocks the GUI and can be closed (terminated) when a new training
is started. Usage: python failure_popup.py "<title>"  (message on stdin).
"""

import sys
import tkinter as tk
from tkinter import ttk


def main() -> None:
    title = sys.argv[1] if len(sys.argv) > 1 else "Training failed"
    message = sys.stdin.read()

    root = tk.Tk()
    root.title(title)
    root.minsize(480, 200)

    frame = ttk.Frame(root, padding=10)
    frame.pack(fill="both", expand=True)
    text = tk.Text(
        frame, wrap="word", width=100, height=min(30, 4 + message.count("\n"))
    )
    scroll = ttk.Scrollbar(frame, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    text.insert("1.0", message)
    text.configure(state="disabled")  # read-only, still selectable / copyable
    scroll.pack(side="right", fill="y")
    text.pack(side="left", fill="both", expand=True)

    ok = ttk.Button(root, text="OK", command=root.destroy)
    ok.pack(pady=(0, 10))
    ok.focus_set()
    root.bind("<Return>", lambda _e: root.destroy())
    root.bind("<Escape>", lambda _e: root.destroy())

    # Come to the front once (it used to open behind the browser), then
    # behave like a normal window.
    root.attributes("-topmost", True)
    root.after(1500, lambda: root.attributes("-topmost", False))
    root.lift()
    root.mainloop()


if __name__ == "__main__":
    main()
