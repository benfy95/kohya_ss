@echo off
:: Opens GUI v2 (bmaltais's new interface). gui-uv.bat opens the classic GUI.
cd /d "%~dp0"
call gui-uv.bat --v2 %*
:: Keep the window open after the GUI stops when started by double-click.
IF /i "%comspec% /c %~0 " equ "%cmdcmdline:"=%" pause
