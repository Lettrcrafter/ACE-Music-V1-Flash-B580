@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Launch-ACE-Music-B580.ps1" -Mode xpu -Bits 4 -Model king-balance -Restart %*
