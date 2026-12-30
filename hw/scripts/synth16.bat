@echo off
rem Synthesises one 16-bit layer out of context and prints the DSP count.  Usage: synth16.bat layer3_conv16
if "%VIVADO_BIN%"=="" set VIVADO_BIN=C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat
cd /d "%~dp0.."
if not exist output mkdir output
set TOP=%1
if "%TOP%"=="" set TOP=layer3_conv16
call "%VIVADO_BIN%" -mode batch -source scripts\synth16.tcl -tclargs %TOP% -log output\synth16_%TOP%.log -journal output\synth16.jou
echo.
echo Finished. Utilisation: hw\output\%TOP%_util.txt
findstr /c:"DSPs" output\%TOP%_util.txt
pause
