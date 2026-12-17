@echo off
rem Builds the PL design + XSA.  Set VIVADO_BIN if Vivado is not in the default place.
if "%VIVADO_BIN%"=="" set VIVADO_BIN=C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat
cd /d "%~dp0.."
if not exist output mkdir output
call "%VIVADO_BIN%" -mode batch -source scripts\build_hw.tcl -log output\build.log -journal output\build.jou
echo.
echo Finished. See hw\output\build.log
pause
