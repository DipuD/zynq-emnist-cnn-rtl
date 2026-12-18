@echo off
rem Builds the PL design + XSA.  Set VIVADO_BIN if Vivado is not in the default place.
if "%VIVADO_BIN%"=="" set VIVADO_BIN=C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat
cd /d "%~dp0.."
if not exist output mkdir output
call "%VIVADO_BIN%" -mode batch -source scripts\build_hw.tcl -log output\build.log -journal output\build.jou
echo.
echo Finished. See hw\output\build.log
rem a layer that uses $readmemh gets an all-zero ROM if the file is not found - make that impossible to miss
findstr /s /m /c:"Synth 8-4445" "vivado\dnn_fpga.runs\*runme.log" >nul 2>&1 && (
  echo.
  echo !!!!!!!! WARNING: a $readmemh data file was NOT found during synthesis ^(Synth 8-4445^) - the design has empty ROMs !!!!!!!!
  echo Use generated Verilog constants instead, see docs\RTL_GUIDE.md section 7.
)
pause
