@echo off
rem Simulates one layer slot against the golden data (Vivado xsim).   Usage:  sim_layer.bat <slot 1..6> [image 0..7] [loopback]
rem   sim_layer.bat 3 0          -> layer3_conv with test image 0
rem   sim_layer.bat 3 0 loopback -> only checks the testbench itself using the empty stub (output must equal input)
if "%VIVADO_DIR%"=="" set VIVADO_DIR=C:\AMDDesignTools\2025.2\Vivado
set SLOT=%1
set IMG=%2
if "%IMG%"=="" set IMG=0
set LB=0
if /I "%3"=="loopback" set LB=1
if "%SLOT%"=="1" ( set MOD=layer1_conv   & set NIN=784  & set NOUT=3136 )
if "%SLOT%"=="2" ( set MOD=layer2_dwconv & set NIN=3136 & set NOUT=3136 )
if "%SLOT%"=="3" ( set MOD=layer3_conv   & set NIN=3136 & set NOUT=6272 )
if "%SLOT%"=="4" ( set MOD=layer4_dwconv & set NIN=6272 & set NOUT=1568 )
if "%SLOT%"=="5" ( set MOD=layer5_conv   & set NIN=1568 & set NOUT=3136 )
if "%SLOT%"=="6" ( set MOD=layer6_meanfc & set NIN=3136 & set NOUT=36 )
if "%MOD%"=="" ( echo usage: sim_layer.bat ^<1..6^> [image] [loopback] & exit /b 1 )
cd /d "%~dp0.."
if not exist output\sim mkdir output\sim
cd output\sim
rem layers that read weights with $readmemh find the hex files in the simulator's working directory
copy /Y ..\..\mem\*.hex . >nul
rem generated parameter ROM of the layer (layerN_rom.v), if it has one
set ROMF=
if exist ..\..\rtl\layers\layer%SLOT%_rom.v set ROMF=..\..\rtl\layers\layer%SLOT%_rom.v
call "%VIVADO_DIR%\bin\xvlog.bat" -sv -d LAYER_MOD=%MOD% ..\..\rtl\layers\%MOD%.v %ROMF% ..\..\tb\tb_layer.sv || exit /b 1
call "%VIVADO_DIR%\bin\xelab.bat" tb_layer -s sim_%MOD% -debug typical || exit /b 1
call "%VIVADO_DIR%\bin\xsim.bat" sim_%MOD% -runall -testplusarg in=L%SLOT%_in_img%IMG%.hex -testplusarg out=L%SLOT%_out_img%IMG%.hex -testplusarg nin=%NIN% -testplusarg nout=%NOUT% -testplusarg loopback=%LB%
pause
