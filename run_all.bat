@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo  机器学习第二次大作业 - CIFAR-10 卷积神经网络训练
echo  解释器: %PY%
echo ============================================================
echo.

echo [1/2] 环境自检 ...
"%PY%" check_env.py
if errorlevel 1 goto :err
echo.

echo [2/2] 开始训练（四组实验，约 1 小时，可挂机） ...
"%PY%" run_all.py --all
if errorlevel 1 goto :err

echo.
echo 全部完成！结果在 results\ 目录：
echo   results\figures\   报告与 PPT 用的图片
echo   results\summary.json  所有数字汇总
pause
exit /b 0

:err
echo.
echo 运行出错，请把上面的红色报错信息截图发给助手。
pause
exit /b 1
